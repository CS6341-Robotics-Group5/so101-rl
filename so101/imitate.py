"""Behaviour cloning from the hand-written pick-and-place: record it as (observation, action) pairs, train the
policy to copy it (lift_and_place/robust_bc.py runs this; PPO after the copy only made it worse).

Runs 1-10 learned from reward alone and stalled at ~10 %: the task is a long chain (grip, lift, turn, carry, line
up, lower, let go) and PPO rarely stumbled through all of it. The script does it 19/20 times.

Why not record the script directly: it sets joint targets in jumps and waits, and it runs 14 s (the episode is
10 s). A policy only moves each target by MAX_DELTA per step, and it has no clock, so it can't tell "wait here"
from "move on" in the same state. So the script's targets become a smooth timeline (a ramp from each target to
the next, pauses cut to WAIT, played SPEED x faster), and a tracker turns it into policy actions. Two more inputs
matter: the policy doesn't see its previous action (NoPrevAction), and it does see the episode's progress (the
last observation, from PlaceEnv): copies without it scored 0-83 %, with it 83-89 % (validation scenes).

How this fits: pipeline scene -> PlaceEnv -> scripted demo -> behaviour cloning (this file) -> policy-slow/ -> tracked /
real evaluation. lift_and_place/robust_bc.py calls collect() and pretrain() (speed 1.0, 840-step episodes). The
shipped policies are the copy alone: PPO fine-tuning after it lowered success (80 -> 46 %), so it isn't used.
Key ideas for a newcomer:
- Behaviour cloning (BC) vs RL: RL learns by trial and error from a reward; BC is plain supervised learning,
  "given this observation, output the action the expert took". It only works as well as the expert's coverage.
- Demonstrations: recorded expert episodes, cut into (observation, action) pairs. Here the expert is the
  hand-written script, replayed through PlaceEnv.step so the pairs use the exact actions a policy would send.
- Why a clock helps: in the demo the same state can need "wait" at one moment and "move" at another. Without
  time in the input a copy sees identical observations with different answers and averages them (it stalls).
- Discounted return G_t = r_t + gamma * G_{t+1}: the total future reward from a step, the critic's training target.
"""
import argparse
import os
from multiprocessing import Pool

import numpy as np
import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from so101.env import MAX_DELTA, SUBSTEPS
from so101.place import PlaceEnv, scripted_place

SPEED = 1.5           # play the script 1.5x faster: done in ~430 of 600 steps
WAIT = 0.3            # pauses (gripper closing, settling) cut to at most 0.3 s
NOISE = 0.1           # jiggle the executed action, record the clean one: the copy also learns to correct mistakes
GAMMA = 0.98          # PPO's discount, for the value targets
DEMO_SEEDS = 100_000  # demo scenes start here: never training (0+) or test (10000+) scenes
DT = SUBSTEPS / 240   # seconds per policy step (physics runs at 240 Hz)


class NoPrevAction(BaseFeaturesExtractor):
    """The policy's input minus the previous action (observation 24-29). The demo actions change smoothly, so a
    copy that sees the previous action learns "repeat it" instead of where the vial is ("copycat"): 7/50 with
    it, vs 17/50 when it was noisy enough to be unreliable."""

    # Lives inside the saved policy (SB3 pickles the features extractor class), so its name must not change.

    def __init__(self, observation_space):
        super().__init__(observation_space, observation_space.shape[0] - 6)   # 37 inputs -> 31 features

    def forward(self, obs):           # SB3 runs this before the policy's MLP; obs is a (batch, 37) tensor
        return torch.cat([obs[:, :24], obs[:, 30:]], dim=1)   # keep 0-23 and 30-36, drop 24-29


def script_timeline(seed, scene=None, forcerange=None):
    """scripted_place's targets as (times, targets) knots for linear interpolation.

    A knot is one (time, value) point; np.interp draws straight lines between them.
    forcerange: the motors' torque limits to plan with (robust_bc.py: the replay's randomized ones)."""
    env = PlaceEnv()
    if forcerange is not None:
        env.model.actuator_forcerange[:] = forcerange
    env.reset(seed=seed, options={"scene": scene})    # same seed (and scene) -> same scene as the demo() replay below
    data = env.data
    runs = [[data.ctrl.copy(), data.time]]            # each new target and when the script set it
    def record_change(sim_data):                      # called during the script: log targets whenever they change
        if np.any(sim_data.ctrl != runs[-1][0]):
            runs.append([sim_data.ctrl.copy(), sim_data.time])
    scripted_place(env.model, data, env.slot, record=record_change)
    starts = [start for _, start in runs] + [data.time]
    # rebuild the time axis with every gap between target changes capped at WAIT (shortens long pauses)
    times = np.concatenate([[0.0], np.cumsum(np.minimum(np.diff(starts), WAIT))])
    return times[:-1], np.array([c for c, _ in runs])


def demo(seed, noise=NOISE, scene=None, env=None, speed=SPEED, episode_steps=600):
    """One recorded episode of scene `seed` (parts replaced by `scene`, see PlaceEnv.reset): (observations, actions,
    discounted returns), or None if it failed. env: record through this env's observations and physics instead of
    a plain PlaceEnv (robust_bc.py: the randomized real-arm view); speed: how much faster than the script to play;
    episode_steps: the plain PlaceEnv's length (policy-slow: 840 at speed 1.0)."""
    env = env or PlaceEnv(episode_steps=episode_steps)
    obs, _ = env.reset(seed=seed, options={"scene": scene})
    times, targets = script_timeline(seed, scene, env.model.actuator_forcerange)
    rng = np.random.default_rng(seed)
    observations, actions, rewards = [], [], []
    for step in range(env.episode_steps):
        script_time = (step + 1) * DT * speed         # where on the (sped-up) script timeline the next step lands
        target = np.array([np.interp(script_time, times, targets[:, joint]) for joint in range(6)])   # 6 targets, rad
        # the tracker: the action that moves the current targets toward the timeline's (env scales it by MAX_DELTA)
        action = np.clip((target - env.data.ctrl) / MAX_DELTA, -1, 1)
        observations.append(obs)                      # one training pair: what the policy would see ...
        actions.append(action)                        # ... and the clean action the expert chose for it
        obs, reward, done, truncated, info = env.step(np.clip(action + noise * rng.standard_normal(6), -1, 1))
        rewards.append(reward)
        if done or truncated:
            break
    if not info["is_success"]:                        # only copy episodes that worked
        return None
    returns = np.zeros(len(rewards))
    for i in reversed(range(len(rewards))):           # discounted return, computed backwards from the last step
        returns[i] = rewards[i] + GAMMA * (returns[i + 1] if i + 1 < len(rewards) else 0.0)
    return np.array(observations), np.array(actions), returns


def collect(n_scenes, workers=8, scenes=None, first_seed=DEMO_SEEDS, speed=SPEED, episode_steps=600):
    """Try n_scenes scenes in parallel and keep the successful episodes. scenes: a list of n_scenes scene dicts
    (fail2sim.py) to use instead of fully random ones; speed, episode_steps: as demo(). Returns a dict of arrays,
    one row per step."""
    jobs = [(first_seed + i, NOISE, scenes[i] if scenes else None, None, speed, episode_steps)   # demo() arguments
            for i in range(n_scenes)]
    with Pool(workers) as pool:                       # one process per CPU core: each demo is an independent episode
        demos = [episode for episode in pool.starmap(demo, jobs) if episode is not None]
    obs, actions, returns = (np.concatenate(x) for x in zip(*demos))   # flatten episodes into one table of steps
    return {"obs": obs.astype(np.float32), "actions": actions.astype(np.float32),
            "returns": returns.astype(np.float32), "episodes": len(demos), "tried": n_scenes}


def pretrain(model, norm, demos, epochs=100, std=0.1):
    """Copy the demos into a fresh PPO model: the actor learns the actions, the critic their returns.
    Also seeds the observation scaling with the demos, and sets the exploration noise to `std` (the demos were
    recorded with NOISE): PPO's default 1.0 buries the copied motion; at 0.2 a fine-tune fell from 34 % to 8 %.

    What it optimizes: mean squared error between the actor's mean action and the demo action (the BC loss),
    plus a tiny-weighted MSE between the critic's value and the demo's discounted return. No reward, no rollouts."""
    raw_obs = demos["obs"]
    # VecNormalize scales each input to ~zero mean, unit variance; set its statistics from the demo data
    norm.obs_rms.mean, norm.obs_rms.var, norm.obs_rms.count = raw_obs.mean(0), raw_obs.var(0), len(raw_obs)
    policy = model.policy
    device = policy.device              # cpu, or cuda when the model was made on a GPU (robust_bc.copy)
    obs = torch.tensor(norm.normalize_obs(raw_obs), dtype=torch.float32, device=device)   # normalized inputs
    actions = torch.tensor(demos["actions"], device=device)
    returns = torch.tensor(demos["returns"], device=device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)
    for epoch in range(epochs):         # an epoch = one pass over every recorded step
        for batch in torch.randperm(len(obs), device=device).split(512):   # shuffled minibatches of 512 steps
            # run the PPO network by hand: features -> shared MLP -> actor head (action) and critic head (value)
            # (extract_features applies NoPrevAction, so the previous action never reaches the network)
            latent_pi, latent_vf = policy.mlp_extractor(policy.extract_features(obs[batch]))
            loss_pi = ((policy.action_net(latent_pi) - actions[batch]) ** 2).mean()
            loss_vf = ((policy.value_net(latent_vf).squeeze(-1) - returns[batch]) ** 2).mean()
            optimizer.zero_grad()       # clear last batch's gradients, backprop this loss, take one Adam step
            (loss_pi + 1e-4 * loss_vf).backward()   # returns are ~100x the actions: keep the actor in charge
            optimizer.step()
    with torch.no_grad():             # PPO's policy is a Gaussian around action_net's output; this sets its width
        policy.log_std.fill_(np.log(std))
    return loss_pi.item(), loss_vf.item()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--demos", type=int, default=3000, help="scenes to try (about 3/4 succeed)")
    p.add_argument("--out", default="demos/place.npz")
    args = p.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    d = collect(args.demos)
    np.savez_compressed(args.out, **d)
    print(f"{d['episodes']}/{d['tried']} demos, {len(d['obs'])} steps -> {args.out}")
