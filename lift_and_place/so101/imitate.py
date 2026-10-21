"""Behaviour cloning from the hand-written pick-and-place: record it as (observation, action) pairs, train the
policy to copy it, then let PPO improve on it (train.py --bc). Written by notebooks/04_place.ipynb.

Runs 1-10 learned from reward alone and stalled at ~10 %: the task is a long chain (grip, lift, turn, carry, line
up, lower, let go) and PPO rarely stumbled through all of it. The script does it 19/20 times.

Why not record the script directly: it sets joint targets in jumps and waits, and it runs 14 s (the episode is
10 s). A policy only moves each target by MAX_DELTA per step, and it has no clock, so it can't tell "wait here"
from "move on" in the same state. So the script's targets become a smooth timeline (a ramp from each target to
the next, pauses cut to WAIT, played SPEED x faster), and a tracker turns it into policy actions. Two more inputs
matter: the policy doesn't see its previous action (NoPrevAction), and it does see the episode's progress (the
last observation, from PlaceEnv): copies without it scored 0-83 %, with it 83-89 % (validation scenes).

How this fits: pipeline scene -> PlaceEnv -> scripted demo -> behaviour cloning (this file) -> policy/ -> tracked /
real evaluation. `python -m so101.imitate` records demos to demos/place.npz; train.py --bc calls pretrain() on them.
The shipped policy/ is the copy alone: PPO fine-tuning after it lowered success (80 -> 46 %), so it isn't used.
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
DT = SUBSTEPS / 240


class NoPrevAction(BaseFeaturesExtractor):
    """The policy's input minus the previous action (observation 24-29). The demo actions change smoothly, so a
    copy that sees the previous action learns "repeat it" instead of where the vial is ("copycat"): 7/50 with
    it, vs 17/50 when it was noisy enough to be unreliable."""

    def __init__(self, observation_space):
        super().__init__(observation_space, observation_space.shape[0] - 6)   # 37 inputs -> 31 features

    def forward(self, obs):           # SB3 runs this before the policy's MLP; obs is a (batch, 37) tensor
        return torch.cat([obs[:, :24], obs[:, 30:]], dim=1)


def script_timeline(seed, scene=None):
    """scripted_place's targets as (times, targets) knots for linear interpolation."""
    e = PlaceEnv()
    e.reset(seed=seed, options={"scene": scene})      # same seed (and scene) -> same scene as the demo() replay below
    d = e.data
    runs = [[d.ctrl.copy(), d.time]]                  # each new target and when the script set it
    def rec(dd):                                      # called during the script: log targets whenever they change
        if np.any(dd.ctrl != runs[-1][0]):
            runs.append([dd.ctrl.copy(), dd.time])
    scripted_place(e.model, d, e.slot, record=rec)
    starts = [t for _, t in runs] + [d.time]
    # rebuild the time axis with every gap between target changes capped at WAIT (shortens long pauses)
    times = np.concatenate([[0.0], np.cumsum(np.minimum(np.diff(starts), WAIT))])
    return times[:-1], np.array([c for c, _ in runs])


def demo(seed, noise=NOISE, scene=None):
    """One recorded episode of scene `seed` (parts replaced by `scene`, see PlaceEnv.reset): (observations, actions,
    discounted returns), or None if it failed."""
    times, targets = script_timeline(seed, scene)
    e = PlaceEnv()
    obs, _ = e.reset(seed=seed, options={"scene": scene})
    rng = np.random.default_rng(seed)
    O, A, R = [], [], []
    for k in range(e.episode_steps):
        t = (k + 1) * DT * SPEED                      # where on the (sped-up) script timeline the next step lands
        target = np.array([np.interp(t, times, targets[:, j]) for j in range(6)])
        # the tracker: the action that moves the current targets toward the timeline's (env scales it by MAX_DELTA)
        a = np.clip((target - e.data.ctrl) / MAX_DELTA, -1, 1)
        O.append(obs)                                 # one training pair: what the policy would see ...
        A.append(a)                                   # ... and the clean action the expert chose for it
        obs, r, done, truncated, info = e.step(np.clip(a + noise * rng.standard_normal(6), -1, 1))
        R.append(r)
        if done or truncated:
            break
    if not info["is_success"]:                        # only copy episodes that worked
        return None
    G = np.zeros(len(R))
    for i in reversed(range(len(R))):                 # discounted return, computed backwards from the last step
        G[i] = R[i] + GAMMA * (G[i + 1] if i + 1 < len(R) else 0.0)
    return np.array(O), np.array(A), G


def collect(n, workers=8, scenes=None, first_seed=DEMO_SEEDS):
    """Try n scenes in parallel and keep the successful episodes. scenes: a list of n scene dicts (fail2sim.py)
    to use instead of fully random ones."""
    jobs = [(first_seed + i, NOISE, scenes[i] if scenes else None) for i in range(n)]
    with Pool(workers) as p:                          # one process per CPU core: each demo is an independent episode
        demos = [d for d in p.starmap(demo, jobs) if d is not None]
    obs, actions, returns = (np.concatenate(x) for x in zip(*demos))   # flatten episodes into one table of steps
    return {"obs": obs.astype(np.float32), "actions": actions.astype(np.float32),
            "returns": returns.astype(np.float32), "episodes": len(demos), "tried": n}


def pretrain(model, norm, demos, epochs=100, std=0.1):
    """Copy the demos into a fresh PPO model: the actor learns the actions, the critic their returns.
    Also seeds the observation scaling with the demos, and sets the exploration noise to `std` (the demos were
    recorded with NOISE): PPO's default 1.0 buries the copied motion; at 0.2 a fine-tune fell from 34 % to 8 %.

    What it optimizes: mean squared error between the actor's mean action and the demo action (the BC loss),
    plus a tiny-weighted MSE between the critic's value and the demo's discounted return. No reward, no rollouts."""
    O = demos["obs"]
    # VecNormalize scales each input to ~zero mean, unit variance; set its statistics from the demo data
    norm.obs_rms.mean, norm.obs_rms.var, norm.obs_rms.count = O.mean(0), O.var(0), len(O)
    pol = model.policy
    o = torch.tensor(norm.normalize_obs(O), dtype=torch.float32)
    a, g = torch.tensor(demos["actions"]), torch.tensor(demos["returns"])
    opt = torch.optim.Adam(pol.parameters(), lr=1e-3)
    for epoch in range(epochs):
        for b in torch.randperm(len(o)).split(512):   # shuffled minibatches of 512 steps
            # run the PPO network by hand: features -> shared MLP -> actor head (action) and critic head (value)
            latent_pi, latent_vf = pol.mlp_extractor(pol.extract_features(o[b]))
            loss_pi = ((pol.action_net(latent_pi) - a[b]) ** 2).mean()
            loss_vf = ((pol.value_net(latent_vf).squeeze(-1) - g[b]) ** 2).mean()
            opt.zero_grad()
            (loss_pi + 1e-4 * loss_vf).backward()   # returns are ~100x the actions: keep the actor in charge
            opt.step()
    with torch.no_grad():             # PPO's policy is a Gaussian around action_net's output; this sets its width
        pol.log_std.fill_(np.log(std))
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
