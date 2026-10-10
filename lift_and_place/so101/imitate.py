"""Behaviour cloning from the hand-written pick-and-place: record it as (observation, action) pairs, train the
policy to copy it, then let PPO improve on it (train.py --bc). Written by notebooks/04_place.ipynb.

Runs 1-10 learned from reward alone and stalled at ~10 %: the task is a long chain (grip, lift, turn, carry, line
up, lower, let go) and PPO rarely stumbled through all of it. The script does it 19/20 times.

Why not record the script directly: it sets joint targets in jumps and waits, and it runs 14 s (the episode is
10 s). A policy only moves each target by MAX_DELTA per step, and it has no clock, so it can't tell "wait here"
from "move on" in the same state. So the script's targets become a smooth timeline (a ramp from each target to
the next, pauses cut to WAIT, played SPEED x faster), and a tracker turns it into policy actions. Two more inputs
matter: the policy doesn't see its previous action (NoPrevAction), and it does see the episode's progress (the
last observation, from PlaceEnv): copies without it scored 0-83 %, with it 83-89 % (validation scenes)."""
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
        super().__init__(observation_space, observation_space.shape[0] - 6)

    def forward(self, obs):
        return torch.cat([obs[:, :24], obs[:, 30:]], dim=1)


def script_timeline(seed):
    """scripted_place's targets as (times, targets) knots for linear interpolation."""
    e = PlaceEnv()
    e.reset(seed=seed)
    d = e.data
    runs = [[d.ctrl.copy(), d.time]]                  # each new target and when the script set it
    def rec(dd):
        if np.any(dd.ctrl != runs[-1][0]):
            runs.append([dd.ctrl.copy(), dd.time])
    scripted_place(e.model, d, e.slot, record=rec)
    starts = [t for _, t in runs] + [d.time]
    times = np.concatenate([[0.0], np.cumsum(np.minimum(np.diff(starts), WAIT))])
    return times[:-1], np.array([c for c, _ in runs])


def demo(seed, noise=NOISE):
    """One recorded episode of scene `seed`: (observations, actions, discounted returns), or None if it failed."""
    times, targets = script_timeline(seed)
    e = PlaceEnv()
    obs, _ = e.reset(seed=seed)
    rng = np.random.default_rng(seed)
    O, A, R = [], [], []
    for k in range(e.episode_steps):
        t = (k + 1) * DT * SPEED
        target = np.array([np.interp(t, times, targets[:, j]) for j in range(6)])
        a = np.clip((target - e.data.ctrl) / MAX_DELTA, -1, 1)
        O.append(obs)
        A.append(a)
        obs, r, done, truncated, info = e.step(np.clip(a + noise * rng.standard_normal(6), -1, 1))
        R.append(r)
        if done or truncated:
            break
    if not info["is_success"]:
        return None
    G = np.zeros(len(R))
    for i in reversed(range(len(R))):
        G[i] = R[i] + GAMMA * (G[i + 1] if i + 1 < len(R) else 0.0)
    return np.array(O), np.array(A), G


def collect(n, workers=8):
    """Try n scenes in parallel and keep the successful episodes."""
    with Pool(workers) as p:
        demos = [d for d in p.map(demo, range(DEMO_SEEDS, DEMO_SEEDS + n)) if d is not None]
    obs, actions, returns = (np.concatenate(x) for x in zip(*demos))
    return {"obs": obs.astype(np.float32), "actions": actions.astype(np.float32),
            "returns": returns.astype(np.float32), "episodes": len(demos), "tried": n}


def pretrain(model, norm, demos, epochs=100, std=0.1):
    """Copy the demos into a fresh PPO model: the actor learns the actions, the critic their returns.
    Also seeds the observation scaling with the demos, and sets the exploration noise to `std` (the demos were
    recorded with NOISE): PPO's default 1.0 buries the copied motion; at 0.2 a fine-tune fell from 34 % to 8 %."""
    O = demos["obs"]
    norm.obs_rms.mean, norm.obs_rms.var, norm.obs_rms.count = O.mean(0), O.var(0), len(O)
    pol = model.policy
    o = torch.tensor(norm.normalize_obs(O), dtype=torch.float32)
    a, g = torch.tensor(demos["actions"]), torch.tensor(demos["returns"])
    opt = torch.optim.Adam(pol.parameters(), lr=1e-3)
    for epoch in range(epochs):
        for b in torch.randperm(len(o)).split(512):
            latent_pi, latent_vf = pol.mlp_extractor(pol.extract_features(o[b]))
            loss_pi = ((pol.action_net(latent_pi) - a[b]) ** 2).mean()
            loss_vf = ((pol.value_net(latent_vf).squeeze(-1) - g[b]) ** 2).mean()
            opt.zero_grad()
            (loss_pi + 1e-4 * loss_vf).backward()   # returns are ~100x the actions: keep the actor in charge
            opt.step()
    with torch.no_grad():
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
