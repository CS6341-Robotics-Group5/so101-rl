"""A place policy copied from the script at the script's own speed, on randomized arms. Plain script.

    caffeinate -i uv run python robust_bc.py collect --demos 5000      # -> demos/place_robust.npz
    uv run python robust_bc.py train --seed 0                          # -> runs/robustbc_s0_<time>
    uv run python robust_bc.py eval runs/robustbc_s0_<time> --episodes 200
    uv run python robust_bc.py video policy-slow --scene 3             # videos/: the script, then its copy

Why: place-wide copies the script played 1.5x faster, to fit a 10 s episode, on a full-strength arm. Replayed that
way the script places 50 % of wide scenes, 37 % on a weaker arm (1.6-2.3 N m) and 2 % with a weak gripper as well. At its
own speed it places 80 %, 75 % and 60 % (60 scenes each, 2026-11-13): the speed-up was the brittle part, and a copy
can't beat what it copies. So here:

- speed 1.0 and a 14 s episode (STEPS). The policy's progress input is t / STEPS, so it must be run with STEPS too
- every recorded episode is one of residual.py's randomized arms (RobustPlaceEnv: arm and gripper strength, joint
  reading error, camera offset), seen through the real-arm view. The script still plans from the true state, so
  each row pairs what a wrong arm would sense with the move that worked on it

Errors the policy can sense (a weak motor shows as lag) it can learn to handle. Ones it can't (a camera offset)
it only learns not to be thrown by; those need the calibration steps (docs/real-ledger.md).
"""
import argparse
import os
import time
from multiprocessing import Pool

import numpy as np

import residual
from residual import RobustPlaceEnv
from so101 import imitate
from so101.place import PlaceEnv
from tracked_place import VAL_SEEDS, load_policy

STEPS = 840        # 14 s at 60 Hz: the script's timeline at speed 1.0 is ~11.5 s, plus time to settle
SPEED = 1.0


def record(job):
    """One demo of scene `seed`, or None if the script failed there. job = (seed, view): what is recorded.
    full: a randomized arm through the real-arm view. forces: only motor strength randomized. tracked: the
    real-arm view, nothing randomized. plain: PlaceEnv's true state, as place-wide was recorded."""
    seed, view = job
    if view == "plain":
        return imitate.demo(seed, env=PlaceEnv(episode_steps=STEPS), speed=SPEED)
    if view == "forces":
        residual.JOINT_ERR = residual.CAM_BIAS = 0   # ponytail: module globals; give RobustPlaceEnv switches if this stays
    return imitate.demo(seed, env=RobustPlaceEnv(dr=view != "tracked", episode_steps=STEPS), speed=SPEED)


def collect(args):
    with Pool(args.workers) as pool:
        demos = [d for d in pool.map(record, [(imitate.DEMO_SEEDS + i, args.view) for i in range(args.demos)]) if d]
    obs, actions, returns = (np.concatenate(x).astype(np.float32) for x in zip(*demos))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(args.out, obs=obs, actions=actions, returns=returns, episodes=len(demos), tried=args.demos)
    print(f"{len(demos)}/{args.demos} demos, {len(obs)} steps -> {args.out}")


def train(args):
    """Copy the demos into a fresh network (imitate.pretrain: supervised, no reward) and save it as a policy folder."""
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from train import make_model
    name = os.path.splitext(os.path.basename(args.demos_file))[0]          # which demos: keeps parallel runs apart
    out = os.path.join("runs", f"robustbc_{name}_s{args.seed}_{time.strftime('%Y%m%d-%H%M%S')}")
    os.makedirs(out)
    venv = VecNormalize(DummyVecEnv([PlaceEnv]), norm_reward=False)   # only supplies shapes and holds the obs scaling
    model = make_model("ppo", venv, args.seed, out, "place_bc")
    demos = np.load(args.demos_file)
    loss, _ = imitate.pretrain(model, venv, demos)
    venv.training = False
    model.save(os.path.join(out, "model.zip"))
    venv.save(os.path.join(out, "vecnormalize.pkl"))
    print(f"copied {int(demos['episodes'])} demos ({len(demos['obs'])} steps): action error {loss:.4f} -> {out}", flush=True)
    args.folder = out
    evaluate(args)


def episode(job):
    """(placed, mean strain) for one validation scene. job = (policy folder, randomized?, seed)."""
    folder, dr, seed = job
    policy, env = load_policy(folder), RobustPlaceEnv(dr=dr, episode_steps=STEPS)
    obs, _ = env.reset(seed=seed)
    done, strain = False, []
    while not done:
        obs, _, terminated, truncated, info = env.step(policy(obs))
        strain.append(info["strain"])
        done = terminated or truncated
    return bool(info["is_success"]), float(np.mean(strain))


def evaluate(args):
    for dr in (False, True):
        with Pool(args.workers) as pool:
            results = pool.map(episode, [(args.folder, dr, VAL_SEEDS + i) for i in range(args.episodes)])
        print(f"{'randomized' if dr else 'no randomization':17s}: placed {100 * np.mean([r[0] for r in results]):.1f} %, "
              f"strain {np.mean([r[1] for r in results]):.3f}  ({args.episodes} validation scenes)", flush=True)


class FilmedPlaceEnv(PlaceEnv):
    """PlaceEnv that keeps a camera frame after every step (for imitate.demo, which only calls step)."""
    def step(self, action):
        result = super().step(action)
        self.frames.append(self.render())
        return result


def video(args):
    """Film validation scene --scene twice: the script the copy learned from (noise off), then the copied network."""
    import mediapy
    from so101 import render
    seed = VAL_SEEDS + args.scene
    os.makedirs("videos", exist_ok=True)
    env = FilmedPlaceEnv(render_mode="rgb_array", episode_steps=STEPS)
    env.frames = []
    placed = imitate.demo(seed, noise=0.0, env=env, speed=SPEED) is not None
    mediapy.write_video(f"videos/script_scene{args.scene}.mp4", env.frames, fps=60)
    frames, info = render.rollout(PlaceEnv(render_mode="rgb_array", episode_steps=STEPS), load_policy(args.folder), seed)
    mediapy.write_video(f"videos/copy_scene{args.scene}.mp4", frames, fps=60)
    print(f"scene {args.scene}: script {'placed' if placed else 'failed'}, copy "
          f"{'placed' if info['is_success'] else 'failed'} -> videos/script_scene{args.scene}.mp4, copy_scene{args.scene}.mp4")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cmd", choices=["collect", "train", "eval", "video"])
    parser.add_argument("folder", nargs="?", help="eval / video: a policy folder (model.zip + vecnormalize.pkl)")
    parser.add_argument("--demos", type=int, default=5000, help="collect: scenes to try")
    parser.add_argument("--out", default="demos/place_robust.npz")
    parser.add_argument("--view", choices=["full", "forces", "tracked", "plain"], default="full", help="collect: see record()")
    parser.add_argument("--demos-file", default="demos/place_robust.npz")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scene", type=int, default=0, help="video: which validation scene")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    {"collect": collect, "train": train, "eval": evaluate, "video": video}[args.cmd](args)
