"""Headless training. Example: python train.py --task reach --envs 8 --steps 3e6 --seed 0"""
import argparse
import os
import time

import mediapy
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from so101 import checks, render, scene
from so101.env import ReachEnv

TASKS = {"reach": ReachEnv}


def evaluate(model, norm, env_cls, episodes=20):
    env = env_cls()
    policy = lambda obs: model.predict(norm.normalize_obs(obs), deterministic=True)[0]
    dists, frames = [], None
    for ep in range(episodes):
        f, info = render.rollout(env, policy, seed=10_000 + ep)   # seeds never used in training
        frames = frames or f
        dists.append(info["distance"])
    return np.array(dists), frames


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=TASKS, default="reach")
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--steps", type=float, default=3e6)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    scene.save_scene()      # regenerate the XML so it can never be stale
    checks.run_all()
    out = os.path.join("runs", f"{args.task}_s{args.seed}_{time.strftime('%Y%m%d-%H%M%S')}")
    os.makedirs(out)
    env_cls = TASKS[args.task]
    venv = VecNormalize(make_vec_env(env_cls, n_envs=args.envs, vec_env_cls=SubprocVecEnv, seed=args.seed),
                        norm_reward=False)
    model = PPO("MlpPolicy", venv, n_steps=1024, batch_size=512, gamma=0.98, device="cpu",
                seed=args.seed, tensorboard_log=out, verbose=1)
    model.learn(int(args.steps))
    model.save(os.path.join(out, "model.zip"))
    venv.save(os.path.join(out, "vecnormalize.pkl"))   # the obs scaling is part of the policy
    venv.training = False
    dists, frames = evaluate(model, venv, env_cls)
    mediapy.write_video(os.path.join(out, "eval.mp4"), frames, fps=60)
    print(f"final distance: mean {100 * dists.mean():.2f} cm, max {100 * dists.max():.2f} cm -> {out}")


if __name__ == "__main__":
    main()
