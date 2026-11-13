"""Headless training. Example: python train.py --task reach --envs 8 --steps 3e6 --seed 0

Lift: add --pregrasp 0.3 (30 % of episodes start with the vial grasped). --task lift-tracked: the policy sees the
vial the way the real arm does (tracked.py); fine-tune lift-v1 with --resume policy. --resume runs/<folder> continues an
earlier run's policy; --steps then counts the extra steps.

Ctrl+C stops early: the model is still saved and evaluated. A checkpoint is also saved every 1M steps.

How this fits: step 3 of the pipeline (scene -> env -> training -> policy). It runs many copies of an environment,
trains a neural-network policy on them with Stable-Baselines3 (SB3, a library of RL algorithms), then saves the
policy and tests it on fresh scenes. The saved model.zip + vecnormalize.pkl are the policy used later.

Key concepts for this file:
- PPO (Proximal Policy Optimization): the main RL algorithm here. It repeatedly collects a batch of experience
  with the current policy, then makes several small, careful updates to it. SAC is an alternative it can use.
- Parallel envs: several environment copies run in separate processes, so experience is collected faster.
- VecNormalize: rescales each observation number to roughly mean 0, std 1 using running averages. Raw values
  (radians, meters, velocities) have very different sizes, and networks learn far better on similar scales.
- Seeds and held-out test seeds: a seed fixes the randomness. Evaluation uses seeds training never saw, so the
  score measures the general skill rather than memorized scenes.
"""
import argparse
import os
import time

import mediapy
import numpy as np
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from so101 import checks, lift_checks, render, scene
from so101.env import ReachEnv
from so101.lift import LiftEnv
from robust import RobustLiftEnv
from tracked import TrackedLiftEnv

TASKS = {"reach": (ReachEnv, 20), "lift": (LiftEnv, 50), "lift-tracked": (TrackedLiftEnv, 50),
         "lift-robust": (RobustLiftEnv, 50)}   # env class, evaluation episodes; lift-robust: robust.py


def evaluate(model, obs_normalizer, env_cls, episodes):
    """Run the trained policy for `episodes` fresh episodes. Returns each episode's final info dict and the first
    episode's video frames. obs_normalizer: the VecNormalize wrapper whose statistics the policy was trained with."""
    env = env_cls()
    # The policy was trained on normalized observations, so it must see them normalized the same way here.
    # deterministic=True: take the policy's best action instead of sampling (sampling is only for exploring).
    policy = lambda obs: model.predict(obs_normalizer.normalize_obs(obs), deterministic=True)[0]
    infos, frames = [], None
    for episode in range(episodes):
        episode_frames, info = render.rollout(env, policy, seed=10_000 + episode)   # seeds never used in training
        frames = frames or episode_frames   # keep only the first episode's video
        infos.append(info)
    return infos, frames


def summary(infos):
    """One line of results: success rate and lift height (lift tasks), or tip-to-target distance (reach)."""
    if "is_success" in infos[0]:
        return (f"success {100 * np.mean([info['is_success'] for info in infos]):.0f} %, "
                f"mean final lift {100 * np.mean([info['lift'] for info in infos]):.1f} cm")
    distances = np.array([info["distance"] for info in infos])
    return f"final distance: mean {100 * distances.mean():.2f} cm, max {100 * distances.max():.2f} cm"


# Lift: smaller updates as training goes on. The learning rate falls linearly from 3e-4 to 0, and bigger
# batches average each update over more episodes. With fixed settings, lift success swung 30-54 % between
# checkpoints instead of climbing: large late updates kept undoing a fragile grasp. Reach keeps its settings.
# n_steps: steps collected per env before each update (so one update sees n_steps x n_envs steps).
# batch_size: how many of those steps go into each gradient step; PPO loops over the data in such chunks.
# learning_rate: how big each update is. SB3 calls the lambda with progress_left going from 1 to 0.
PPO_SETTINGS = {
    "reach": dict(n_steps=1024, batch_size=512),
    "lift": dict(n_steps=2048, batch_size=1024, learning_rate=lambda progress_left: 3e-4 * progress_left),
}
PPO_SETTINGS["lift-tracked"] = PPO_SETTINGS["lift"]
# (No "lift-robust" entry: that task is meant to be run with --resume, which loads the saved model and its
# settings instead of calling make_model.)


def make_model(algo, venv, seed, out, task="reach"):
    """A fresh, untrained PPO (or SAC) model on the vectorized envs; TensorBoard logs go to `out`."""
    if algo == "ppo":
        # MlpPolicy: a plain fully connected neural network maps observation -> action.
        # gamma (discount factor): how much future reward counts vs. reward now. 0.98 looks ~50 steps (~1 s) ahead.
        return PPO("MlpPolicy", venv, gamma=0.98, device="cpu", seed=seed, tensorboard_log=out, verbose=1,
                   **PPO_SETTINGS[task])
    # gradient_steps=-1: one update per transition collected. SB3's default (1 per vector step) would
    # give SAC only 1/n_envs of the updates it expects and make the fallback look worse than it is.
    return SAC("MlpPolicy", venv, gradient_steps=-1, device="cpu", seed=seed, tensorboard_log=out, verbose=1)


def main():
    """Parse flags, build the envs and model, train, save, then evaluate on held-out seeds."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=TASKS, default="reach")
    parser.add_argument("--algo", choices=["ppo", "sac"], default="ppo")
    parser.add_argument("--envs", type=int, default=8)
    parser.add_argument("--steps", type=float, default=3e6)   # total env steps across all parallel copies
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pregrasp", type=float, default=0.0, help="lift: fraction of episodes starting grasped")
    parser.add_argument("--resume", help="run folder whose model.zip + vecnormalize.pkl to keep training")
    args = parser.parse_args()

    scene.save_scene()      # regenerate the XML so it can never be stale
    checks.run_all()        # quick sanity checks first, so a broken env fails in seconds, not hours into training
    lift_checks.run_all()
    out = os.path.join("runs", f"{args.task}_s{args.seed}_{time.strftime('%Y%m%d-%H%M%S')}")
    os.makedirs(out)
    env_cls, episodes = TASKS[args.task]
    kwargs = {"pregrasp": args.pregrasp} if args.task.startswith("lift") else {}
    # n_envs copies, each in its own process (SubprocVecEnv), each seeded differently from args.seed.
    envs = make_vec_env(env_cls, n_envs=args.envs, vec_env_cls=SubprocVecEnv, seed=args.seed, env_kwargs=kwargs)
    if args.resume:
        # Reload the saved normalization stats too: the policy only makes sense with the scaling it learned under.
        venv = VecNormalize.load(os.path.join(args.resume, "vecnormalize.pkl"), envs)
        algo = PPO if args.algo == "ppo" else SAC
        model = algo.load(os.path.join(args.resume, "model.zip"), venv, device="cpu", tensorboard_log=out)
    else:
        # Normalize observations only; rewards stay as written, since their scale is already small and known.
        venv = VecNormalize(envs, norm_reward=False)
        model = make_model(args.algo, venv, args.seed, out, args.task)
    # The save interval counts vector steps (one step of all envs at once), hence 1M / n_envs.
    checkpoint_callback = CheckpointCallback(max(1_000_000 // args.envs, 1), os.path.join(out, "checkpoints"),
                                             save_vecnormalize=True)
    try:
        # resume: LR schedule carries on
        model.learn(int(args.steps), callback=checkpoint_callback, reset_num_timesteps=not args.resume)
    except KeyboardInterrupt:
        print(f"stopped early at {model.num_timesteps} steps; saving")
    model.save(os.path.join(out, "model.zip"))
    venv.save(os.path.join(out, "vecnormalize.pkl"))   # the obs scaling is part of the policy
    venv.training = False   # freeze the running averages: evaluation must not change the scaling
    infos, frames = evaluate(model, venv, env_cls, episodes)
    mediapy.write_video(os.path.join(out, "eval.mp4"), frames, fps=60)
    print(f"{summary(infos)} -> {out}")


if __name__ == "__main__":
    main()
