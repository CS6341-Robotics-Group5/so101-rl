"""Headless training. Example: python train.py --task reach --envs 8 --steps 3e6 --seed 0

Lift: add --pregrasp 0.3 (30 % of episodes start with the vial grasped). Place: --prescript 0.4 (40 % start
partway through the hand-written pick-and-place, stopped at a random moment), or --bc demos/place.npz (first copy
the hand-written pick-and-place, recorded with `python -m so101.imitate`, then improve it with PPO). --resume runs/<folder> continues an
earlier run's policy; --steps then counts the extra steps.

Ctrl+C stops early: the model is still saved and evaluated. A checkpoint is also saved every 1M steps.

How this fits: the training entry point. Pipeline: scene -> env (ReachEnv / LiftEnv / PlaceEnv) -> [place: scripted
demos from so101.imitate] -> this file trains a policy with PPO (or copies the demos with --bc) -> runs/<folder> ->
copied to policy/ -> tracked_place.py / real_place.py. For place, the policy that shipped is a behaviour-cloned copy
with no PPO after it (policy/README.md); PPO fine-tunes of the copy only made it worse. Key ideas for a newcomer:
- PPO (Proximal Policy Optimization): an RL algorithm. It runs the policy for n_steps in each env, then nudges an
  "actor" network (picks actions) and a "critic" (predicts future reward) using that batch, with small safe steps.
- Vectorised envs: several copies of the env run in parallel processes (SubprocVecEnv) to collect data faster.
- VecNormalize: rescales each observation input to ~zero mean / unit variance with running statistics. Those
  statistics are part of the policy: save and load them with the model, and freeze them (training=False) to evaluate.
- Seeds: training uses scenes 0+, the test number uses 10000+ (here), validation 20000+ (used to choose between
  policies), demos 100000+. Choosing on validation and reporting on test keeps the test number honest.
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

from so101 import checks, imitate, lift_checks, place_checks, render, scene
from so101.env import ReachEnv
from so101.lift import LiftEnv
from so101.place import PlaceEnv

TASKS = {"reach": (ReachEnv, 20), "lift": (LiftEnv, 50), "place": (PlaceEnv, 50)}   # env class, evaluation episodes


def evaluate(model, vec_normalize, env_cls, episodes):
    """Run the trained policy on `episodes` test scenes. Returns each episode's final info dict and the first
    episode's video frames."""
    env = env_cls()
    # deterministic: use the mean action, no exploration noise; inputs scaled exactly as during training
    policy = lambda obs: model.predict(vec_normalize.normalize_obs(obs), deterministic=True)[0]
    infos, frames = [], None
    for episode_index in range(episodes):
        episode_frames, info = render.rollout(env, policy, seed=10_000 + episode_index)   # seeds never used in training
        frames = frames or episode_frames   # keep only the first episode's video
        infos.append(info)
    return infos, frames


def summary(infos):
    """One line of results. The keys in the final info dict tell which task it was: place, lift, or reach."""
    if "slot_dist" in infos[0]:
        return (f"success {100 * np.mean([info['is_success'] for info in infos]):.0f} %, "
                f"mean final distance to the slot {100 * np.mean([info['slot_dist'] for info in infos]):.1f} cm")
    if "is_success" in infos[0]:
        return (f"success {100 * np.mean([info['is_success'] for info in infos]):.0f} %, "
                f"mean final lift {100 * np.mean([info['lift'] for info in infos]):.1f} cm")
    distances = np.array([info["distance"] for info in infos])
    return f"final distance: mean {100 * distances.mean():.2f} cm, max {100 * distances.max():.2f} cm"


# Lift: smaller updates as training goes on. The learning rate falls linearly from 3e-4 to 0, and bigger
# batches average each update over more episodes. With fixed settings, lift success swung 30-54 % between
# checkpoints instead of climbing: large late updates kept undoing a fragile grasp. Reach keeps its settings.
# n_steps: steps collected per env before each update (so one update sees n_steps * n_envs steps).
# batch_size: those steps are split into minibatches of this size for gradient descent.
# learning_rate: SB3 accepts a function of progress_left (1 at the start, 0 at the end) to make a schedule.
PPO_SETTINGS = {
    "reach": dict(n_steps=1024, batch_size=512),
    "lift": dict(n_steps=2048, batch_size=1024, learning_rate=lambda progress_left: 3e-4 * progress_left),
}
PPO_SETTINGS["place"] = PPO_SETTINGS["lift"]
# Place after behaviour cloning (--bc): a bigger network (the copy reached 34 % with 256x256, 23 % with 64x64)
# and a smaller learning rate, so PPO refines the copied motion instead of overwriting it.
# target_kl: stop an update early once the new policy drifts this far (KL divergence) from the old one.
# net_arch: two hidden layers of 256 units; features_extractor_class: how the observation enters the network.
PPO_SETTINGS["place_bc"] = dict(n_steps=2048, batch_size=1024, learning_rate=lambda progress_left: 1e-5 * progress_left,
                                target_kl=0.01,
                                policy_kwargs=dict(net_arch=[256, 256], features_extractor_class=imitate.NoPrevAction))


def make_model(algo, venv, seed, log_dir, task="reach", device="cpu"):
    """A fresh PPO (default) or SAC model on the vectorised env. Training curves go to log_dir for TensorBoard."""
    if algo == "ppo":
        # MlpPolicy: plain fully-connected networks; gamma 0.98: reward 50 steps ahead counts ~1/e as much as now
        return PPO("MlpPolicy", venv, gamma=0.98, device=device, seed=seed, tensorboard_log=log_dir, verbose=1,
                   **PPO_SETTINGS[task])
    # gradient_steps=-1: one update per transition collected. SB3's default (1 per vector step) would
    # give SAC only 1/n_envs of the updates it expects and make the fallback look worse than it is.
    return SAC("MlpPolicy", venv, gradient_steps=-1, device=device, seed=seed, tensorboard_log=log_dir, verbose=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=TASKS, default="reach")
    parser.add_argument("--algo", choices=["ppo", "sac"], default="ppo")
    parser.add_argument("--envs", type=int, default=8)
    parser.add_argument("--steps", type=float, default=3e6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pregrasp", type=float, default=0.0, help="lift/place: fraction of episodes starting grasped")
    parser.add_argument("--prescript", type=float, default=0.0, help="place: fraction starting partway through the script")
    parser.add_argument("--device", default="cpu", help="cpu, cuda, mps or auto: where the network trains (physics is always CPU)")
    parser.add_argument("--bc", help="place: demos file from `python -m so101.imitate`; copy them before PPO")
    parser.add_argument("--resume", help="run folder whose model.zip + vecnormalize.pkl to keep training")
    args = parser.parse_args()

    scene.save_scene()      # regenerate the XML so it can never be stale
    # sanity checks of physics, rewards and scripts before spending hours training on a broken env
    checks.run_all()
    lift_checks.run_all()
    place_checks.run_all()
    run_dir = os.path.join("runs", f"{args.task}_s{args.seed}_{time.strftime('%Y%m%d-%H%M%S')}")
    os.makedirs(run_dir)
    env_cls, episodes = TASKS[args.task]
    env_kwargs = {"reach": {}, "lift": {"pregrasp": args.pregrasp},
                  "place": {"pregrasp": args.pregrasp, "prescript": args.prescript}}[args.task]
    # args.envs copies of the env, each in its own process (SubprocVecEnv); each copy gets its own seed from args.seed
    envs = make_vec_env(env_cls, n_envs=args.envs, vec_env_cls=SubprocVecEnv, seed=args.seed, env_kwargs=env_kwargs)
    if args.resume:
        # reload the observation scaling with the model: the network only makes sense with the inputs it learned on
        venv = VecNormalize.load(os.path.join(args.resume, "vecnormalize.pkl"), envs)
        algo_class = PPO if args.algo == "ppo" else SAC
        model = algo_class.load(os.path.join(args.resume, "model.zip"), venv, device=args.device, tensorboard_log=run_dir)
    else:
        venv = VecNormalize(envs, norm_reward=False)   # scale observations only; rewards stay as written
        model = make_model(args.algo, venv, args.seed, run_dir, args.task + ("_bc" if args.bc else ""), args.device)
        if args.bc:
            demos = np.load(args.bc)
            # behaviour cloning: supervised regression of the actor onto the demo actions (no reward involved)
            actor_loss, critic_loss = imitate.pretrain(model, venv, demos)
            print(f"copied {int(demos['episodes'])} demos ({len(demos['obs'])} steps): action error {actor_loss:.4f}")
            venv.training = False       # keep the demos' observation scaling: with it updating, PPO lost the copy in 1M steps
            model.save(os.path.join(run_dir, "bc_model.zip"))           # the copy before PPO touches it
            venv.save(os.path.join(run_dir, "bc_vecnormalize.pkl"))
            print(f"copied policy alone: {summary(evaluate(model, venv, env_cls, episodes)[0])}")
    # checkpoint: a snapshot of the model (and its observation scaling) saved during training, so a long run that
    # crashes or gets worse late on still leaves usable earlier policies. The interval counts vector steps, so
    # 1M // envs vector steps = 1M env steps.
    checkpoint = CheckpointCallback(max(1_000_000 // args.envs, 1), os.path.join(run_dir, "checkpoints"),
                                    save_vecnormalize=True)
    try:                    # the RL loop: collect n_steps per env, update the networks, repeat until --steps
        model.learn(int(args.steps), callback=checkpoint, reset_num_timesteps=not args.resume)   # resume: LR schedule carries on
    except KeyboardInterrupt:
        print(f"stopped early at {model.num_timesteps} steps; saving")
    model.save(os.path.join(run_dir, "model.zip"))
    venv.save(os.path.join(run_dir, "vecnormalize.pkl"))   # the obs scaling is part of the policy
    venv.training = False   # freeze the scaling statistics: evaluation must not change them
    infos, frames = evaluate(model, venv, env_cls, episodes)
    mediapy.write_video(os.path.join(run_dir, "eval.mp4"), frames, fps=60)
    print(f"{summary(infos)} -> {run_dir}")


if __name__ == "__main__":
    main()
