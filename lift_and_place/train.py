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


def evaluate(model, norm, env_cls, episodes):
    env = env_cls()
    # deterministic: use the mean action, no exploration noise; inputs scaled exactly as during training
    policy = lambda obs: model.predict(norm.normalize_obs(obs), deterministic=True)[0]
    infos, frames = [], None
    for ep in range(episodes):
        f, info = render.rollout(env, policy, seed=10_000 + ep)   # seeds never used in training
        frames = frames or f
        infos.append(info)
    return infos, frames


def summary(infos):
    if "slot_dist" in infos[0]:
        return (f"success {100 * np.mean([i['is_success'] for i in infos]):.0f} %, "
                f"mean final distance to the slot {100 * np.mean([i['slot_dist'] for i in infos]):.1f} cm")
    if "is_success" in infos[0]:
        return (f"success {100 * np.mean([i['is_success'] for i in infos]):.0f} %, "
                f"mean final lift {100 * np.mean([i['lift'] for i in infos]):.1f} cm")
    d = np.array([i["distance"] for i in infos])
    return f"final distance: mean {100 * d.mean():.2f} cm, max {100 * d.max():.2f} cm"


# Lift: smaller updates as training goes on. The learning rate falls linearly from 3e-4 to 0, and bigger
# batches average each update over more episodes. With fixed settings, lift success swung 30-54 % between
# checkpoints instead of climbing: large late updates kept undoing a fragile grasp. Reach keeps its settings.
PPO_SETTINGS = {
    "reach": dict(n_steps=1024, batch_size=512),
    "lift": dict(n_steps=2048, batch_size=1024, learning_rate=lambda progress_left: 3e-4 * progress_left),
}
PPO_SETTINGS["place"] = PPO_SETTINGS["lift"]
# Place after behaviour cloning (--bc): a bigger network (the copy reached 34 % with 256x256, 23 % with 64x64)
# and a smaller learning rate, so PPO refines the copied motion instead of overwriting it.
PPO_SETTINGS["place_bc"] = dict(n_steps=2048, batch_size=1024, learning_rate=lambda progress_left: 1e-5 * progress_left,
                                target_kl=0.01,
                                policy_kwargs=dict(net_arch=[256, 256], features_extractor_class=imitate.NoPrevAction))


def make_model(algo, venv, seed, out, task="reach", device="cpu"):
    if algo == "ppo":
        # MlpPolicy: plain fully-connected networks; gamma 0.98: reward 50 steps ahead counts ~1/e as much as now
        return PPO("MlpPolicy", venv, gamma=0.98, device=device, seed=seed, tensorboard_log=out, verbose=1,
                   **PPO_SETTINGS[task])
    # gradient_steps=-1: one update per transition collected. SB3's default (1 per vector step) would
    # give SAC only 1/n_envs of the updates it expects and make the fallback look worse than it is.
    return SAC("MlpPolicy", venv, gradient_steps=-1, device=device, seed=seed, tensorboard_log=out, verbose=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=TASKS, default="reach")
    p.add_argument("--algo", choices=["ppo", "sac"], default="ppo")
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--steps", type=float, default=3e6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pregrasp", type=float, default=0.0, help="lift/place: fraction of episodes starting grasped")
    p.add_argument("--prescript", type=float, default=0.0, help="place: fraction starting partway through the script")
    p.add_argument("--device", default="cpu", help="cpu, cuda, mps or auto: where the network trains (physics is always CPU)")
    p.add_argument("--bc", help="place: demos file from `python -m so101.imitate`; copy them before PPO")
    p.add_argument("--resume", help="run folder whose model.zip + vecnormalize.pkl to keep training")
    args = p.parse_args()

    scene.save_scene()      # regenerate the XML so it can never be stale
    # sanity checks of physics, rewards and scripts before spending hours training on a broken env
    checks.run_all()
    lift_checks.run_all()
    place_checks.run_all()
    out = os.path.join("runs", f"{args.task}_s{args.seed}_{time.strftime('%Y%m%d-%H%M%S')}")
    os.makedirs(out)
    env_cls, episodes = TASKS[args.task]
    kwargs = {"reach": {}, "lift": {"pregrasp": args.pregrasp},
              "place": {"pregrasp": args.pregrasp, "prescript": args.prescript}}[args.task]
    envs = make_vec_env(env_cls, n_envs=args.envs, vec_env_cls=SubprocVecEnv, seed=args.seed, env_kwargs=kwargs)
    if args.resume:
        venv = VecNormalize.load(os.path.join(args.resume, "vecnormalize.pkl"), envs)
        algo = PPO if args.algo == "ppo" else SAC
        model = algo.load(os.path.join(args.resume, "model.zip"), venv, device=args.device, tensorboard_log=out)
    else:
        venv = VecNormalize(envs, norm_reward=False)   # scale observations only; rewards stay as written
        model = make_model(args.algo, venv, args.seed, out, args.task + ("_bc" if args.bc else ""), args.device)
        if args.bc:
            demos = np.load(args.bc)
            # behaviour cloning: supervised regression of the actor onto the demo actions (no reward involved)
            loss_pi, loss_vf = imitate.pretrain(model, venv, demos)
            print(f"copied {int(demos['episodes'])} demos ({len(demos['obs'])} steps): action error {loss_pi:.4f}")
            venv.training = False       # keep the demos' observation scaling: with it updating, PPO lost the copy in 1M steps
            model.save(os.path.join(out, "bc_model.zip"))           # the copy before PPO touches it
            venv.save(os.path.join(out, "bc_vecnormalize.pkl"))
            print(f"copied policy alone: {summary(evaluate(model, venv, env_cls, episodes)[0])}")
    ckpt = CheckpointCallback(max(1_000_000 // args.envs, 1), os.path.join(out, "checkpoints"),
                              save_vecnormalize=True)
    try:                    # the RL loop: collect n_steps per env, update the networks, repeat until --steps
        model.learn(int(args.steps), callback=ckpt, reset_num_timesteps=not args.resume)   # resume: LR schedule carries on
    except KeyboardInterrupt:
        print(f"stopped early at {model.num_timesteps} steps; saving")
    model.save(os.path.join(out, "model.zip"))
    venv.save(os.path.join(out, "vecnormalize.pkl"))   # the obs scaling is part of the policy
    venv.training = False
    infos, frames = evaluate(model, venv, env_cls, episodes)
    mediapy.write_video(os.path.join(out, "eval.mp4"), frames, fps=60)
    print(f"{summary(infos)} -> {out}")


if __name__ == "__main__":
    main()
