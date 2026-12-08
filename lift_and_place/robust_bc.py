"""Make a place policy: record the hand-written script at its own speed, copy it into a network. Plain script.

    caffeinate -i uv run python robust_bc.py collect --demos 5000      # -> demos/place_slow.npz (~1 h)
    uv run python robust_bc.py collect --expert replan --out demos/place_replan.npz   # the re-planning expert instead
    uv run python robust_bc.py collect --expert replan --view loop --out demos/place_loop.npz   # ... in deploy mode, in the arm's control loop
    uv run python robust_bc.py train --seed 0                          # -> runs/robustbc_place_slow_s0_<time>
    uv run python robust_bc.py eval runs/robustbc_place_slow_s0_<time> --episodes 200
    uv run python robust_bc.py video policy-slow --scene 3             # videos/: the script, then its copy

This is how policy-slow was made (seed 1 of 5). Why speed 1.0: place-wide copied the script played 1.5x faster, to
fit a 10 s episode. Replayed that way the script places 50 % of wide scenes, 37 % on a weaker arm (1.6-2.3 N m) and
2 % with a weak gripper as well. At its own speed it places 80 %, 75 % and 60 % (60 scenes each, 2026-11-13): the
speed-up was the brittle part, and a copy can't beat what it copies. So: speed 1.0 and a 14 s episode (STEPS). The
policy's progress input is t / STEPS, so it must be run with STEPS too.

Tried and archived (2026-11-15): recording the demos through randomized arms (--view full / forces / tracked) gave
no gain over this plain recording; see archive/README.md on the branch yusuf-full.

How this fits: so101/place.py has the task (PlaceEnv) and the hand-written script; so101/imitate.py turns script
runs into demonstrations and copies them into a network. This file runs that pipeline: collect (record the script)
-> train (copy it, then evaluate) -> a policy folder that tracked_place.py and real_place.py can load.
failure_loop/loop.py reuses copy() to add demos where the policy failed.

Key ideas for a newcomer:
- Behaviour cloning (BC): supervised learning on (observation, action) pairs recorded from an expert, here the
  script. No reward and no trial and error; the network just learns to output the expert's action for each input.
- A copy is only as good as its demos, and it only knows the situations the demos visited. So the demos should be
  recorded the way the policy will be run: same speed, same episode length.
- Validation scenes (VAL_SEEDS): scene seeds used only for scoring, never for demos, so a score is not inflated
  by scenes the copy has already seen.
- multiprocessing.Pool: runs many independent episodes at once, one per CPU worker.
"""
import argparse
import functools
import os
import time
from multiprocessing import Pool

import numpy as np

from so101 import imitate
from so101.place import PlaceEnv
from tracked_place import VAL_SEEDS, RobustPlaceEnv, load_policy

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = 840        # 14 s at 60 Hz: the script's timeline at speed 1.0 is ~11.5 s, plus time to settle
SPEED = 1.0        # play the script at its own speed (imitate.py's default is 1.5x, to fit a 10 s episode)


def record(seed):
    """One demo of scene `seed` (PlaceEnv's true state), or None if the script failed there."""
    return imitate.demo(seed, env=PlaceEnv(episode_steps=STEPS), speed=SPEED)


def record_replan(seed, view="state"):
    """One demo of scene `seed` by the re-planning expert (so101/expert.py), recorded as imitate.demo records the
    script: the clean action is saved, the executed one gets imitate.NOISE, same noise stream; None if it failed.
    Why: the script is the copy's ceiling (72 % of the test scenes with this noise); this expert places 90-94 %
    (lift_and_place/expert_eval.py, 2026-12-06). view: "state" records PlaceEnv's true state (as policy-slow);
    "tracked" records what the real arm would see (TrackedPlaceEnv, compare.py's view) while the expert still acts
    on the true state."""
    from so101.expert import PlaceExpert
    if view == "tracked":
        from tracked_place import TrackedPlaceEnv
        env = TrackedPlaceEnv(episode_steps=STEPS)
    else:
        env = PlaceEnv(episode_steps=STEPS)
    obs, _ = env.reset(seed=seed)
    expert, rng = PlaceExpert(env), np.random.default_rng(seed)
    observations, actions, rewards = [], [], []
    for _ in range(env.episode_steps):
        action = expert.act()
        observations.append(obs)
        actions.append(action)
        obs, reward, done, truncated, info = env.step(np.clip(action + imitate.NOISE * rng.standard_normal(6), -1, 1))
        rewards.append(reward)
        if done or truncated:
            break
    if not info["is_success"]:
        return None
    returns = np.zeros(len(rewards))
    for i in reversed(range(len(rewards))):
        returns[i] = rewards[i] + imitate.GAMMA * (returns[i + 1] if i + 1 < len(rewards) else 0.0)
    return np.array(observations), np.array(actions), returns


def record_loop(seed):
    """One demo of scene `seed` by the deploy-mode expert inside the arm's own control loop (real_place.run_place on
    PlaceSimArm, exact arm, as lift_and_place/expert_loop_eval.py scores it): the inputs the loop gives the policy
    (12-bit readings, the tracker's vial, the guard, LEAD, one grasp, the run ends 60 steps after the release) and
    the clean action; the executed one gets imitate.NOISE. None if it failed. Rewards: PlaceEnv's, from the sim state
    after each step. Why (2026-12-06): copies of demos recorded in PlaceEnv placed 12 % in this loop (policy-slow
    65 %); the deploy expert places 75 % here."""
    import contextlib
    import io
    from expert_loop_eval import expert_policy, fresh_arm
    import real_place as rp
    from so101.lift import vial_pose
    from so101.place import (PLACED, RACK_TOP, SMOOTH, is_airborne, is_grasped, is_placed, place_reward, slot_xy,
                             vial_low_end)
    rng, record, rewards, executed, placed = np.random.default_rng(seed), [], [], [], []
    with contextlib.redirect_stdout(io.StringIO()):
        arm = fresh_arm(seed, None, None)
        env, m, d = arm.env, arm.m, arm.d
        slot, vial = env.slot, vial_pose(m, d)
        top = np.array([*slot_xy(d, slot), RACK_TOP])
        inner = expert_policy(arm, noise=imitate.NOISE, rng=rng, record=record)

        def reward():
            pos, axis = vial_pose(m, d)
            low, grasped = vial_low_end(m, d), is_grasped(m, d)
            if is_placed(m, d, slot, env.slot0):
                r = 0.0 if placed else PLACED          # paid once, as PlaceEnv (whose episode ends there)
                placed.append(True)
            else:
                r = place_reward(d.site_xpos[env.tip], pos, axis, low - env.z0, grasped, grasped and is_airborne(m, d),
                                 slot_xy(d, slot), RACK_TOP - low, float(np.linalg.norm(d.joint("vial0_free").qvel[:3])))
            jerk = float(np.sum((executed[-1] - executed[-2]) ** 2)) if len(executed) > 1 else 0.0
            return r - SMOOTH * jerk

        def policy(obs):
            if executed:
                rewards.append(reward())
            action = inner(obs)
            executed.append(np.asarray(action, float))
            return action
        rp.run_place(arm, policy, vial, top, rp.real.MAX_DELTA, False, 0.0)
        if executed:
            rewards.append(reward())
    if not record or not is_placed(m, d, slot, env.slot0):
        return None
    returns = np.zeros(len(rewards))
    for i in reversed(range(len(rewards))):
        returns[i] = rewards[i] + imitate.GAMMA * (returns[i + 1] if i + 1 < len(rewards) else 0.0)
    observations, actions = (np.array(x) for x in zip(*record))
    return observations, actions, returns


def collect(args):
    """Try the expert (--expert: the script, or the re-planning expert) on --demos scenes, keep the ones it placed,
    and save every step of them to one .npz file."""
    with Pool(args.workers) as pool:
        # DEMO_SEEDS + i: demo scenes never overlap training, test or validation scenes; `if d` drops failures
        recorder = (record if args.expert == "script" else record_loop if args.view == "loop"
                    else functools.partial(record_replan, view=args.view))
        demos = [d for d in pool.map(recorder, [imitate.DEMO_SEEDS + i for i in range(args.demos)]) if d]
    # each demo is (obs, actions, returns) per step; zip(*demos) groups them by kind, concatenate joins the episodes
    obs, actions, returns = (np.concatenate(x).astype(np.float32) for x in zip(*demos))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(args.out, obs=obs, actions=actions, returns=returns, episodes=len(demos), tried=args.demos)
    print(f"{len(demos)}/{args.demos} demos, {len(obs)} steps -> {args.out}")


def copy(demos_file, seed):
    """Copy the demos into a fresh network (imitate.pretrain: supervised, no reward) and save it as a policy folder.
    Returns the folder (runs/robustbc_<demos>_s<seed>_<time>). Also used by failure_loop/loop.py."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    name = os.path.splitext(os.path.basename(demos_file))[0]               # which demos: keeps parallel runs apart
    out = os.path.join(HERE, "runs", f"robustbc_{name}_s{seed}_{time.strftime('%Y%m%d-%H%M%S')}")
    os.makedirs(out)
    venv = VecNormalize(DummyVecEnv([PlaceEnv]), norm_reward=False)   # only supplies shapes and holds the obs scaling
    # An SB3 PPO model is just the container: its actor network (31 -> 256 -> 256 -> 6) is what pretrain fits, and
    # PPO's own settings are never used (no RL after the copy; PPO fine-tunes only made copies worse). These are the
    # settings every shipped copy was made with (the archived train.py's "place_bc"); keep them so seeds reproduce.
    # device: a CUDA GPU when PyTorch has one (2026-11-26: copying took 2 h 16 min on a laptop CPU, 99 % of a copy's
    # time), else the CPU; SO101_BC_DEVICE=cpu forces the CPU. The same seed gives a slightly different copy on a GPU.
    # The saved policy loads on the CPU either way (tracked_place.load_policy).
    import torch
    device = os.environ.get("SO101_BC_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    model = PPO("MlpPolicy", venv, gamma=0.98, device=device, seed=seed, tensorboard_log=out, verbose=1,
                n_steps=2048, batch_size=1024, learning_rate=lambda progress_left: 1e-5 * progress_left, target_kl=0.01,
                policy_kwargs=dict(net_arch=[256, 256], features_extractor_class=imitate.NoPrevAction))
    demos = np.load(demos_file)
    loss, _ = imitate.pretrain(model, venv, demos)   # loss: mean squared error between copied and demo actions
    venv.training = False                     # freeze the input scaling at the demo statistics before saving it
    model.save(os.path.join(out, "model.zip"))
    venv.save(os.path.join(out, "vecnormalize.pkl"))
    print(f"copied {int(demos['episodes'])} demos ({len(demos['obs'])} steps): action error {loss:.4f} -> {out}", flush=True)
    return out


def train(args):
    """`train`: copy() the demos, then evaluate the copy."""
    args.folder = copy(args.demos_file, args.seed)
    evaluate(args)


def episode(job):
    """(placed, mean strain) for one validation scene. job = (policy folder, randomized?, seed)."""
    folder, dr, seed, cam = job
    # same episode length as the demos: the policy's progress input is t / STEPS
    policy, env = load_policy(folder), RobustPlaceEnv(dr=dr, cam=cam, episode_steps=STEPS)
    obs, _ = env.reset(seed=seed)
    done, strain = False, []   # strain: how far the joint targets ran ahead of the joints (RobustPlaceEnv)
    while not done:
        obs, _, terminated, truncated, info = env.step(policy(obs))
        strain.append(info["strain"])
        done = terminated or truncated
    return bool(info["is_success"]), float(np.mean(strain))


def evaluate(args):
    """Score policy folder args.folder on --episodes validation scenes, first on an ideal arm, then on randomized ones.
    Both use the real-arm view (RobustPlaceEnv), so they show what the real arm's sensing costs and what its errors
    cost on top."""
    for dr in (False, True):
        with Pool(args.workers) as pool:
            results = pool.map(episode, [(args.folder, dr, VAL_SEEDS + i, args.cam) for i in range(args.episodes)])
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
    # noise=0: the clean script (demos jiggle the executed action so the copy also sees small mistakes)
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
    parser.add_argument("--expert", choices=["script", "replan"], default="script",
                        help="collect: the hand-written script, or the re-planning expert (so101/expert.py)")
    parser.add_argument("--view", choices=["state", "tracked", "loop"], default="state",
                        help="collect --expert replan: record the true state, the real-arm view, or (loop) the expert "
                             "in deploy mode inside the arm's control loop (real_place.run_place)")
    parser.add_argument("--out", default="demos/place_slow.npz")
    parser.add_argument("--demos-file", default="demos/place_slow.npz")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scene", type=int, default=0, help="video: which validation scene")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cam", type=float, default=0.0, help="eval: wall-camera view, camera pose error std (m/axis)")
    args = parser.parse_args()
    {"collect": collect, "train": train, "eval": evaluate, "video": video}[args.cmd](args)
