"""Residual RL on top of the copied place policy, trained with domain randomization. Plain script.

    uv run python residual.py check --episodes 40          # base policy alone: no randomization vs randomized
    caffeinate -i uv run python residual.py train --steps 40e6
    uv run python residual.py eval runs/residual_<time> --episodes 200

Why: place-wide is a behaviour-cloned copy of a hand-written script (policy-wide/README.md). It scores ~54-67 % in sim
with the real-arm view on today's scenes (place-v3 only ~31 %: it was trained on the narrow layout), but it never saw a wrong calibration, a weaker servo or a shifted camera, so on the real arm small
errors add up. Fine-tuning the whole copy with PPO wore it down (80 -> 46 %, docs/1-real2sim2real/place-ledger.md run 11). Here
the copy stays frozen and PPO learns only a small correction added to its actions (residual RL, as in ResiP,
arXiv 2407.16677), in a sim where every episode is a little wrong in the ways the real arm is:

- servo strength: arm joints 1.6-2.3 N m (the real STS3215 C001 at 7.4 V: ~1.9; the sim model had 2.94, the 12 V one)
- gripper strength: 0.9-1.47 N m (LeRobot's 50 % limit on the 7.4 V servo is ~0.95; the sim had 1.47). With the
  arm and gripper both weakened the base alone placed 10 % (40 scenes); the real arm keeps LeRobot's 50 %
- joint calibration: each arm joint reads off by N(0, JOINT_ERR); the policy sees, and computes the tip from, the
  wrong angles (as a hand-made `real.py zero` would)
- camera: one shared offset N(0, CAM_BIAS) on the vial detection and the rack (a camera pose error moves both)
- strain: a penalty when a joint target runs far ahead of the joint (the shoulder lift's gears broke on 2026-11-12)

The correction starts at zero (SB3 initialises the action layer near 0), so step 0 is exactly place-wide.

Key ideas for a newcomer:
- Domain randomization: change the sim's physics and sensor errors a little every episode, so the policy has to
  work across a range of worlds; the hope is that the real arm falls somewhere inside that range.
- Residual policy: action = base action + a learned correction. The base already does the task; RL only has to learn
  the small fix, which is easier and keeps the base's behaviour when the correction is near zero.
"""
import argparse
import os
import time
from multiprocessing import Pool

import gymnasium as gym
import mujoco
import numpy as np

from so101.env import SUBSTEPS
from so101.place import RACK_TOP, place_obs, slot_xy
from tracked_place import VAL_SEEDS, TrackedPlaceEnv, load_policy

ARM_FORCE, GRIP_FORCE = (1.6, 2.3), (0.9, 1.47)   # N m, sampled per episode
JOINT_ERR = np.radians(2.0)                        # per-joint calibration error (std)
CAM_BIAS = 0.01                                    # m, shared camera offset on vial + rack (std)
STRAIN, LAG_FREE = 2.0, 0.1                        # penalty per rad^2 of target lead beyond 0.1 rad
# 20 swamped the task: the base alone strains ~0.3/step on the weak servos, so 20 cost ~6/step against a few for
# placing, and training success fell 0.16 -> 0.02 in 4.7M steps (2026-11-12). At 2 strain still costs, but less than placing pays.
SCALE = 0.3                                        # the correction can move each action by at most this


class RobustPlaceEnv(TrackedPlaceEnv):
    """TrackedPlaceEnv (the real-arm view) plus per-episode randomization. dr=False: exactly TrackedPlaceEnv."""

    def __init__(self, dr=True, **kw):
        self.dr, self.e = dr, np.zeros(6)          # e: this episode's calibration error per joint (rad)
        super().__init__(**kw)
        self.fk = mujoco.MjData(self.model)        # forward kinematics of the (mis)read angles

    def reset(self, seed=None, options=None):
        """A new scene, then a new random 'wrong world' for this episode (if dr)."""
        super().reset(seed=seed, options=options)
        if self.dr:
            rng = self.np_random
            # servo strength: actuator_forcerange caps each motor's torque at [-f, f]; arm joints 0-4, gripper 5
            self.model.actuator_forcerange[:5] = np.outer(rng.uniform(*ARM_FORCE, 5), [-1, 1])
            self.model.actuator_forcerange[5] = np.array([-1, 1]) * rng.uniform(*GRIP_FORCE)
            # calibration: a fixed offset added to each arm joint's reading (not the gripper) for the whole episode
            self.e = np.r_[rng.normal(0, JOINT_ERR, 5), 0]
            # camera: one (x, y) offset moves both the detected vial and the detected rack slot
            camera_bias = rng.normal(0, CAM_BIAS, 2)
            self.tracker.pos[:2] += camera_bias
            self.slot_seen = self.slot_seen + camera_bias
            self.q_prev = self._q()                # re-read with the new calibration error
        return self._obs(), {}

    def _q(self):
        """Joint angles as the policy sees them: quantised (TrackedPlaceEnv) plus the calibration error."""
        return super()._q() + self.e

    def _obs(self):
        """As TrackedPlaceEnv._obs, but the tip pose comes from the misread angles, as on a miscalibrated real arm."""
        if self.tracker is None:
            return super()._obs()
        data, joint_angles = self.data, self._q()
        # copy the true state into the private MjData, overwrite the arm joints with the misread angles, and
        # compute body/site poses only (mj_kinematics: no physics, no time step)
        self.fk.qpos[:] = data.qpos
        self.fk.qpos[self.qadr] = joint_angles
        mujoco.mj_kinematics(self.model, self.fk)  # where the arm thinks the tip is
        tip, tip_rotation = self.fk.site_xpos[self.tip].copy(), self.fk.site_xmat[self.tip].reshape(3, 3)
        pos, axis = self.tracker.update(joint_angles, self.q_prev, data.ctrl, tip, tip_rotation)
        joint_vel = (joint_angles - self.q_prev) / (SUBSTEPS / 240)   # finite difference over one policy step
        self.q_prev = joint_angles
        return place_obs(joint_angles, joint_vel, tip, pos, axis, self.prev_action,
                         np.array([*self.slot_seen, RACK_TOP]), self.t / self.episode_steps)

    def step(self, action):
        """PlaceEnv's step, minus a strain penalty for targets that run far ahead of the joints."""
        obs, reward, terminated, truncated, info = super().step(action)
        # how far each arm joint's target (ctrl) is from where the joint really is (qpos)
        lag = np.abs(self.data.ctrl[:5] - self.data.qpos[self.qadr][:5])
        strain = float(np.sum(np.maximum(lag - LAG_FREE, 0) ** 2))   # only the part beyond LAG_FREE, squared
        info["strain"] = strain
        return obs, reward - STRAIN * strain, terminated, truncated, info


class ResidualEnv(gym.Wrapper):
    """Action = frozen base action + SCALE * correction. The correction policy sees the observation and the base's
    action (43 numbers)."""

    def __init__(self, env=None, base="policy-wide", **kw):
        super().__init__(env or RobustPlaceEnv(**kw))
        self.base = load_policy(base)              # the frozen behaviour-cloned policy: obs -> action, never trained
        # 37 observation numbers + the base's 6 actions
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (43,), np.float32)

    def _wrap(self, obs):
        """Ask the base for its action now (stored for step) and append it to the observation."""
        self.a0 = self.base(obs)
        return np.concatenate([obs, self.a0]).astype(np.float32)

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        return self._wrap(obs), info

    def step(self, correction):
        # correction clipped to -1..1, scaled to at most SCALE, added to the base action; the sum clipped to the
        # env's action range -1..1
        action = np.clip(self.a0 + SCALE * np.clip(correction, -1, 1), -1, 1)
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._wrap(obs), reward, terminated, truncated, info


def load_residual(folder):
    """obs (43) -> correction, from a trained run folder (or a checkpoint's model + vecnormalize)."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    # the dummy env only supplies the observation shape for the saved scaling statistics
    vec_normalize = VecNormalize.load(os.path.join(folder, "vecnormalize.pkl"), DummyVecEnv([ResidualEnv]))
    vec_normalize.training = False             # freeze the scaling statistics: evaluation must not change them
    model = PPO.load(os.path.join(folder, "model.zip"), device="cpu")
    return lambda obs: model.predict(vec_normalize.normalize_obs(obs), deterministic=True)[0]


def episode(args):
    """(placed, mean strain) for one validation scene. args = (residual folder or None, dr, seed)."""
    folder, dr, seed = args
    env = ResidualEnv(dr=dr)
    # no folder: a zero correction, i.e. the base policy alone
    correction_policy = load_residual(folder) if folder else (lambda obs: np.zeros(6))
    obs, _ = env.reset(seed=seed)
    done, strain = False, []
    while not done:
        obs, _, terminated, truncated, info = env.step(correction_policy(obs))
        strain.append(info["strain"])
        done = terminated or truncated
    return bool(info["is_success"]), float(np.mean(strain))


def measure(folder, dr, episodes, workers=8):
    """Placed fraction and mean strain over `episodes` validation scenes, one process per worker."""
    with Pool(workers) as pool:
        results = pool.map(episode, [(folder, dr, VAL_SEEDS + i) for i in range(episodes)])
    return np.mean([result[0] for result in results]), np.mean([result[1] for result in results])


def train(args):
    """PPO on the correction only (the base stays frozen), then evaluate with and without randomization."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
    out = os.path.join("runs", f"residual_s{args.seed}_{time.strftime('%Y%m%d-%H%M%S')}")
    os.makedirs(out)
    # args.envs env copies, each in its own process (SubprocVecEnv), stepped together
    envs = make_vec_env(ResidualEnv, n_envs=args.envs, vec_env_cls=SubprocVecEnv, seed=args.seed,
                        env_kwargs={"prescript": args.prescript})
    venv = VecNormalize(envs, norm_reward=False)   # rescale observations with running mean/std; rewards untouched
    # gamma 0.98: how much future reward counts; n_steps per env per update, split into batches of batch_size;
    # learning rate falls linearly to 0 (left: fraction of training left); log_std_init -1: start with small
    # exploration noise (std ~0.37) so the early corrections stay small
    model = PPO("MlpPolicy", venv, gamma=0.98, n_steps=2048, batch_size=1024, seed=args.seed, device="cpu",
                learning_rate=lambda left: 1e-4 * left, tensorboard_log=out, verbose=1,
                policy_kwargs=dict(net_arch=[256, 256], log_std_init=-1.0))
    # save model + observation scaling every 1M env steps (the interval counts vector steps)
    checkpoint = CheckpointCallback(max(1_000_000 // args.envs, 1), os.path.join(out, "checkpoints"),
                                    save_vecnormalize=True)
    try:
        model.learn(int(args.steps), callback=checkpoint)
    except KeyboardInterrupt:
        print(f"stopped early at {model.num_timesteps} steps; saving")
    model.save(os.path.join(out, "model.zip"))
    venv.save(os.path.join(out, "vecnormalize.pkl"))
    for dr in (False, True):
        rate, strain = measure(out, dr, args.episodes)
        print(f"{'randomized' if dr else 'no randomization':17s} base + correction: placed {100 * rate:.1f} %, "
              f"strain {strain:.3f}", flush=True)
    print("->", out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cmd", choices=["check", "train", "eval"])
    parser.add_argument("folder", nargs="?", help="eval: run folder (or checkpoint folder with model.zip + vecnormalize.pkl)")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--steps", type=float, default=40e6)
    parser.add_argument("--envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--prescript", type=float, default=0.2, help="fraction of episodes starting partway through the script")
    args = parser.parse_args()
    if args.cmd == "train":
        return train(args)
    # check: the base alone (folder None); eval: base + the trained correction
    for dr in (False, True):
        rate, strain = measure(args.folder if args.cmd == "eval" else None, dr, args.episodes)
        print(f"{'randomized' if dr else 'no randomization':17s} {'base + correction' if args.cmd == 'eval' else 'base alone'}"
              f": placed {100 * rate:.1f} %, strain {strain:.3f}", flush=True)


if __name__ == "__main__":
    main()
