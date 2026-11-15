"""TrackedLiftEnv with per-episode randomization, to fine-tune lift-tracked for a weaker, miscalibrated arm. Plain module.

    uv run python train.py --task lift-robust --resume policy-tracked --pregrasp 0.3 --envs 8 --steps 2e7

Same randomization as ../lift_and_place/residual.py: arm servos 1.6-2.3 N m (weaker than the real 12 V servo's
2.94, which the sim models), gripper 0.9-1.47 N m, each arm joint reading off by N(0, 2 deg) (the policy sees,
and computes the tip from, the wrong angles), a shared 1 cm camera offset on the vial detection, and a penalty when
a joint target runs more than 0.1 rad ahead of the joint (the real shoulder lift's gears broke on 2026-11-12).

Domain randomization (the idea behind this file): the simulator never matches the real arm exactly (motor strength,
sensor offsets, camera error). Instead of guessing the one right value, each training episode draws new values from
a range that should contain the real ones. A policy that succeeds across the whole range is more likely to succeed
on the real arm too, which is then just one more sample from that range.

Result: the fine-tune gave no real gain over policy-tracked, which stays the deployed lift policy.

How this fits: LiftEnv (so101/lift.py) is the lift task with the true vial pose; TrackedLiftEnv (tracked.py) limits
the observation to what the real arm can know (encoder-rounded angles, a vial seen once by the camera, then followed
from the jaw). RobustLiftEnv here adds the randomized errors on top. train.py --task lift-robust trains on it,
starting from an existing policy (--resume); real.py runs the result on the arm.

Key ideas for a newcomer:
- Fine-tuning: continue training an already working policy instead of starting from random weights. Cheaper, and
  the policy keeps most of what it knew, if the new training doesn't wear it down.
- PPO (Proximal Policy Optimization): the RL method used here. It tries actions, scores them with the reward, and
  nudges the network toward the better ones in small, clipped steps.
- Belief vs truth: the policy sees what a miscalibrated arm would believe (wrong joint angles, shifted vial). The
  physics, the reward and the success test still use the true state, just as the real world does.
- Servo torque limit: the most turning force a motor can give. A weaker motor falls behind its target under load.
"""
import mujoco
import numpy as np

from so101 import lift
from so101.env import SUBSTEPS
from tracked import TrackedLiftEnv

ARM_FORCE, GRIP_FORCE = (1.6, 2.3), (0.9, 1.47)   # N m, sampled per episode
# (each servo's maximum torque: the sim clips the actuator's force to +-this, like a weaker or stronger motor)
JOINT_ERR = np.radians(2.0)            # std of the fixed per-episode error in each arm joint's reading (calibration)
CAM_BIAS = 0.01                        # std (m) of the per-episode camera offset added to the vial's x and y
STRAIN, LAG_FREE = 2.0, 0.1            # 20 swamped the task reward in the place run (see residual.py)
# Strain penalty: a target more than LAG_FREE rad ahead of its joint means the servo is pushing hard against
# something (position servos push harder the further away the target is). Each step costs STRAIN * sum(excess^2).


class RobustLiftEnv(TrackedLiftEnv):
    """TrackedLiftEnv with motor strength, joint-reading error and camera error re-drawn every episode, plus a
    reward penalty for straining the servos. Physics truth (reward, success) is unchanged otherwise."""

    def __init__(self, *args, **kwargs):
        """Arguments as for TrackedLiftEnv."""
        self.e = np.zeros(6)               # this episode's joint-reading errors (rad); zero until the first reset
        super().__init__(*args, **kwargs)
        # a second MjData: a scratch copy for forward kinematics at the *believed* angles, so the real sim state
        # (self.data) is never disturbed
        self.fk = mujoco.MjData(self.model)

    def reset(self, seed=None, options=None):
        """Reset as TrackedLiftEnv does, then draw this episode's random arm strength, joint errors and camera bias."""
        super().reset(seed=seed, options=options)
        rng = self.np_random                # the env's seeded random generator (reproducible episodes)
        # random torque limit per arm servo: forcerange rows are [-limit, +limit]
        self.model.actuator_forcerange[:5] = np.outer(rng.uniform(*ARM_FORCE, 5), [-1, 1])
        self.model.actuator_forcerange[5] = np.array([-1, 1]) * rng.uniform(*GRIP_FORCE)
        # fixed for the whole episode: a calibration error is constant, not fresh noise every step
        self.e = np.r_[rng.normal(0, JOINT_ERR, 5), 0]     # the gripper (index 5) reads true
        self.tracker.pos[:2] += rng.normal(0, CAM_BIAS, 2)  # shift the detected vial as a camera offset would
        self.q_prev = self._q()             # re-read now that self.e has changed
        return self._obs(), {}

    def _q(self):
        """Encoder-rounded angles plus this episode's fixed reading error: what a miscalibrated arm would report."""
        return super()._q() + self.e

    def _obs(self):
        """As TrackedLiftEnv._obs, except the tip pose comes from the (wrong) believed angles, as on the real arm."""
        if self.tracker is None:            # inside LiftEnv.reset, before the simulated camera has "seen" the vial
            return super()._obs()
        data, joint_angles = self.data, self._q()
        self.fk.qpos[:] = data.qpos         # copy the full state (vial too), then overwrite the arm with the
        self.fk.qpos[self.qadr] = joint_angles   # believed angles
        mujoco.mj_kinematics(self.model, self.fk)      # where the arm thinks the tip is
        tip, tip_rotation = self.fk.site_xpos[self.tip].copy(), self.fk.site_xmat[self.tip].reshape(3, 3)
        pos, axis = self.tracker.update(joint_angles, self.q_prev, data.ctrl, tip, tip_rotation)
        # finite-difference joint speed over one 60 Hz step, as in TrackedLiftEnv
        joint_velocities = (joint_angles - self.q_prev) / (SUBSTEPS / 240)
        self.q_prev = joint_angles
        return lift.lift_obs(joint_angles, joint_velocities, tip, pos, axis, self.prev_action)

    def step(self, action):
        """TrackedLiftEnv.step, minus the strain penalty (also reported as info["strain"])."""
        obs, reward, terminated, truncated, info = super().step(action)
        # how far each arm joint's target (ctrl) runs ahead of its true angle (qpos), in rad
        lag = np.abs(self.data.ctrl[:5] - self.data.qpos[self.qadr][:5])
        # only lag beyond LAG_FREE counts, squared: normal small lag is free, large lag costs a lot
        info["strain"] = float(np.sum(np.maximum(lag - LAG_FREE, 0) ** 2))
        return obs, reward - STRAIN * info["strain"], terminated, truncated, info
