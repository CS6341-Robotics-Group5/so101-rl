"""What the real arm knows about the vial, for deployment (real.py) and training (TrackedLiftEnv). Plain module.

LiftEnv shows the policy the true vial pose every step. On the real arm it comes from one camera detection before
the episode, then from VialTracker. lift-v1 drops from 93 % to ~50 % in sim with that view (real.py run --sim), so
TrackedLiftEnv trains with it: uv run python train.py --task lift-tracked --resume ../archive/lift/policy --pregrasp 0.3 ...

How this fits: camera (vision.py) -> one vial pose -> VialTracker (here) -> policy observation -> joint targets ->
LeRobot (real.py). The policy (a neural network trained with PPO, a reinforcement-learning method) expects the vial's
centre and axis in every one of its 30-number observations, 60 times a second. The camera only looks once, with the
arm parked out of the way, because the arm blocks its view during the grasp. So this module fills the gap:
- Dead reckoning: the vial is assumed to stay where it was seen until the jaws hold it; after that it is assumed to
  move rigidly with the gripper tip, so its pose comes from the arm's own joint angles (forward kinematics).
- Grasp test without touch sensors: "held" is inferred from the jaw being told to close but stopping part-way, because
  something is between the jaws. The thresholds differ between sim and the real arm (its jaw is slower).
- Sim-to-real gap: a policy only works if what it sees at deployment matches what it saw in training. LiftEnv gave
  the true vial pose; the real arm can't, so TrackedLiftEnv retrains with exactly this tracker's (worse) view.
"""
import numpy as np

from so101 import lift, scene
from so101.env import SUBSTEPS
from so101.lift import LiftEnv

TICK = 2 * np.pi / 4096                # STS3215 encoder step (rad)
# (The servo's position sensor counts 4096 steps per turn, so real angle readings come in multiples of TICK.)
DETECT_POS, DETECT_YAW = 0.005, np.radians(3)   # camera error (vision.py on sim renders: median 4.8 mm, < 2 deg)
# Used as noise in TrackedLiftEnv.reset, so training sees camera-sized errors in the starting vial pose.
# Vial-in-hand test (no touch sensing on the real arm): the jaw is told to close but has stalled short of closed.
# Sim: holding a vial the jaw stops at 0.01-0.18 rad, an empty close reaches -0.13.  # TODO: check on the real arm
HOLD_Q = (-0.05, 0.4)
HOLD_STILL = 0.01                      # ... jaw moved less than this (rad) since the last step
HOLD_NEAR = 0.04                       # ... and the tip is within 4 cm of where we think the vial is
# Real arm (session 2): LeRobot's soft servo gains make the jaw close at half the sim's speed, so it only reaches the
# vial after the arm starts rising, and the policy reopens before the jaw stalls. The joint readings also put the tip
# up to 3 cm low while pressing. So: count the vial as held once the jaw closes past 0.25 near it, without waiting for
# a stall; an empty close still shows (-0.15..-0.17, below -0.13) and unlocks. Holding a vial it settles at +0.07.
REAL_HOLD_Q, REAL_HOLD_NEAR = (-0.13, 0.25), 0.06
# Vial centre in the tip's frame while held (sim, 28 grasps): x (along the approach) -13 mm, std 7; z (sideways)
# -10 mm, std 2. y runs along the vial (the grip point varies, std 7), and the vial's axis lines up with it.
IN_HAND_X, IN_HAND_Z = -0.013, -0.010
# Index 5 of q / target is the jaw (rad): about -0.16 fully shut, ~+0.07 closed on a vial, ~1.7 fully open (real arm).


class VialTracker:
    """The vial pose the policy is given. Starts from the camera (or a hand measurement) and stays put; once the jaws
    hold the vial it rides along with the tip, since the camera can't see it well inside the gripper.

    ponytail: the vial is assumed not to move until grasped, and a slip only shows once the jaw closes on nothing.
    Re-detecting with the camera whenever the vial is clear of the gripper only got lift-v1 from 51 to 59-67 % in sim
    (an oracle test), so the policy is trained with this view instead (TrackedLiftEnv)."""

    def __init__(self, pos, axis, real=False):
        """pos: vial centre (m, sim/world frame). axis: unit vector pointing to the cap. real: use the real-arm
        grasp thresholds (REAL_HOLD_*), which TrackedLiftEnv also uses since the sim jaw was slowed to match."""
        # self.rel: None while the vial is on the mat; while held, (centre, axis) in the tip's own frame
        self.pos, self.axis, self.rel, self.real = np.array(pos, float), np.array(axis, float), None, real
        self.near = False                       # the tip came near the vial since the jaw was told to close

    def update(self, joint_angles, prev_joint_angles, target, tip, tip_rotation):
        """Called once per control step. joint_angles / prev_joint_angles: joint angles now and last step (rad);
        target: the joint command just sent (target[5] < 0 means "close the jaw"); tip, tip_rotation: gripper tip
        position and 3x3 rotation matrix (world frame). Returns the (pos, axis) to put in the policy's observation."""
        # pick the grasp-test thresholds: the real arm's slower jaw needs looser ones (see REAL_HOLD_Q above)
        (hold_lo, hold_hi), near_radius = (REAL_HOLD_Q, REAL_HOLD_NEAR) if self.real else (HOLD_Q, HOLD_NEAR)
        # "near" latches while the jaw is commanded closed, so the tip may drift away (arm rising) and still count
        self.near = target[5] < 0 and (self.near or np.linalg.norm(self.pos - tip) < near_radius)
        # real jaw: no stall wait (it is too slow, see above)
        still = self.real or abs(joint_angles[5] - prev_joint_angles[5]) < HOLD_STILL
        # grasp test: told to close, stopped inside the "something is between the jaws" band, near the vial
        held = target[5] < 0 and hold_lo < joint_angles[5] < hold_hi and still and self.near
        if self.rel is None and held:
            # vial pose in the tip's frame: centred in the jaws as in sim grasps; only the grip point along the
            # vial (y) and the cap direction come from the estimate
            # (R.T rotates a world vector into the tip's own frame; R rotates it back, used below every step)
            # (here R is tip_rotation; for a rotation matrix the transpose is its inverse)
            along, cap = tip_rotation.T @ (self.pos - tip), tip_rotation.T @ self.axis
            self.rel = (np.array([IN_HAND_X, along[1], IN_HAND_Z]), np.array([0.0, 1.0 if cap[1] >= 0 else -1.0, 0.0]))
        elif self.rel is not None and (target[5] > 0.3 or joint_angles[5] < hold_lo):
            self.rel = None                     # let go, or the jaw closed on nothing (slipped): back on the mat
            self.pos[2], self.axis[2] = scene.MAT_TOP + 0.0158, 0.0   # assume it fell flat where it was last tracked
            self.axis /= np.linalg.norm(self.axis)
        if self.rel is not None:                # held: the vial rides along with the tip (rigid attachment)
            # tip-frame offset -> world frame: rotate by the tip's orientation, then add the tip's position
            self.pos, self.axis = tip + tip_rotation @ self.rel[0], tip_rotation @ self.rel[1]
        return self.pos.copy(), self.axis.copy()


class TrackedLiftEnv(LiftEnv):
    """LiftEnv observed the way the real arm sees it: 12-bit encoder angles, speeds from differences between steps,
    and the vial pose from a noisy detection + VialTracker. Rewards and success still use the true state.

    Only the observation changes; the physics and reward don't. Training on what the real arm will actually see is
    the cheapest way to shrink the sim-to-real gap."""

    def reset(self, seed=None, options=None):
        """Reset the sim, then start a VialTracker from a noisy copy of the true vial pose (a simulated detection)."""
        self.tracker = None
        super().reset(seed=seed, options=options)
        pos, axis = lift.vial_pose(self.model, self.data)
        rng = self.np_random                # the env's seeded random generator (reproducible episodes)
        # pretend the camera saw it: true pose plus camera-sized noise in x, y and heading (z is known: on the mat)
        yaw = np.arctan2(axis[1], axis[0]) + rng.normal(0, DETECT_YAW)
        self.tracker = VialTracker(pos + [*rng.normal(0, DETECT_POS, 2), 0], [np.cos(yaw), np.sin(yaw), 0],
                                   real=True)   # the sim jaw is as slow as the real one now (scene.GRIP_FORCE)
        self.q_prev = self._q()             # previous reading, for the finite-difference joint speed in _obs
        return self._obs(), {}

    def _q(self):
        """Joint angles as a real servo would report them (rad)."""
        # true sim angles rounded to whole encoder steps, like a real servo reading
        return np.round(self.data.qpos[self.qadr] / TICK) * TICK

    def _obs(self):
        """The 30-number observation, built from encoder-rounded angles and the tracked (not true) vial pose."""
        if self.tracker is None:            # inside LiftEnv.reset; replaced before reset returns
            return super()._obs()
        data, joint_angles = self.data, self._q()
        tip, tip_rotation = data.site_xpos[self.tip].copy(), data.site_xmat[self.tip].reshape(3, 3)
        pos, axis = self.tracker.update(joint_angles, self.q_prev, data.ctrl, tip, tip_rotation)
        # speed from the last two readings (the real servos give no usable speed); SUBSTEPS/240 s = one 60 Hz step
        joint_velocities = (joint_angles - self.q_prev) / (SUBSTEPS / 240)
        self.q_prev = joint_angles
        return lift.lift_obs(joint_angles, joint_velocities, tip, pos, axis, self.prev_action)
