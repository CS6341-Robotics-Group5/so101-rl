"""PlaceEnv observed the way the real arm would see it.

PlaceEnv shows the policy the true vial and rack pose every step. On the real arm the vial comes from one camera
detection before the episode, then from a tracker that assumes the vial moves rigidly with the tip once gripped
(lift/tracked.py); the rack from one detection. This measures what that costs the place policy:

    uv run python tracked_place.py                 # policy-slow/ on validation scenes, each error source on its own
    uv run python tracked_place.py --policy policy-slow --steps 840

RobustPlaceEnv (below) adds a randomized arm on top: weaker servos, joint calibration error, a camera offset.

How this fits: the step between "works in sim" and "try the real arm". Pipeline: scene -> PlaceEnv -> scripted demo
-> behaviour cloning (robust_bc.py) -> policy-slow/ -> here (sim, real-arm view) -> real_place.py (real arm, reusing PlaceTracker).
Key ideas for a newcomer:
- Privileged vs. realistic observations: PlaceEnv reads the vial's exact pose from the simulator. A real robot only
  has sensors, so the policy must be scored on the observation it will actually get. The env's dynamics, reward
  and success test stay the true ones; only what the policy sees changes.
- A tracker estimates a hidden state (the vial pose) over time from what is measurable (joint angles -> tip pose).
- Validation seeds (20000+) are for comparing variants like these; test seeds (10000+) give the one reported number.
"""
import argparse
import json
import os
from multiprocessing import Pool

import mujoco
import numpy as np

from so101 import scene
from so101.env import SUBSTEPS
from so101.lift import vial_pose
from so101.place import OBS, RACK_TOP, PlaceEnv, rel_obs, slot_xy

TICK = 2 * np.pi / 4096                # STS3215 encoder step (rad)
DETECT_POS, DETECT_YAW = 0.005, np.radians(3)   # camera error on the lying vial (lift/vision.py: ~4-5 mm, < 3 deg)
RACK_POS = 0.003                       # rack detection error (m), e.g. an ArUco on the rack
# Vial-in-hand test, as lift/tracked.py (sim jaw): told to close, stalled short of closed, tip near the vial.
HOLD_Q, HOLD_STILL = (-0.05, 0.4), 0.01
HOLD_NEAR = 0.06                       # place grips 3.5 cm from the centre (lift: 4 cm from a centre grip)
# Real arm (lift/tracked.py, session 2): the jaw closes at half the sim's speed, so don't wait for a stall: held once
# it closes past 0.25; an empty close reads -0.15..-0.17.
# 2026-11-20 (re-seated jaw, lift/real.py JAW_MIN 0.03): an empty close now stops at ~0.03 and a held vial reads
# 0.23, so the old (-0.13, 0.25) took a miss for a grasp. The tip was 5-6.5 cm from the estimated vial (gripped near
# the cap end, plus the arm's ~3 cm error) and the jaw had stopped on the vial before the close command crossed 0:
# so on the physical arm "near" (within 8 cm) is tested when the hold registers, not latched. (TrackedPlaceEnv's sim
# also uses real=True, with the sim jaw: it keeps REAL_HOLD_Q.)
REAL_HOLD_Q = (-0.13, 0.25)
# 2026-11-22: moving jaw re-seated, touching at -0.15 again (JAW_MIN -0.14): empty closes read -0.14..-0.15, a held
# vial ~0.08 (0.23 above touching, as on 2026-11-20)
ARM_HOLD_Q = (-0.10, 0.25)
REAL_EMPTY = -0.11                     # physical jaw below this while told to close: closed on nothing
ARM_HOLD_NEAR = 0.08
# Where the vial sits in the jaws once settled (sim, 200 episodes of the place policy, vial upright): centre at
# x -6.1 mm (std 3.9) along the approach and z -7.0 mm (std 0.9) sideways in the tip's frame, its axis along the jaws
# (y); along y within ~5 mm of where it was gripped. Re-measured 2026-10-15 for the real rack, the 50 % gripper and the
# 4 mm sideways grip (before: -11.4 / -9.1; lift/tracked.py found -13 / -10 for lift's grasps).
IN_HAND_X, IN_HAND_Z = -0.0061, -0.0070
VAL_SEEDS = 20_000                     # validation scenes (test scenes 10000+ are only for the final number)


class PlaceTracker:
    """The vial pose the policy is given: the detection until the jaws hold the vial, then it rides with the tip,
    centred in the jaws as in settled sim grasps (IN_HAND_*); only the grip point along the vial and the cap
    direction come from the estimate. Freezing the offset seen at the grasp instead was ~12 mm off while carrying:
    the grasp registers before the jaw settles, and the vial then shifts ~1 cm as the jaw squeezes.
    Let go: the estimate stays where it was (in the slot, if it worked)."""

    def __init__(self, pos, axis, real=False, physical=False):
        """pos, axis: the detected vial centre and the unit vector along it toward the cap (world frame).
        real: use the real arm's hold test (REAL_HOLD_Q, no stall needed) instead of the sim one."""
        # self.rel: the vial's (offset, axis) in the tip's frame while held; None while not held
        self.pos, self.axis, self.rel, self.real = np.array(pos, float), np.array(axis, float), None, real
        self.near, self.physical = False, physical     # physical: the real arm itself (ARM_* hold test)

    def update(self, joint_angles, prev_joint_angles, target, tip, tip_rotation):
        """Called every step with joint angles (index 5 = gripper), commanded targets, and the tip pose
        (position tip, rotation matrix tip_rotation) computed from the joint angles. Returns the estimated vial
        (pos, axis)."""
        hold_lo, hold_hi = ARM_HOLD_Q if self.physical else REAL_HOLD_Q if self.real else HOLD_Q   # "stopped on something"
        # "near": the tip was close to the estimated vial when closing began (latched until the gripper opens)
        if self.physical:   # near at the moment of the hold (2026-11-22: latched from a long half-close, the hold
            # registered 16 cm from the vial, and the vial input hung 15 cm below the jaws)
            self.near = np.linalg.norm(self.pos - tip) < ARM_HOLD_NEAR
        else:
            self.near = target[5] < 0 and (self.near or np.linalg.norm(self.pos - tip) < HOLD_NEAR)
        # held: told to close, jaw stopped partly open (something between the jaws), and near the vial
        held = (target[5] < 0 and hold_lo < joint_angles[5] < hold_hi and self.near
                and (self.real or abs(joint_angles[5] - prev_joint_angles[5]) < HOLD_STILL))
        if self.rel is None and held:     # grasp just detected: fix the vial's pose in the tip's frame
            # tip_rotation.T converts world vectors into the tip's frame
            along, cap = tip_rotation.T @ (self.pos - tip), tip_rotation.T @ self.axis
            # keep only the grip point along the jaws (y) from the estimate; x, z are the settled in-hand values,
            # and the axis snaps to +y or -y depending on which way the cap pointed
            self.rel = (np.array([IN_HAND_X, along[1], IN_HAND_Z]), np.array([0.0, 1.0 if cap[1] >= 0 else -1.0, 0.0]))
        elif self.rel is not None and (target[5] > 0.3 or (self.physical and joint_angles[5] < REAL_EMPTY)):
            self.rel = None               # commanded open: released; or (arm) the jaw went on to shut: nothing held
        if self.rel is not None:          # while held, the vial moves rigidly with the tip
            # tip frame -> world: rotate the stored offset by the tip's rotation, then add the tip's position
            self.pos, self.axis = tip + tip_rotation @ self.rel[0], tip_rotation @ self.rel[1]
        return self.pos.copy(), self.axis.copy()


class TrackedPlaceEnv(PlaceEnv):
    """Each error source can be switched off to see what it costs: quant (12-bit joints, speeds from differences),
    detect (camera error on the lying vial), track (vial from the tracker instead of the truth), rack (rack pose
    from one noisy detection, not following the rack if it is pushed). Rewards and success use the true state."""

    def __init__(self, quant=True, detect=True, track=True, rack=True, detect_pos=DETECT_POS, detect_yaw=DETECT_YAW, **kw):
        self.quant, self.detect, self.track, self.rack = quant, detect, track, rack
        self.detect_pos, self.detect_yaw = detect_pos, detect_yaw
        self.tracker = None
        super().__init__(**kw)

    def reset(self, seed=None, options=None):
        """A new scene, then the one-off "detections" the real arm would make before moving: vial and rack."""
        self.tracker = None
        super().reset(seed=seed, options=options)
        rng = self.np_random           # the env's seeded random generator, so the noise repeats with the seed
        pos, axis = vial_pose(self.model, self.data)
        if self.detect:                # simulate one noisy camera detection of the lying vial (position + yaw)
            yaw = np.arctan2(axis[1], axis[0]) + rng.normal(0, self.detect_yaw)
            pos, axis = pos + [*rng.normal(0, self.detect_pos, 2), 0], np.array([np.cos(yaw), np.sin(yaw), 0])
        self.tracker = PlaceTracker(pos, axis, real=True)   # the sim jaw is now as slow as the real one (scene.GRIP_FORCE)
        self.slot_seen = slot_xy(self.data, self.slot) + (rng.normal(0, RACK_POS, 2) if self.rack else 0)
        self.q_prev = self._q()
        self.err = []                  # (tracker - true) position error while held, for the report
        return self._obs(), {}

    def _q(self):
        """The six joint angles as the policy will see them."""
        joint_angles = self.data.qpos[self.qadr]   # qpos: all positions in the sim; qadr picks out the arm's joints
        # quant: round to what the encoder can report
        return np.round(joint_angles / TICK) * TICK if self.quant else joint_angles.copy()

    def _obs(self):
        """The policy's observation built from what the real arm could know, not from the sim's true vial pose."""
        if self.tracker is None:       # inside PlaceEnv.reset; replaced before reset returns
            return super()._obs()
        data, joint_angles = self.data, self._q()
        # site_xpos / site_xmat: a "site" is a marked point on a body; here the gripper tip's position and rotation
        tip, tip_rotation = data.site_xpos[self.tip].copy(), data.site_xmat[self.tip].reshape(3, 3)
        # the tip pose is fine to read from sim: the real arm gets it from forward kinematics of the measured joints
        estimate = self.tracker.update(joint_angles, self.q_prev, data.ctrl, tip, tip_rotation)
        true_pose = vial_pose(self.model, data)
        pos, axis = estimate if self.track else true_pose
        if self.tracker.rel is not None:
            self.err.append(np.linalg.norm(estimate[0] - true_pose[0]))
        # the real servos report no velocity: estimate it from the change in measured angle over one step
        joint_vel = (joint_angles - self.q_prev) / (SUBSTEPS / 240) if self.quant else data.qvel[self.vadr]
        self.q_prev = joint_angles
        slot = self.slot_seen if self.rack else slot_xy(data, self.slot)
        return OBS(joint_angles, joint_vel, tip, pos, axis, self.prev_action, np.array([*slot, RACK_TOP]),
                         self.t / self.episode_steps)


# Randomized arm (domain randomization): each episode is a little wrong in the ways the real arm is. Used to score
# policies (robust_bc.py eval's "randomized" line). Moved here from the archived residual.py (2026-11-15).
# The real servos' lag and sag, fitted to the real step logs by failure_loop/fit_servo.py (2026-11-21: each arm joint
# closes ~14-18 % of the gap to its target per step and settles 0.25-1.5 deg off it; MuJoCo's servos reach the target
# within a step). PlaceSimArm (real_place.py) uses it; see fit_servo.py for the model.
SERVO_FIT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "servo_fit.json")


def load_servo_fit(path=SERVO_FIT):
    """(lag, bias) for the 5 arm joints from servo_fit.json: share of the gap closed per policy step, and where the
    joint settles relative to its target (rad). None if there is no fit yet."""
    if not os.path.exists(path):
        return None
    with open(path) as f:
        joints = json.load(f)["joints"]
    return np.array([j["lag"] for j in joints]), np.radians([j["bias_deg"] for j in joints])


ARM_FORCE, GRIP_FORCE = (1.6, 2.3), (0.9, 1.47)   # N m per episode; the real 12 V arm servos ~2.94, gripper 50 % = 1.47
JOINT_ERR = np.radians(2.0)                        # per-joint calibration error (std)
CAM_BIAS = 0.01                                    # m, one camera offset shared by the vial and the rack (std)
# cam mode (wall camera sees tip, vial, slot): per-point error left after the shared shift, and per-frame jitter (m).
# 5 mm per axis -> ~1.2 cm per gap, what test_rel_obs.py measured with the camera pose off
CAM_POINT, CAM_JITTER = 0.005, 0.002
STRAIN, LAG_FREE = 2.0, 0.1                        # penalty per rad^2 of target lead beyond 0.1 rad


class RobustPlaceEnv(TrackedPlaceEnv):
    """TrackedPlaceEnv (the real-arm view) plus per-episode randomization: weaker servos, joint calibration error,
    a camera offset. info["strain"] says how far the joint targets ran ahead of the joints. dr=False: exactly
    TrackedPlaceEnv (plus the strain number)."""

    def __init__(self, dr=True, cam=0.0, **kw):
        # cam > 0: the wall camera's view instead of the tracker. Every point it sees (vial, slot; with rel_obs also the
        # tip, from the wrist board) moves by one per-episode shift of std `cam` m per axis (its pose error); with
        # place_obs the tip stays the servos' FK, as on the real arm
        self.dr, self.e, self.cam = dr, np.zeros(6), cam          # e: this episode's calibration error per joint (rad)
        self.shift, self.bias = np.zeros(3), np.zeros((3, 3))   # set per episode in reset (cam > 0)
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
        if self.cam:
            self.shift = self.np_random.normal(0, self.cam, 3)
            self.bias = self.np_random.normal(0, CAM_POINT, (3, 3))     # tip, vial, slot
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
        slot_top = np.array([*self.slot_seen, RACK_TOP])
        if self.cam:   # ponytail: camera sees the vial every frame, even in the jaws; real occlusion -> FK + last offset
            seen = lambda i, p: p + self.shift + self.bias[i] + self.np_random.normal(0, CAM_JITTER, 3)
            pos, axis = vial_pose(self.model, data)
            pos, slot_top = seen(1, pos), seen(2, np.array([*slot_xy(data, self.slot), RACK_TOP]))
            if OBS is rel_obs:
                tip = seen(0, data.site_xpos[self.tip])
        else:
            pos, axis = self.tracker.update(joint_angles, self.q_prev, data.ctrl, tip, tip_rotation)
        joint_vel = (joint_angles - self.q_prev) / (SUBSTEPS / 240)   # finite difference over one policy step
        self.q_prev = joint_angles
        return OBS(joint_angles, joint_vel, tip, pos, axis, self.prev_action, slot_top, self.t / self.episode_steps)

    def step(self, action):
        """PlaceEnv's step, minus a strain penalty for targets that run far ahead of the joints."""
        obs, reward, terminated, truncated, info = super().step(action)
        # how far each arm joint's target (ctrl) is from where the joint really is (qpos)
        lag = np.abs(self.data.ctrl[:5] - self.data.qpos[self.qadr][:5])
        strain = float(np.sum(np.maximum(lag - LAG_FREE, 0) ** 2))   # only the part beyond LAG_FREE, squared
        info["strain"] = strain
        return obs, reward - STRAIN * strain, terminated, truncated, info


# A grasp counts only if the jaw *stays* in the holding range. Closing on air, the real jaw (and the sim jaw, now as
# slow as the real one) crosses that range in 7-9 steps on its way to fully closed; every real hold logged
# 2026-11-12..19 stayed there 25-368 steps. Without this wait, label() called all 12 missed grasps of that week
# "dropped" (ledger session 5 noticed the symptom). 15 steps = 0.25 s at 60 Hz.
HOLD_DWELL = 15
LABEL_VERSION = "v2"                   # v1: any visit to the holding range counted as a grasp (before 2026-11-21)


EMPTY_Q = -0.1                         # jaw below this = closed on nothing (as the one-try rule in real_place.py)


def _hold_mask(log):
    """Per step: told to close, and the jaw part-way, above "closed on nothing" (EMPTY_Q). v1 used -0.05 as the
    lower edge, which left a gap: a sim jaw that stalled at -0.094 on the vial's tip for ~100 steps counted as
    neither holding nor empty (20261121 sim run, episode 18)."""
    jaw, jaw_target = log["q"][:, 5], log["target"][:, 5]
    return (jaw_target < 0) & (jaw > EMPTY_Q) & (jaw < 0.25)


def _first_run(mask, length):
    """Index where the first run of at least `length` consecutive True values starts, or None."""
    run = 0
    for i, value in enumerate(mask):
        run = run + 1 if value else 0
        if run == length:
            return i - length + 1
    return None


def grasp_hold_steps(log):
    """Longest run of consecutive steps the jaw spent in the holding range before it first closed on nothing (the
    evidence behind label()). Steps after an empty close don't count: a jaw reopening slowly from fully closed passes
    through the same range (20261118-154701: 25 such steps after a missed grasp)."""
    mask, empty = _hold_mask(log), log["q"][:, 5] < EMPTY_Q
    if empty.any():
        mask = mask[:np.argmax(empty)]
    longest = run = 0
    for value in mask:
        run = run + 1 if value else 0
        longest = max(longest, run)
    return longest


def label(log, placed):
    """What happened, from the jaw readings alone (no force sensing): placed / missed grasp (closed on nothing
    before ever holding) / dropped (held, then closed on nothing) / not in slot (let go, but no standing vial there) /
    never let go. "Held" means at least HOLD_DWELL steps in a row in the holding range (see above)."""
    jaw, jaw_target = log["q"][:, 5], log["target"][:, 5]   # gripper angle and its target, one per step
    if placed:
        return "placed"
    empty = jaw < EMPTY_Q                          # closed on nothing
    first_held = _first_run(_hold_mask(log), HOLD_DWELL)    # start of the first real hold, or None
    if first_held is None or (empty.any() and np.argmax(empty) < first_held):
        return "missed grasp"
    if empty[first_held:].any():
        return "dropped"
    return "not in slot" if (jaw_target[first_held:] > 0.3).any() else "never let go"


def load_policy(folder="policy-slow"):
    """obs -> action function for a saved place policy (model.zip + vecnormalize.pkl in folder)."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    import so101.imitate  # noqa: F401  (NoPrevAction, needed to load the model)
    # the saved input scaling is part of the policy; the dummy env only supplies the observation shape
    vec_normalize = VecNormalize.load(f"{folder}/vecnormalize.pkl", DummyVecEnv([PlaceEnv]))
    vec_normalize.training = False          # freeze the scaling statistics: evaluation must not change them
    model = PPO.load(f"{folder}/model.zip", device="cpu")
    return lambda obs: model.predict(vec_normalize.normalize_obs(obs), deterministic=True)[0]


def episode(args):
    """One episode: (placed, median tracker error while held in mm or nan). args = (flags, seed, folder[, scene]);
    scene replaces parts of the random scene (PlaceEnv.reset)."""
    return run_episode(*args)[:2]


def run_episode(flags, seed, folder, scene=None):
    """episode() plus what fail2sim needs: (placed, tracker error, label, the scene as set up)."""
    policy, env = load_policy(folder), TrackedPlaceEnv(**flags)
    obs, _ = env.reset(seed=seed, options={"scene": scene})
    model, data = env.model, env.data   # MuJoCo's two halves: model = fixed description, data = current state
    pos, axis = vial_pose(model, data)
    rack = data.body("rack")
    seen = {"vial_pos": pos, "vial_yaw": float(np.arctan2(axis[1], axis[0])), "rack_pos": rack.xpos[:2].copy(),
            "rack_yaw": float(np.arctan2(rack.xmat[3], rack.xmat[0])), "slot": env.slot}
    log, done = {"q": [], "target": []}, False
    while not done:
        # terminated: the episode ended on its own (e.g. success); truncated: it ran out of time
        obs, _, terminated, truncated, info = env.step(policy(obs))
        log["q"].append(data.qpos[env.qadr].copy())
        log["target"].append(data.ctrl.copy())
        done = terminated or truncated
    log = {key: np.array(values) for key, values in log.items()}
    placed = bool(info["is_success"])
    return placed, (1000 * np.median(env.err) if env.err else np.nan), label(log, placed), seen


def measure(flags, episodes, folder="policy-slow", workers=8):
    """Placed fraction and median tracker error (mm) over `episodes` validation scenes, run in parallel."""
    with Pool(workers) as pool:        # same validation seeds for every case, so the rows compare like with like
        results = pool.map(episode, [(flags, VAL_SEEDS + i, folder) for i in range(episodes)])
    placed, errors = np.array([result[0] for result in results]), np.array([result[1] for result in results])
    return placed.mean(), np.nanmedian(errors)   # nanmedian: skip episodes that never held the vial


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--policy", default="policy-slow")
    parser.add_argument("--steps", type=int, default=840, help="episode length the policy was trained with "
                        "(its progress input is t / steps): policy-slow 840, policy-wide 600")
    args = parser.parse_args()
    off = dict(quant=False, detect=False, track=False, rack=False, episode_steps=args.steps)
    cases = [("true state (PlaceEnv view)", off),
             ("12-bit joints only", {**off, "quant": True}),
             ("rack detection only", {**off, "rack": True}),
             ("tracker, perfect detection", {**off, "track": True}),
             ("tracker + vial detection", {**off, "track": True, "detect": True}),
             ("everything (real-arm view)", {**off, "quant": True, "detect": True, "track": True, "rack": True})]
    for name, flags in cases:
        rate, err = measure(flags, args.episodes, args.policy)
        print(f"{name:30s} placed {100 * rate:5.1f} %   tracker error while held {err:5.1f} mm", flush=True)
