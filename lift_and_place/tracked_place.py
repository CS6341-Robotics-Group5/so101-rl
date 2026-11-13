"""PlaceEnv observed the way the real arm would see it. Plain module (not written by a notebook).

PlaceEnv shows the policy the true vial and rack pose every step. On the real arm the vial comes from one camera
detection before the episode, then from a tracker that assumes the vial moves rigidly with the tip once gripped
(lift/tracked.py); the rack from one detection. This measures what that costs the place policy:

    uv run python tracked_place.py                 # policy/ on validation scenes, each error source on its own

How this fits: the step between "works in sim" and "try the real arm". Pipeline: scene -> PlaceEnv -> scripted demo
-> behaviour cloning -> policy/ -> here (sim, real-arm view) -> real_place.py (real arm, reusing PlaceTracker).
Key ideas for a newcomer:
- Privileged vs. realistic observations: PlaceEnv reads the vial's exact pose from the simulator. A real robot only
  has sensors, so the policy must be scored on the observation it will actually get. The env's dynamics, reward
  and success test stay the true ones; only what the policy sees changes.
- A tracker estimates a hidden state (the vial pose) over time from what is measurable (joint angles -> tip pose).
- Validation seeds (20000+) are for comparing variants like these; test seeds (10000+) give the one reported number.
"""
import argparse
from multiprocessing import Pool

import numpy as np

from so101 import scene
from so101.env import SUBSTEPS
from so101.lift import vial_pose
from so101.place import RACK_TOP, PlaceEnv, place_obs, slot_xy

TICK = 2 * np.pi / 4096                # STS3215 encoder step (rad)
DETECT_POS, DETECT_YAW = 0.005, np.radians(3)   # camera error on the lying vial (lift/vision.py: ~4-5 mm, < 3 deg)
RACK_POS = 0.003                       # rack detection error (m), e.g. an ArUco on the rack
# Vial-in-hand test, as lift/tracked.py (sim jaw): told to close, stalled short of closed, tip near the vial.
HOLD_Q, HOLD_STILL = (-0.05, 0.4), 0.01
HOLD_NEAR = 0.06                       # place grips 3.5 cm from the centre (lift: 4 cm from a centre grip)
# Real arm (lift/tracked.py, session 2): the jaw closes at half the sim's speed, so don't wait for a stall: held once
# it closes past 0.25; an empty close reads -0.15..-0.17.
REAL_HOLD_Q = (-0.13, 0.25)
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

    def __init__(self, pos, axis, real=False):
        """pos, axis: the detected vial centre and the unit vector along it toward the cap (world frame).
        real: use the real arm's hold test (REAL_HOLD_Q, no stall needed) instead of the sim one."""
        # self.rel: the vial's (offset, axis) in the tip's frame while held; None while not held
        self.pos, self.axis, self.rel, self.real = np.array(pos, float), np.array(axis, float), None, real
        self.near = False

    def update(self, joint_angles, prev_joint_angles, target, tip, tip_rotation):
        """Called every step with joint angles (index 5 = gripper), commanded targets, and the tip pose
        (position tip, rotation matrix tip_rotation) computed from the joint angles. Returns the estimated vial
        (pos, axis)."""
        hold_lo, hold_hi = REAL_HOLD_Q if self.real else HOLD_Q   # gripper angles that mean "stopped on something"
        # "near": the tip was close to the estimated vial when closing began (latched until the gripper opens)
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
        elif self.rel is not None and target[5] > 0.3:   # gripper commanded open: released
            self.rel = None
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
        return place_obs(joint_angles, joint_vel, tip, pos, axis, self.prev_action, np.array([*slot, RACK_TOP]),
                         self.t / self.episode_steps)


def label(log, placed):
    """What happened, from the jaw readings alone (no force sensing): placed / missed grasp (closed on nothing
    before ever holding) / dropped (held, then closed on nothing) / not in slot (let go, but no standing vial there) /
    never let go."""
    jaw, jaw_target = log["q"][:, 5], log["target"][:, 5]   # gripper angle and its target, one per step
    if placed:
        return "placed"
    held = (jaw_target < 0) & (jaw > -0.05) & (jaw < 0.25)   # told to close, stalled on something
    empty = jaw < -0.1                             # closed on nothing
    first_held = np.argmax(held) if held.any() else None    # argmax of a boolean array: index of the first True
    if first_held is None or (empty.any() and np.argmax(empty) < first_held):
        return "missed grasp"
    if empty[first_held:].any():
        return "dropped"
    return "not in slot" if (jaw_target[first_held:] > 0.3).any() else "never let go"


def load_policy(folder="policy"):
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


def measure(flags, episodes, folder="policy", workers=8):
    """Placed fraction and median tracker error (mm) over `episodes` validation scenes, run in parallel."""
    with Pool(workers) as pool:        # same validation seeds for every case, so the rows compare like with like
        results = pool.map(episode, [(flags, VAL_SEEDS + i, folder) for i in range(episodes)])
    placed, errors = np.array([result[0] for result in results]), np.array([result[1] for result in results])
    return placed.mean(), np.nanmedian(errors)   # nanmedian: skip episodes that never held the vial


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--policy", default="policy")
    args = parser.parse_args()
    off = dict(quant=False, detect=False, track=False, rack=False)
    cases = [("true state (PlaceEnv view)", off),
             ("12-bit joints only", {**off, "quant": True}),
             ("rack detection only", {**off, "rack": True}),
             ("tracker, perfect detection", {**off, "track": True}),
             ("tracker + vial detection", {**off, "track": True, "detect": True}),
             ("everything (real-arm view)", dict(quant=True, detect=True, track=True, rack=True))]
    for name, flags in cases:
        rate, err = measure(flags, args.episodes, args.policy)
        print(f"{name:30s} placed {100 * rate:5.1f} %   tracker error while held {err:5.1f} mm", flush=True)
