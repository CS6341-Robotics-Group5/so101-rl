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
        self.pos, self.axis, self.rel, self.real = np.array(pos, float), np.array(axis, float), None, real
        self.near = False

    def update(self, q, q_prev, target, tip, R):
        """Called every step with joint angles q (index 5 = gripper), commanded targets, and the tip pose
        (position tip, rotation matrix R) computed from q. Returns the estimated vial (pos, axis)."""
        lo, hi = REAL_HOLD_Q if self.real else HOLD_Q
        # "near": the tip was close to the estimated vial when closing began (latched until the gripper opens)
        self.near = target[5] < 0 and (self.near or np.linalg.norm(self.pos - tip) < HOLD_NEAR)
        # held: told to close, jaw stopped partly open (something between the jaws), and near the vial
        held = (target[5] < 0 and lo < q[5] < hi and self.near
                and (self.real or abs(q[5] - q_prev[5]) < HOLD_STILL))
        if self.rel is None and held:     # grasp just detected: fix the vial's pose in the tip's frame
            along, cap = R.T @ (self.pos - tip), R.T @ self.axis   # R.T converts world vectors into the tip's frame
            self.rel = (np.array([IN_HAND_X, along[1], IN_HAND_Z]), np.array([0.0, 1.0 if cap[1] >= 0 else -1.0, 0.0]))
        elif self.rel is not None and target[5] > 0.3:   # gripper commanded open: released
            self.rel = None
        if self.rel is not None:          # while held, the vial moves rigidly with the tip
            self.pos, self.axis = tip + R @ self.rel[0], R @ self.rel[1]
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
        self.tracker = None
        super().reset(seed=seed, options=options)
        rng = self.np_random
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
        q = self.data.qpos[self.qadr]
        return np.round(q / TICK) * TICK if self.quant else q.copy()   # quant: round to what the encoder can report

    def _obs(self):
        if self.tracker is None:       # inside PlaceEnv.reset; replaced before reset returns
            return super()._obs()
        d, q = self.data, self._q()
        tip, R = d.site_xpos[self.tip].copy(), d.site_xmat[self.tip].reshape(3, 3)
        # the tip pose is fine to read from sim: the real arm gets it from forward kinematics of the measured joints
        est = self.tracker.update(q, self.q_prev, d.ctrl, tip, R)
        true = vial_pose(self.model, d)
        pos, axis = est if self.track else true
        if self.tracker.rel is not None:
            self.err.append(np.linalg.norm(est[0] - true[0]))
        # the real servos report no velocity: estimate it from the change in measured angle over one step
        qvel = (q - self.q_prev) / (SUBSTEPS / 240) if self.quant else d.qvel[self.vadr]
        self.q_prev = q
        slot = self.slot_seen if self.rack else slot_xy(d, self.slot)
        return place_obs(q, qvel, tip, pos, axis, self.prev_action, np.array([*slot, RACK_TOP]),
                         self.t / self.episode_steps)


def label(log, placed):
    """What happened, from the jaw readings alone (no force sensing): placed / missed grasp (closed on nothing
    before ever holding) / dropped (held, then closed on nothing) / not in slot (let go, but no standing vial there) /
    never let go."""
    q, target = log["q"][:, 5], log["target"][:, 5]
    if placed:
        return "placed"
    held = (target < 0) & (q > -0.05) & (q < 0.25)          # told to close, stalled on something
    empty = q < -0.1                                         # closed on nothing
    first_held = np.argmax(held) if held.any() else None
    if first_held is None or (empty.any() and np.argmax(empty) < first_held):
        return "missed grasp"
    if empty[first_held:].any():
        return "dropped"
    return "not in slot" if (target[first_held:] > 0.3).any() else "never let go"


def load_policy(folder="policy"):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    import so101.imitate  # noqa: F401  (NoPrevAction, needed to load the model)
    # the saved input scaling is part of the policy; the dummy env only supplies the observation shape
    norm = VecNormalize.load(f"{folder}/vecnormalize.pkl", DummyVecEnv([PlaceEnv]))
    norm.training = False          # freeze the scaling statistics: evaluation must not change them
    model = PPO.load(f"{folder}/model.zip", device="cpu")
    return lambda obs: model.predict(norm.normalize_obs(obs), deterministic=True)[0]


def episode(args):
    """One episode: (placed, median tracker error while held in mm or nan). args = (flags, seed, folder[, scene]);
    scene replaces parts of the random scene (PlaceEnv.reset)."""
    return run_episode(*args)[:2]


def run_episode(flags, seed, folder, scene=None):
    """episode() plus what fail2sim needs: (placed, tracker error, label, the scene as set up)."""
    policy, env = load_policy(folder), TrackedPlaceEnv(**flags)
    obs, _ = env.reset(seed=seed, options={"scene": scene})
    m, d = env.model, env.data
    pos, axis = vial_pose(m, d)
    rack = d.body("rack")
    seen = {"vial_pos": pos, "vial_yaw": float(np.arctan2(axis[1], axis[0])), "rack_pos": rack.xpos[:2].copy(),
            "rack_yaw": float(np.arctan2(rack.xmat[3], rack.xmat[0])), "slot": env.slot}
    log, done = {"q": [], "target": []}, False
    while not done:
        obs, _, term, trunc, info = env.step(policy(obs))
        log["q"].append(d.qpos[env.qadr].copy())
        log["target"].append(d.ctrl.copy())
        done = term or trunc
    log = {k: np.array(v) for k, v in log.items()}
    ok = bool(info["is_success"])
    return ok, (1000 * np.median(env.err) if env.err else np.nan), label(log, ok), seen


def measure(flags, n, folder="policy", workers=8):
    with Pool(workers) as p:           # same validation seeds for every case, so the rows compare like with like
        r = p.map(episode, [(flags, VAL_SEEDS + i, folder) for i in range(n)])
    ok, err = np.array([x[0] for x in r]), np.array([x[1] for x in r])
    return ok.mean(), np.nanmedian(err)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--policy", default="policy")
    a = p.parse_args()
    off = dict(quant=False, detect=False, track=False, rack=False)
    cases = [("true state (PlaceEnv view)", off),
             ("12-bit joints only", {**off, "quant": True}),
             ("rack detection only", {**off, "rack": True}),
             ("tracker, perfect detection", {**off, "track": True}),
             ("tracker + vial detection", {**off, "track": True, "detect": True}),
             ("everything (real-arm view)", dict(quant=True, detect=True, track=True, rack=True))]
    for name, flags in cases:
        rate, err = measure(flags, a.episodes, a.policy)
        print(f"{name:30s} placed {100 * rate:5.1f} %   tracker error while held {err:5.1f} mm", flush=True)
