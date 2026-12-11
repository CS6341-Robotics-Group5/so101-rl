"""Try the place policy on the real arm. Plain script; reuses lift/'s real-arm code (calibration, safe moves, camera).

    cd lift_and_place
    uv run python real_place.py --sim --episodes 20                      # whole loop on the sim arm first
    uv run python real_place.py --port PORT --camera 0 --slot 0           # real arm, vial from the camera
    uv run python real_place.py --port PORT --camera 0 --slot 0 --dry-run # same inputs, but a sim arm moves: audit only
    uv run python real_place.py --port PORT --teach                       # hand-guide the arm to slot 0 once, record it
    uv run python real_place.py --port PORT --camera 0 --taught           # slot from the taught pose, not the camera
    uv run python real_place.py --port PORT --camera 0 --gripper-check    # wall camera measures tip vs vial / slot first
    uv run python real_place.py --port PORT --camera 0 --gripper-check --camera-from-arm   # + no corner-drag needed

Taught slot (2026-11-18): with the rack fixed to the arm's base, the slot is a pose, not a camera reading. The policy
is told the slot is where the arm *believes* its jaws were when they held a vial standing in it, so a constant
calibration error cancels (the arm goes back to the same readings) instead of putting the release cm off.

Rack: anywhere on the mat, turned up to 5 deg, with the target slot 22-31 cm from the pan axis (so101/place.py
sample_place, what policy-slow trained on). The old fixed spot (near edge 11.2 cm in front of the mat's near edge,
right side 8 cm left of the centre line) is still a good default. Slots: 0 near-right, 1 far-right,
2 near-left, 3 far-left. The vial on the right half of the mat, at least 1 cm from the rack.
Sim (this script's --sim, 200 validation scenes): policy-slow places 75-76 %, place-wide 63.5 %.

How this fits: the last step of the pipeline (scene -> PlaceEnv -> scripted demo -> behaviour cloning -> policy-slow/ ->
tracked_place.py -> here). The same control loop drives either the real arm (real.RealArm) or a sim stand-in
(PlaceSimArm, --sim) behind one read()/write() interface, so the loop can be tested in sim before touching hardware.
Key ideas for a newcomer:
- The policy only ever sees place_obs(...): here it is rebuilt from encoder readings, forward kinematics (joint
  angles -> tip pose, real.Kin), one camera detection of the vial, and PlaceTracker (vial pose while held).
- Real-time control loop: 60 steps per second, each step read joints -> build observation -> policy -> new targets.
- Safety layers wrap the policy's output: joint limits, targets kept close to the measured angles (LEAD), a
  self-collision guard, a stop if the grasp misses (one try), and the servo temperature / current guard
  (real.HealthWatch). The servos also cap their own torque and acceleration (real.RealArm). Each layer can only hold
  or shorten a move. Ctrl+C holds the arm where it is.
- policy-slow (the default) was trained with 840-step episodes at speed 1.0; its last input is progress t / STEPS,
  so an older policy needs --steps 600 (and --speed 0.8 to slow it on the arm).
"""
import argparse
import csv
import itertools
import json
import threading
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "..", "lift"))     # real.py, vision.py (the sim, so101/, is installed by uv sync)
import fidex_so101 as fidex   # noqa: E402
import mujoco  # noqa: E402
import real    # noqa: E402
import vision  # noqa: E402

from so101 import scene                                           # noqa: E402
from so101.env import SUBSTEPS                                    # noqa: E402
from so101.lift import lying_quat                                 # noqa: E402
from so101.place import GRIP_ALONG, GRIP_LOW, RACK_TOP, SLOT_FLOOR, OBS, PlaceEnv, is_placed, slot_xy   # noqa: E402
from tracked_place import (HOLD_DWELL, LABEL_VERSION, REAL_EMPTY, TICK, PlaceTracker, grasp_hold_steps,   # noqa: E402
                           label, load_policy, load_servo_fit)

TAUGHT_JSON = os.path.join(HERE, "taught_slot.json")
MARKER_FIX_JSON = os.path.join(HERE, "marker_fix.json")   # --save-fix: marker-vs-taught offset, in the look pan's frame
LIVE_LOG = {}                          # the running episode's log lists (run_place), saved by main() on a crash
STOP = {"reason": ""}                  # why run_place's last episode stopped early ("" = ran to the end), for the log
LIVE_DIR = None                       # --live DIR (wizard.py): state.json, wall.jpg, wrist.jpg, phase.txt land here
_WALL = {}                             # --live: what to draw on wall frames (camera model, vial, slot tops)
_PREVIEW = {}                          # --live: the sim preview's arm ("sim") and renderer, while the preview runs


def live(name, data):
    """--live: write DIR/name for the wizard (dict -> json, str -> text, image -> jpg <= 640 wide), atomically
    (tmp + rename, so the wizard never reads half a file). No-op without --live."""
    if LIVE_DIR is None:
        return
    path, tmp = os.path.join(LIVE_DIR, name), os.path.join(LIVE_DIR, "tmp_" + name)
    if isinstance(data, dict):
        with open(tmp, "w") as f:
            json.dump(data, f)
    elif isinstance(data, str):
        with open(tmp, "w") as f:
            f.write(data)
    else:
        if data.shape[1] > 640:
            data = vision.cv2.resize(data, (640, round(data.shape[0] * 640 / data.shape[1])))
        vision.cv2.imwrite(tmp, data)
    os.replace(tmp, path)


def live_wrist(img):
    """--live: a wrist frame with the ArUco markers it shows outlined."""
    if LIVE_DIR is None:
        return
    live("wrist.jpg", outline_markers(img.copy()))


def outline_markers(img):
    """Draw the cap markers (vision's detector) and the rack marker (RACK_DETECTOR, thick, labelled) on img."""
    cv2 = vision.cv2
    corners, ids, _ = vision.DETECTOR.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    if ids is not None:
        cv2.aruco.drawDetectedMarkers(img, corners, ids)
    rack = find_rack_marker(img)
    if rack is not None:
        cv2.polylines(img, [rack.astype(np.int32)], True, (0, 255, 0), 4)
        cv2.putText(img, "rack marker", tuple(int(v) for v in rack.min(axis=0) - [0, 12]), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, (0, 255, 0), 2)
    return img


_LOOKS = {}                            # --live: this episode's look frames (outlined), shown together before the run


def live_looks():
    """--live: the rack look and the vial look side by side, labelled, as the wrist picture."""
    cv2 = vision.cv2
    tiles = []
    for name, img in _LOOKS.items():
        img = cv2.resize(img, (640, 360))
        cv2.putText(img, f"{name} look", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
        tiles.append(img)
    if tiles:
        live("wrist.jpg", np.hstack(tiles))


def live_wall(img):
    """--live: a wall frame with the mat outline, the vial (dot + arrow to the cap) and the 4 slot tops (0-3) drawn."""
    if LIVE_DIR is None or "cam" not in _WALL:
        return
    cv2, cam = vision.cv2, _WALL["cam"]
    img = vision.draw_mat(img.copy(), cam)
    pos, axis = _WALL["vial"]
    ends = vision.project(cam, [pos, pos + 0.04 * axis]).astype(int)
    cv2.circle(img, tuple(ends[0]), 6, (255, 0, 255), 2)
    cv2.arrowedLine(img, tuple(ends[0]), tuple(ends[1]), (255, 0, 255), 2)
    for k, xy in enumerate(_WALL["slots"]):
        u, v = vision.project(cam, [[*xy, RACK_TOP]])[0].astype(int)
        cv2.circle(img, (u, v), 5, (0, 255, 0) if k == _WALL["slot"] else (0, 160, 255), 2)
        cv2.putText(img, str(k), (u + 6, v - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    live("wall.jpg", img)


def live_preview(text, colour=(255, 255, 255)):
    """--live: the sim preview as the wall camera (C920) would see it -> preview.jpg, with a caption."""
    if LIVE_DIR is None or "sim" not in _PREVIEW:
        return
    import mujoco
    cv2, sim = vision.cv2, _PREVIEW["sim"]
    if "renderer" not in _PREVIEW:
        _PREVIEW["renderer"] = mujoco.Renderer(sim.m, 480, 640)
    _PREVIEW["renderer"].update_scene(sim.d, camera="c920")
    img = cv2.cvtColor(_PREVIEW["renderer"].render(), cv2.COLOR_RGB2BGR)
    for k, line in enumerate(text.split(": ", 1) if len(text) > 40 else [text]):   # long: the reason on line 2
        for c, thick in (((0, 0, 0), 5), (colour, 2)):
            cv2.putText(img, line, (14, 36 + 34 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.8, c, thick)
    live("preview.jpg", img)


def live_frames(rec):
    """--live: the wall recorder's latest frame (annotated) twice a second while it records."""
    while not rec.stop.is_set():
        if rec.frames:
            live_wall(rec.frames[-1])
        time.sleep(0.5)


# where the grip point sits above the rack's top when a vial stands on the slot floor, gripped as the policy grips it
# (GRIP_ALONG from its centre toward the cap): 1.0 cm
TAUGHT_ABOVE = SLOT_FLOOR + scene.VIAL_L / 2 + GRIP_ALONG - RACK_TOP
STEPS = 840                            # 14 s, as policy-slow was trained (policy-wide / policy: --steps 600)
# holding the vial the real jaw reads ~0.02 rad, sim's 0.10-0.17: shown 0.02, the policy nudged the jaw open through
# the carry (+0.013 per step, to +0.17 by the release) and the grip loosened (2026-11-22: 2 drops). Replayed through the
# policy with +0.11 its jaw action averages ~0 (jawcf replay of 3 runs)
HELD_JAW_SHIFT = 0.11
AFTER_RELEASE = 60                     # steps run after letting go (the arm lifts clear by ~+60; at ~+80 it re-closes)


COOL_TEMP = 45     # deg C: a --retry waits until every servo is at most this (real.TEMP_MAX, 60, stops a run)


def cool_down(arm, limit=COOL_TEMP, wait=10, longest=180):
    """Before a retry (--retry): wait until the servos are cool, reading their own sensors every `wait` s; after
    `longest` s a person decides. Real arm only (sim arms have no sensors)."""
    if not getattr(arm, "realtime", False):
        return
    start = time.time()
    while True:
        temps, _ = arm.health()
        if temps.max() <= limit:
            print(f"  servos at most {temps.max():.0f} deg C: ok to retry")
            return
        if time.time() - start > longest:
            input(f"  servos still warm ({real.ARM[temps.argmax()]} {temps.max():.0f} deg C): let them rest; press "
                  "Enter when you want to go on ")
            return
        print(f"  cooling down: {real.ARM[temps.argmax()]} at {temps.max():.0f} deg C (the retry waits for <= {limit})")
        time.sleep(wait)


def load_tip_error(path=os.path.join(HERE, "tip_error.json")):
    """(a, b, z_range) from failure_loop/fit_tip_error.py for PlaceSimArm(tip_error=...), or None if not fitted."""
    if not os.path.exists(path):
        return None
    with open(path) as f:
        model = json.load(f)
    return np.array(model["a"]), np.array(model["b"]), tuple(model["z_range"])


class PlaceSimArm:
    """PlaceEnv's scene (vial + rack) behind real.py's arm interface."""
    realtime = False                   # run as fast as possible: no need to wait 1/60 s per step in sim

    def __init__(self, seed, scene_config=None, servo=None, tip_error=None):
        """A fresh PlaceEnv scene for `seed` (vial, rack, target slot); the arm starts near HOME. scene_config:
        replaces parts of it (PlaceEnv.reset), e.g. the vial and rack the camera found (--dry-run). servo: (lag,
        bias) or (lag, bias, dead steps) for the 5 arm joints (tracked_place.load_servo_fit()) to make the sim servos as slow as the real
        ones; None = MuJoCo's servos, which reach each target within a step. tip_error: load_tip_error()'s (a, b,
        z_range): the arm reports angles whose tip is a + b * height away from its true tip, as the real servos do
        (2026-11-25: 2-4 cm near the mat, ~1 cm at 9 cm); None = exact."""
        self.env = PlaceEnv()
        self.env.reset(seed=seed, options={"scene": scene_config})
        self.m, self.d = self.env.model, self.env.data   # MuJoCo model (fixed description) and data (current state)
        self.servo, self.reached = servo, None           # reached: where the real servos would be heading (servo model)
        self.tip_error, self.kin, self.dq = tip_error, (real.Kin() if tip_error is not None else None), np.zeros(6)

    def _belief_offset(self):
        """Joint offset dq (pan, lift, elbow) such that the tip of (true angles + dq) sits where the tip error says the
        servos believe it is: true tip + a + b * true height. A few Gauss-Newton steps from the last step's dq."""
        q = self.d.qpos[self.env.qadr].copy()
        tip = self.kin(q)[0]
        a, b, z_range = self.tip_error
        goal = tip + a + b * np.clip(tip[2], *z_range)   # constant outside the measured heights
        jac = lambda dq, here: np.column_stack([(self.kin(q + dq + 1e-4 * np.eye(6)[j])[0] - here) / 1e-4
                                                for j in range(3)])
        dq = self.dq.copy()
        for _ in range(3):
            here = self.kin(q + dq)[0]
            dq[:3] += np.linalg.lstsq(jac(dq, here), goal - here, rcond=None)[0]
        miss = np.linalg.norm(goal - self.kin(q + dq)[0])
        if miss > 0.002:
            # 2026-12-02: with a larger sideways error (the 12-02 check reading) these plain steps diverged near
            # nearly singular poses (dq ran off by radians, a 53 cm miss): damped, capped steps from the last dq and
            # from zero instead, keeping the closest. Where the plain steps converge nothing changes.
            for start in (self.dq, np.zeros(6)):
                trial = start.copy()
                for _ in range(40):
                    here = self.kin(q + trial)[0]
                    if np.linalg.norm(goal - here) < 2e-4:
                        break
                    J = jac(trial, here)
                    trial[:3] += np.clip(J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(3), goal - here), -0.1, 0.1)
                trial_miss = np.linalg.norm(goal - self.kin(q + trial)[0])
                if trial_miss < miss:
                    dq, miss = trial, trial_miss
        self.dq = dq
        return dq

    def read(self):
        """The 6 joint angles (rad), rounded to encoder ticks like the real servos' 12-bit readings (with a tip error:
        the angles the servos would report, not the true ones)."""
        q = self.d.qpos[self.env.qadr] + (self._belief_offset() if self.tip_error is not None else 0)
        return np.round(q / TICK) * TICK

    def write(self, target):
        """Set the 6 joint targets and advance the physics by one policy step (1/60 s, longer if real.SPEED < 1).
        With a servo model, each arm joint is steered only part of the way (lag) toward its target, offset by the
        real joint's sag (bias), as failure_loop/fit_servo.py measured on the real arm; the jaw is unchanged.
        With a tip error, targets are in the servos' believed angles: the true joints go to target - dq."""
        ctrl = np.array(target, float) - self.dq
        if self.servo is not None:
            lag, bias = self.servo[:2]
            if self.reached is None:                     # first write: start from where the arm is
                self.reached = self.d.qpos[self.env.qadr][:5].copy()
                self.sent = []
            heading = ctrl[:5]
            if len(self.servo) > 2:                      # dead time: joint j answers the target sent dead_j steps ago
                dead = np.asarray(self.servo[2], int)    # (failure_loop/timing.py: 1-3 steps on the real arm)
                self.sent = (self.sent + [ctrl[:5].copy()])[-(int(dead.max()) + 1):]
                heading = np.array([self.sent[max(0, len(self.sent) - 1 - d)][j] for j, d in enumerate(dead)])
            self.reached = self.reached + lag * (heading + bias - self.reached)
            ctrl[:5] = self.reached
        self.d.ctrl[:] = ctrl
        mujoco.mj_step(self.m, self.d, nstep=round(SUBSTEPS / real.SPEED))   # real.SPEED: a slower loop

    def close(self):
        """Nothing to switch off in sim (RealArm.close asks you to hold the arm, then powers the motors down)."""


class Guard(real.SelfGuard):
    """lift's self-collision guard minus the moving jaw near the wrist: harmless (never closer than 13.5 mm) but
    inside the 2 cm margin for half of every place episode, which held the arm and cut sim success 67 -> 30 %."""

    def __init__(self):
        """SelfGuard's private scene and 2 cm margin, plus the one body pair to ignore."""
        super().__init__()
        self.skip = {self.m.body("moving_jaw_so101_v1").id, self.m.body("wrist").id}

    def __call__(self, joint_angles):
        """True if pose joint_angles would bring two robot links within the margin, skipping the jaw-wrist pair.
        Checked in a private copy of the scene (geom margin 2 cm, so near misses count as contacts) before
        commanding it."""
        self.d.qpos[:6] = joint_angles
        mujoco.mj_fwdPosition(self.m, self.d)          # pose the model at q and run collision detection, no time step
        body_pairs = self.m.geom_bodyid[self.d.contact.geom[:self.d.ncon]]   # each contact's geom pair -> body pair
        return any(body_a in real.ROBOT and body_b in real.ROBOT and {body_a, body_b} != self.skip
                   for body_a, body_b in body_pairs)


TIP_DZ_HEIGHTS = (0.04, 0.14)   # --tip-dz MAT RACK: tip heights (m, believed) where each applies: grasp ~4, carry ~14+


# 2026-12-07: the expert held the vial against the rack and pushed (two joints at LEAD) until the power was cut. The
# real elbow stops at ~81.7 deg (every real log, policies too; the model and the calibration allow 96.8): a plan past
# it can't be followed, so the preview flags it. And on the real arm, a joint stuck PUSH_LAG behind its target
# (moving < PUSH_STILL in 10 steps) for PUSH_STEPS steps in a row stops the run, holding where it is: in 127 real runs
# no placed one did that for more than 50 steps (mostly the elbow at its stop)
REAL_ELBOW_STOP = np.radians(81.7)
VIAL_FWD_MAX = 24.0    # cm from the base axis: the preview flags a vial farther out (2026-12-07, see the preview)
PUSH_LAG, PUSH_STILL, PUSH_STEPS = np.radians(6.0), np.radians(0.5), 60

LATE_JAW = 0.1         # --late-open: the jaw target until the tip is near the vial (rad; real: -0.16 shut, 1.71 open)
LATE_NEAR = 0.04       # ... near = within this of the vial sideways (m) ...


class TargetTap:
    """An arm that remembers the last joint targets written to it (the control loop's own targets, for the expert)."""

    def __init__(self, arm):
        self.arm, self.last = arm, arm.read().copy()      # run_place starts from target = the reading

    def write(self, target):
        self.last = np.array(target, dtype=float)
        self.arm.write(target)

    def __getattr__(self, name):
        return getattr(self.arm, name)


def policy_for_run(policy, arm, env, retry=False):
    """(arm, policy, expert or None) for one run_place call. A loaded policy runs as it is. policy None
    (--policy expert, 2026-12-07): a fresh deploy-mode PlaceExpert (so101/expert.py) on env's scene (its model, and
    the rack's pose for clearance; it never touches env's state), fed the targets this run writes to arm. It reads
    only what the loop gives a policy (lift_and_place/expert_loop_eval.py scores it this way). retry False: its
    feel-for-the-vial retry is log-only: expert.trace / expert.stalls record the stall signal, the jaws close anyway
    (the sim threshold, 16 mm, is unproven on the real arm: real-ledger 2026-12-07)."""
    if policy is not None:
        return arm, policy, None
    from so101.expert import PlaceExpert
    tapped = TargetTap(arm)
    expert = PlaceExpert(env, deploy=True, guard=Guard())
    if not retry:
        expert.max_unsticks = 0
    return tapped, lambda obs: expert.act(obs, tapped.last), expert


def expert_summary(expert):
    """What an expert run did, for trials.csv and epNNN_expert.json (None for a policy)."""
    if expert is None:
        return None
    return {"stalls_mm": [None if s is None else round(1000 * s, 1) for s in expert.stalls],
            "retries": expert.unsticks, "max_retries": expert.max_unsticks, "phases": expert.log,
            "ik_jumps_refused": expert.jumps,
            "trace": [(n, phase, round(1000 * s, 1), round(1000 * z, 1)) for n, phase, s, z in expert.trace]}


def run_place(arm, policy, vial, slot_top, max_delta, real_arm, tip_dz=0.0, pause_release=False, on_pause=None,
              stop_after=None, wrist=None, wall_tip=None, late_open=None):
    """One episode from HOME: real.run_policy with place's 37 inputs, its tracker, STEPS steps, and one grasp try.
    tip_dz (m) is added to the tip height from forward kinematics: the calibration fits forward/left well but
    not height (2026-10-22: the tip read 1.4 cm below the mat while touching it, so grasps closed above the vial).
    stop_after: run only the first stop_after policy steps, then hold (a short, watched test on the real arm).
    wrist: a WristRecorder: until the grasp, every new wrist frame that shows the whole cap sets the vial input
    (wrist_vial: jaw-relative, so joint error cancels).
    late_open (m) or None: keep the jaws nearly shut (LATE_JAW) until the tip is within LATE_NEAR of the vial sideways
    and late_open above it; then the policy's jaw is free for the rest of the episode. policy-slow opens its jaws at
    step 5, 12 cm up, and the open moving jaw caught the rack on a vial close to it (2026-12-02, episode 4).
    wall_tip: a WallTip (--continuous): the tip input is the servos' plus the wall camera's latest offset.
    Returns the per-step log (joint angles, targets, actions, vial estimate, loop time) as arrays."""
    kin, guard, tracker, watch = real.Kin(), Guard(), PlaceTracker(*vial, real=real_arm, physical=real_arm), real.HealthWatch()
    target = arm.read().copy()
    prev_joint_angles, prev_time, prev_action, closed = target.copy(), time.perf_counter(), np.zeros(6), False
    recent, last_frame, wrist_frames, start_vial = [], None, 0, np.array(vial[0], float)
    held, released_at, pushing = False, None, 0
    jaw_free = late_open is None                # --late-open: the jaw is held nearly shut until over the vial
    log = {k: [] for k in ("q", "target", "action", "vial", "dt", "t", "tip_fix")}
    LIVE_LOG.clear()
    LIVE_LOG.update(log)                     # same lists: main() saves them if this episode dies (e.g. unplugged)
    STOP["reason"] = f"stop-after {stop_after}" if stop_after is not None and stop_after < STEPS else ""
    try:
        for step in range(STEPS if stop_after is None else min(STEPS, stop_after)):
            step_start = time.perf_counter()
            joint_angles = arm.read()
            recent = recent[-10:] + [(step_start, joint_angles)]
            if wrist is not None and tracker.rel is None and wrist.latest is not None and wrist.latest[0] != last_frame:
                last_frame, img = wrist.latest
                frame_q = min(recent, key=lambda r: abs(r[0] - last_frame))[1]   # joints when the frame was taken
                seen = wrist_vial(img, frame_q, tracker.axis)
                if (seen is not None and np.linalg.norm((seen - start_vial)[:2]) < WRIST_MAX
                        and abs(seen[2] - vision.LYING_Z) < WRIST_DZ):
                    # x, y from the camera; height: a lying vial is at LYING_Z (training never saw another), and the
                    # camera's height inherits the arm's height error (2026-11-22: 4.4 cm read, 2.7 true)
                    tracker.pos[:] = [seen[0], seen[1], vision.LYING_Z]
                    wrist_frames += 1
            problem = watch(arm, step)              # servo temperature / current (real arm only; see real.HealthWatch)
            if real_arm and len(recent) > 10:      # a joint stuck behind its target: pushing on something
                lag = np.abs(target[:5] - joint_angles[:5])
                stuck = (lag > PUSH_LAG) & (np.abs(joint_angles[:5] - recent[0][1][:5]) < PUSH_STILL)
                pushing = pushing + 1 if stuck.any() else 0
                if pushing >= PUSH_STEPS and not problem:
                    joint = int(np.argmax(np.where(stuck, lag, 0)))
                    problem = (f"pushing: {real.ARM[joint]} stuck {np.degrees(lag[joint]):.0f} deg behind its target "
                               f"for {PUSH_STEPS / 60:.0f} s")
            if problem:
                arm.write(np.r_[joint_angles[:5], target[5]])   # hold where it is: the servos stop pushing
                STOP["reason"] = f"servo guard: {problem}"
                raise real.ServoStop(f"  servo guard: {problem}. Stopped; let the motors cool before the next run.")
            # seconds since the last reading, in training's time (see real.SPEED)
            dt = (step_start - prev_time) * real.SPEED if arm.realtime else real.DT
            # velocity from successive readings (servos give none)
            joint_vel, prev_time = (joint_angles - prev_joint_angles) / max(dt, 1e-3), step_start
            tip, tip_rotation = kin(joint_angles)              # forward kinematics: where the tip is, from q
            # one value, or (at the mat, at the rack): the height error depends on the pose (2026-11-22: +1 cm was
            # too little at the vial and too much at the rack), blended by the tip's height between the two
            dz = tip_dz if np.isscalar(tip_dz) else np.interp(tip[2], TIP_DZ_HEIGHTS, tip_dz)
            tip = tip + [0, 0, dz]
            if wall_tip is not None:
                wall_tip.readings = wall_tip.readings[-10:] + [(step_start, joint_angles)]
                tip = wall_tip.fix(tip)
            pos, axis = tracker.update(joint_angles, prev_joint_angles, target, tip, tip_rotation)
            prev_joint_angles = joint_angles
            # same 37 inputs as in training; t / STEPS is the clock (episode progress)
            # safe_action: NaN -> hold, each value clipped to -1..1 (so a step moves a target at most max_delta)
            seen_q = joint_angles
            if real_arm and tracker.rel is not None:   # holding: show the jaw angle sim shows when holding
                seen_q = joint_angles + [0, 0, 0, 0, 0, HELD_JAW_SHIFT]
            action = real.safe_action(policy(OBS(seen_q, joint_vel, tip, pos, axis, prev_action, slot_top,
                                                 step / STEPS)))
            # the action (each in -1..1) moves each joint's target by up to max_delta rad, inside the joint limits
            new_target = np.clip(target + max_delta * action, real.LO, real.HI)   # as PlaceEnv.step: nudge targets
            # keep each arm target within LEAD rad of the measured angle (targets may not run far ahead of the joint)
            new_target[:5] = np.clip(new_target[:5], joint_angles[:5] - real.LEAD, joint_angles[:5] + real.LEAD)
            if guard(new_target):                   # would self-collide: hold the arm joints, still let the jaw move
                new_target[:5] = target[:5]
            if late_open is not None and not jaw_free:   # --late-open: jaws nearly shut until over the vial
                grip = start_vial + GRIP_ALONG * np.asarray(vial[1], float)   # where the script grips: toward the cap
                jaw_free = (np.linalg.norm(tip[:2] - grip[:2]) < LATE_NEAR and tip[2] < start_vial[2] + late_open)
                if not jaw_free:
                    new_target[5] = min(new_target[5], LATE_JAW)
            # closed on nothing: told to close and shut anyway (the jaw also starts shut, at JAW_MIN: not a miss)
            closed |= target[5] < 0 and joint_angles[5] < (REAL_EMPTY if real_arm else -0.1)
            # about to let go (the jaw target leaves 'closed'; it moves <= MAX_DELTA a step, so test the crossing of 0,
            # not a jump past 0.3): hold so a person can measure
            if pause_release and target[5] < 0 <= new_target[5]:
                arm.write(target)
                if on_pause:                        # e.g. save a camera picture of the held tube
                    on_pause(len(log["q"]))
                real.termios.tcflush(sys.stdin, real.termios.TCIFLUSH)   # drop keys pressed earlier
                input("  holding before release: note how far the tube is from the hole's centre, then Enter lets go ")
                pause_release = False
            if closed and new_target[5] > 0.3:      # reopening after an empty close = the policy retrying: stop
                print("  missed the grasp: stopping (one try)")
                STOP["reason"] = "one try: reopened after closing on nothing"
                break
            # held, then let go: done. Left running, the policy re-closes and dips again (every 2026-11-22 run, sim too:
            # it never saw "the end" in training, the clock just ran out)
            held = held or tracker.rel is not None
            if held and tracker.rel is None and released_at is None:
                released_at = step
            if released_at is not None and step - released_at > AFTER_RELEASE:
                print("  released: stopping")
                # a finished run, ended before the clock ran out. The tracker also counts a jaw that closed on nothing
                # for a moment as a hold (2026-11-25, two missed grasps logged "released"): say so when the jaw
                # readings show no real hold (label()'s HOLD_DWELL rule)
                so_far = {key: np.array(log[key]) for key in ("q", "target")}
                STOP["reason"] = ("released" if len(so_far["q"]) and grasp_hold_steps(so_far) >= HOLD_DWELL else
                                  "jaws reopened without a real hold (the tracker counted a grasp)")
                break
            target = new_target
            arm.write(target)
            prev_action = action
            for key, value in zip(log, (joint_angles, target, action, np.concatenate([pos, axis]), dt, step_start,
                                         wall_tip.fix.offset.copy() if wall_tip else np.zeros(3))):
                log[key].append(value)
            if not real_arm and step % 20 == 0:
                live_preview(f"sim preview: step {step}")
            if step % 5 == 0:
                live("state.json", {"step": step, "steps": STEPS, "q": joint_angles.tolist(), "target": target.tolist(),
                                    "vial": pos.tolist(), "axis": axis.tolist(), "slot_top": np.asarray(slot_top).tolist(),
                                    "held": tracker.rel is not None, "real": bool(real_arm)})
            if arm.realtime:                        # one step lasts DT / SPEED (training: 1/60 s)
                time.sleep(max(0, real.DT / real.SPEED - (time.perf_counter() - step_start)))
    except KeyboardInterrupt:
        print("\nstopped: holding the last target")
        STOP["reason"] = "operator stop (Ctrl+C)"
    if wrist is not None:
        moved = 100 * (tracker.pos - start_vial) if wrist_frames else np.zeros(3)
        print(f"  wrist camera: vial set from {wrist_frames} frames; last {moved[0]:+.1f} fwd {moved[1]:+.1f} left "
              f"{moved[2]:+.1f} up (cm) from the wall camera's")
    if arm.realtime:
        print(f"  {watch.report()}")
    return {k: np.array(v) for k, v in log.items()}


# Jaw-relative vial input (2026-11-19). Every grasp missed 1-4 cm left: the wall camera's vial and the arm's own idea of
# its jaws disagree by 1-3 cm (joint calibration; varies over the mat). The wrist camera rides on the jaws, so the cap
# it sees, put into the arm's frame through the same joints, carries the arm's own error: the policy's "vial - tip"
# becomes what the jaws actually see. Sim (100 scenes, joints 2 deg / camera 1 cm; 3 deg / 2.5 cm): wall camera +
# taught slot 26 % / 13 %; jaw-relative vial every frame 69 % / 55 % (3 mm noise), 61 % / 49 % (1 cm noise). On today's
# real wrist videos the cap sat 2-4 cm right of the wall camera's vial in every run, the way the grasps missed.
CAP_ALONG = scene.VIAL_L / 2 + 0.0083   # vial centre -> cap centre, along the axis (m)
WRIST_MAX = 0.06                        # a vial further than this from the wall camera's is a wrong reading: ignored
WRIST_DZ = 0.02                         # ... or one more than this above / below the mat (the colour version once put
                                        # the vial 3.7 cm under the mat and pulled the arm into the rack)
CAP_C = CAP_ALONG                       # vial centre -> cap centre
CAP_END = scene.VIAL_L / 2 + 2 * 0.0083   # vial centre -> the cap's flat end


def _square(side):
    h = side / 2
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]])


def wrist_vial(img, joint_angles, axis, per_marker=None):
    """The vial's centre in the arm's frame from the ArUco markers on its cap (vision.py targets: ids 10-17 on the flat
    end, 20-47 on the strip around the side), or None. Each marker's pose (solvePnP on its 4 corners) -> the vial
    centre; the camera pose comes from joint_angles through the same model as the tip, so joint error cancels in
    vial - tip. axis: the vial's direction toward the cap (wall camera), only to pick a side marker's sign.
    Why markers: the cap's colour blob gave its distance 1.5-3 cm off on the real camera (2026-11-19)."""
    cv2 = vision.cv2
    corners, ids, _ = vision.DETECTOR.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    if ids is None:
        return None
    position, rotation = wrist_cam_pose(joint_angles)
    found = []
    for four, marker_id in zip(corners, ids.ravel()):
        if not 10 <= marker_id <= 47 or 18 <= marker_id <= 19:
            continue
        end = marker_id < 20
        ok, rvec, tvec = cv2.solvePnP(_square(vision.VIAL_MARKER if end else vision.CAP_STRIP_MARKER),
                                      four.reshape(4, 2).astype(float), WRIST_K, WRIST_DIST,
                                      flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            continue
        marker_axes = rotation @ cv2.Rodrigues(rvec)[0]
        centre, normal = position + rotation @ tvec.ravel(), marker_axes[:, 2]
        if normal @ (position - centre) < 0:            # the marker faces the camera: its normal points outward
            normal = -normal
        if end:                                          # on the flat end: the vial lies straight behind it
            found.append(centre - CAP_END * normal)
        else:                                            # on the side: in to the cap's axis, then back to the centre
            # along the vial: whichever in-plane marker axis lines up with the wall camera's (taping-proof), signed
            along = max(marker_axes[:, 0], marker_axes[:, 1], key=lambda a: abs(a @ axis))
            along = along * np.sign(along @ axis)
            found.append(centre - 0.017 * normal - CAP_C * along)
        if per_marker is not None:                       # (id, vial from this marker, distance): for --vial-look's report
            per_marker.append((int(marker_id), found[-1], float(np.linalg.norm(tvec))))
    return np.mean(found, axis=0) if found else None


def compare_cameras(arm, wall, args, cam_state):
    """--vial-mat FWD LEFT CAP_DEG: the vial placed by hand at a measured spot (cm from the mat's near edge / centre
    line, as real.py touch's spots, where the arm is good to ~1.2 cm). Prints the wall camera's and the wrist camera's
    vial against it; no policy run."""
    fwd, left, heading = args.vial_mat
    truth = np.array([real.MAT_EDGE + fwd / 100, left / 100, vision.LYING_Z])
    axis = np.array([np.cos(np.radians(heading)), np.sin(np.radians(heading)), 0.0])
    show = lambda name, p: print(f"  {name:12s} {100 * (p[0] - real.PAN_XY[0]):5.1f} fwd {100 * p[1]:5.1f} left "
                                 f"{100 * p[2]:4.1f} up | minus truth: {100 * (p[0] - truth[0]):+.1f} fwd "
                                 f"{100 * (p[1] - truth[1]):+.1f} left {100 * (p[2] - truth[2]):+.1f} up (cm)")
    show("truth", truth)
    if wall is None:
        print("  wall camera: no vial found")
    else:
        show("wall camera", wall[0])
        print(f"  wall camera cap direction {np.degrees(np.arctan2(wall[1][1], wall[1][0])):.0f} deg (truth {heading:.0f})")
    wrist = look_at_vial(arm, (truth, axis), cam_state, args.wrist, full=True)
    if wrist is not None:
        show("wrist camera", wrist[0])


def look_at_vial(arm, vial, cam_state, wrist_index, full=False):
    """--vial-look: one reading of the vial from the cap's ArUco markers, from a still look pose above it (like the rack
    marker check), in the arm's own frame. Returns the new (pos, axis), or None (skip the episode). The camera can't
    see the cap during policy-slow's approach (2026-11-19: markers read in 1 of 79 frames), so it looks first."""
    if "wrist" not in cam_state:
        cam_state["wrist"] = vision.open_camera(wrist_index, *WRIST_SIZE)
    live("phase.txt", "vial look: reading the cap markers")
    pos, axis = vial
    pose, miss = look_pose(pos + CAP_C * axis, [*real.HOME[:5], arm.read()[5]], distance=0.20, pixel=LOOK_PIXEL)
    print(f"  vial look: pose {np.round(pose[:5], 2)} (aim error {100 * miss:.1f} cm)")
    if miss > 0.003:
        print("  vial look: odd pose, not moving; skipping")
        return None
    input("  Press Enter: the arm moves above the vial to read its cap markers (keep hands clear) ")
    real.swing(arm, [*real.HOME[:5], arm.read()[5]])
    real.swing(arm, pose)
    time.sleep(0.5)                                     # still: sharp frames
    markers = []
    frames = [(vision.grab(cam_state["wrist"]), arm.read()) for _ in range(5)]
    live_wrist(frames[-1][0])
    _LOOKS["vial"] = outline_markers(frames[-1][0].copy())
    found = [v for v in (wrist_vial(img, q, axis, markers) for img, q in frames) if v is not None]
    if not found:
        vision.cv2.imwrite(os.path.join(HERE, "wrist_seen.jpg"), vision.grab(cam_state["wrist"]))
    real.swing(arm, [*real.HOME[:5], arm.read()[5]])   # straight to the start pose: the wall camera already looked
    if not found:
        print("  vial look: no cap marker seen (wrist_seen.jpg); keeping the wall camera's vial")
        return vial
    for marker_id in sorted({m[0] for m in markers}):     # each marker's own answer: a size mismatch shows up here
        mine = [m for m in markers if m[0] == marker_id]
        d = 100 * (np.median([m[1] for m in mine], axis=0) - pos)
        print(f"    marker {marker_id} ({'end' if marker_id < 20 else 'side'}, {100 * np.median([m[2] for m in mine]):.0f} cm away): "
              f"vial {d[0]:+.1f} fwd {d[1]:+.1f} left {d[2]:+.1f} up")
    seen = np.median(found, axis=0)
    fwd, left, up = 100 * (seen - pos)
    print(f"  vial look: {len(found)}/5 frames; vial {fwd:+.1f} fwd {left:+.1f} left {up:+.1f} up (cm) from the wall camera's"
          " (height not used: the vial lies on the mat)")
    if full:                                             # --vial-mat: the raw reading, height included
        return seen, axis
    if np.linalg.norm((seen - pos)[:2]) > WRIST_MAX:
        print("  vial look: too far from the wall camera's: not trusted; skipping")
        return None
    # ponytail: xy only. Height came out 3.8 cm low (2026-11-19), likely the wrist camera's mount tilt vs the model;
    # a hand-eye calibration of the camera on the jaw would let the height (and a better xy) through
    return np.r_[seen[:2], pos[2]], axis


def taught_top(calibration):
    """The slot's top centre as this arm believes it, from the pose recorded by --teach (raw readings, so a later
    `real.py zero` re-reads them with the new offsets). The script's grip puts the jaw tip GRIP_LOW past the vial's
    centre line, along the jaws (tip frame x). Returns (slot top as the policy gets it, believed height (m)): the height
    stays RACK_TOP because training never varied it (std 2.5 mm), and a taught 1 cm off sent sim to 0 % (2026-11-18)."""
    with open(TAUGHT_JSON) as f:
        raw = np.array(json.load(f)["raw"])
    tip, rotation = real.Kin()(real.to_sim(raw, calibration))
    top = tip - GRIP_LOW * rotation[:, 0] - [0, 0, TAUGHT_ABOVE]
    return np.array([top[0], top[1], RACK_TOP]), top[2]


def cmd_teach(args):
    """--teach: the arm goes limp; you hold it with a vial standing in the slot, gripped as the policy grips it."""
    arm = real.RealArm(args.port, args.id, limp=True)
    print("The arm is limp now: hold it.\n"
          "1. Stand a vial (cap up) on the floor of the target slot, centred in the hole.\n"
          "2. Bring the open jaws around it from the side: jaws level (horizontal), the wrist-camera holder on TOP.\n"
          "3. Height: jaws centred about 1 cm above the rack's top edge.\n"
          "4. Depth: jaw tips just past the vial's middle (about 1 cm short of its far side).\n"
          "5. Squeeze the jaws gently onto the vial and hold still, the vial still standing straight.")
    input("Holding still? Enter to record. ")
    raw = arm.raw()
    arm.close()
    with open(TAUGHT_JSON, "w") as f:
        json.dump({"raw": [float(v) for v in raw], "robot_id": args.id, "date": time.strftime("%Y-%m-%d %H:%M")}, f, indent=1)
    top, height = taught_top(real.load_cal())
    fwd, left = 100 * (top[:2] - real.PAN_XY)
    print(f"saved {TAUGHT_JSON}\nthe arm believes the slot top is {fwd:.1f} cm fwd, {left:.1f} cm left, "
          f"{100 * (height - RACK_TOP):+.1f} cm from the sim rack top; gripper read {raw[5]:.0f} %. Lower the arm to rest.")


def cmd_vial_check(args):
    """--vial-check: camera vs arm on the same vial. The wall camera reads the vial; then you grip it with the limp
    arm and the arm says where it thinks the vial is. Tells a camera error from a joint-calibration error."""
    arm, cam_state = real.RealArm(args.port, args.id, limp=True), {}
    try:
        while input("\nVial lying on the mat, hands and arm clear of it, Enter (q + Enter quits): ").strip() != "q":
            vial = real.vial_from_args(argparse.Namespace(vial=None, camera=args.camera), arm, cam_state)
            if vial is None:
                print("  camera: no vial found")
                continue
            input("  Grip it with the limp arm as the policy does (from above, jaws around its middle), hold, Enter. ")
            tip, rotation = real.Kin()(arm.read())
            held = tip - GRIP_LOW * rotation[:, 0]                  # the vial's centre between the jaws (as --teach)
            cam_cm, arm_cm = 100 * (vial[0][:2] - real.PAN_XY), 100 * (held[:2] - real.PAN_XY)
            print(f"  camera: {cam_cm[0]:.1f} fwd {cam_cm[1]:.1f} left | arm: {arm_cm[0]:.1f} fwd {arm_cm[1]:.1f} left"
                  f" | arm - camera: {arm_cm[0] - cam_cm[0]:+.1f} fwd {arm_cm[1] - cam_cm[1]:+.1f} left (cm)")
    finally:
        arm.close()


# Wrist camera (720p UVC, 120 deg diagonal / 102 deg horizontal, M12 lens) at 1280x720, no lens calibration yet:
# a pinhole from the spec sheet. Its pose on the jaws is the sim's wrist_cam (assets/so101/so101.xml).
WRIST_SIZE = (1280, 720)
WRIST_F = WRIST_SIZE[0] / 2 / np.tan(np.radians(102 / 2))           # focal length (px), ~518
WRIST_K = np.array([[WRIST_F, 0, WRIST_SIZE[0] / 2], [0, WRIST_F, WRIST_SIZE[1] / 2], [0, 0, 1]])
WRIST_DIST = np.zeros(5)
_wrist_json = os.path.join(HERE, "..", "lift", "wrist_camera.json")   # checkerboard fit (vision.py intrinsics --out)
if os.path.exists(_wrist_json):      # 2026-11-18: focal 1027 px, not the spec sheet's 518 (720p uses the sensor's middle)
    with open(_wrist_json) as _f:
        _w = json.load(_f)
    WRIST_K, WRIST_DIST = np.array(_w["K"]), np.array(_w["dist"])
RACK_MARKER = 0.04                     # side (m) of the ArUco taped flat on the rack top, centred over slot 3 (measured 4 cm, 2026-11-20)
RACK_MARKER_ID = 1                     # DICT_4X4_50 (the printed gripper_marker_id1 sheet)


class WristRecorder(threading.Thread):
    """Writes the wrist camera to epNNN_wrist.mp4 as it runs (1280x720 is too big to hold in memory), with each
    frame's time.perf_counter() in epNNN_wrist_t.npy, to line up with the episode log's "t". Data for the
    wrist-camera grasp check (2026-11-19)."""

    def __init__(self, cap, path):
        super().__init__(daemon=True)
        self.cap, self.path, self.times, self.stop, self.latest = cap, path, [], threading.Event(), None
        self.start()

    def run(self):
        video = None
        while not self.stop.is_set():
            ok, img = self.cap.read()
            if not ok:
                continue
            self.times.append(time.perf_counter())
            self.latest = (self.times[-1], img)     # for the jaw-relative vial (run_place)
            self.on_frame(*self.latest)
            if LIVE_DIR is not None and self.times[-1] - getattr(self, "shown", 0) > 0.2:   # --live: 5 Hz
                self.shown = self.times[-1]
                live("wrist.jpg", img)
            if video is None:
                video = vision.cv2.VideoWriter(self.path, vision.cv2.VideoWriter_fourcc(*"mp4v"), 30,
                                               (img.shape[1], img.shape[0]))
            video.write(img)
        if video is not None:
            video.release()

    def on_frame(self, t, img):
        pass

    def close(self):
        self.stop.set()
        self.join()
        np.save(self.path.replace(".mp4", "_t.npy"), np.array(self.times))


_CAM_DATA = mujoco.MjData(real.MODEL)
# --mount-cal (2026-11-20, tilted mount): the real camera's pose relative to the sim's wrist_cam, in that camera's own
# frame (rotation, then shift in m). Identity until measured.
MOUNT_JSON = os.path.join(HERE, "wrist_mount.json")
MOUNT_R, MOUNT_T = np.eye(3), np.zeros(3)
if os.path.exists(MOUNT_JSON):
    with open(MOUNT_JSON) as _f:
        _m = json.load(_f)
    MOUNT_R, MOUNT_T = np.array(_m["R"]), np.array(_m["t"])


def wrist_cam_pose(joint_angles, raw=False):
    """World pose (position, rotation with columns x right / y down / z forward, as OpenCV) of the wrist camera
    where the arm believes it is, at these joint angles (sim rad); with the measured mount (--mount-cal) unless raw."""
    data = _CAM_DATA                        # reused: a new MjData costs ~3 ms (this runs every wrist frame)
    data.qpos[:6] = joint_angles
    mujoco.mj_kinematics(real.MODEL, data)
    mujoco.mj_comPos(real.MODEL, data)
    mujoco.mj_camlight(real.MODEL, data)  # camera poses are filled in here, not by mj_kinematics
    cam = real.MODEL.camera("wrist_cam").id
    # MuJoCo cameras look along -z with y up; OpenCV's look along +z with y down: flip y and z
    position, rotation = data.cam_xpos[cam].copy(), data.cam_xmat[cam].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
    return (position, rotation) if raw else (position + rotation @ MOUNT_T, rotation @ MOUNT_R)


def solve_mount(views, fwd_base, left_base, size):
    """views: [(joint angles, marker pixel corners)] -> (R, t, per-view misfit deg, per-view misfit cm, used).
    A small flat marker fits two camera tilts almost equally well (IPPE's two solutions; on 2026-11-20 the same joints
    and image flipped 34 deg between them), and which edge is its top is easy to get wrong: so every view offers both
    solutions, under each of the marker's four turns (one turn for all views: the marker doesn't move). The set that
    agrees best wins; views over 10 deg off it are dropped; the mount is the rest's mean (rotations by SVD)."""
    angle = lambda A, B: np.degrees(np.arccos(np.clip((np.trace(A.T @ B) - 1) / 2, -1, 1)))
    world = vision.marker_corners(fwd_base, left_base, size=size)
    centre = world.mean(0)

    def candidates(q, corners, k):           # (mount rotation, mount shift) this view allows
        _, rvecs, tvecs, _ = vision.cv2.solvePnPGeneric(world - centre, np.roll(np.asarray(corners, float), k, axis=0),
                                                        WRIST_K, WRIST_DIST, flags=vision.cv2.SOLVEPNP_IPPE)
        p, r = wrist_cam_pose(q, raw=True)
        out = []
        for rvec, tvec in zip(rvecs, tvecs):
            rw = vision.cv2.Rodrigues(rvec)[0]
            rot, pos = rw.T, -rw.T @ (tvec.ravel() - rw @ centre)
            if pos[2] > centre[2]:              # camera above the mat
                out.append((r.T @ rot, r.T @ (pos - p)))
        return out

    def mean(pick):
        u, _, vt = np.linalg.svd(sum(a for a, _ in pick))
        R = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
        return R, np.mean([b for _, b in pick], axis=0)

    best = None
    for k in range(4):
        cands = [candidates(q, c, k) for q, c in views]
        for seed in [c for cs in cands for c in cs]:
            pick = [min(cs, key=lambda c: angle(c[0], seed[0])) for cs in cands]
            R, t = mean(pick)
            score = np.median([angle(R, a) for a, _ in pick])
            if best is None or score < best[0]:
                best = (score, pick)
    pick = best[1]
    R, _ = mean(pick)
    used = [i for i, (a, _) in enumerate(pick) if angle(R, a) < 10]
    R, t = mean([pick[i] for i in used])
    return (R, t, np.array([angle(R, a) for a, _ in pick]),
            np.array([100 * np.linalg.norm(b - t) for _, b in pick]), used)


def cmd_mount_cal(args):
    """--mount-cal FWD LEFT: a marker flat on the mat, its centre FWD cm forward of the mat's near edge and LEFT cm
    left of its centre line, with a white margin. Limp arm: hold it so the wrist camera sees the whole marker, Enter;
    repeat from different angles and heights. The mount (and the marker's exact spot) that fit every view go to
    wrist_mount.json; the raw views to mount_views.json. Without --port: refit from mount_views.json."""
    fwd, left = args.mount_cal
    fwd_base, left_base = real.MAT_EDGE + fwd / 100 - real.PAN_XY[0], left / 100 - real.PAN_XY[1]
    views_json = os.path.join(HERE, "mount_views.json")
    if args.port:
        arm = real.RealArm(args.port, args.id, limp=True)
        wrist = vision.open_camera(args.wrist, *WRIST_SIZE)
        views = []
        try:
            while input(f"[{len(views)} views] hold still with the marker in view, Enter (q + Enter: done, 6+ views): ").strip() != "q":
                img, q = vision.grab(wrist), arm.read()
                vision.cv2.imwrite(os.path.join(HERE, f"mount_view{len(views)}.jpg"), img)
                corners = vision.find_marker(img, args.marker_id)
                if corners is None:
                    print(f"  marker not seen (mount_view{len(views)}.jpg): whole marker in view, white margin around it?")
                    continue
                views.append((q, corners))
                print("  seen")
        finally:
            arm.close()
        with open(views_json, "w") as f:
            json.dump({"marker_cm": [fwd, left], "size_cm": args.marker_size, "id": args.marker_id,
                       "views": [[np.asarray(q).tolist(), c.tolist()] for q, c in views]}, f)
    else:
        if not os.path.exists(views_json):
            raise SystemExit("--mount-cal needs --port (no saved mount_views.json to refit)")
        with open(views_json) as f:
            saved = json.load(f)
        views = [(np.array(q), np.array(c)) for q, c in saved["views"]]
    if len(views) < 3:
        raise SystemExit("need 3+ views that saw the marker")
    R, t, deg, cm, used = solve_mount(views, fwd_base, left_base, args.marker_size / 100)
    angle = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    print(f"mount: turned {angle:.1f} deg, shifted {np.round(100 * t, 1)} cm (camera x right, y down, z forward) "
          f"from the sim's\nper-view misfit: {np.round(deg, 1)} deg, {np.round(cm, 1)} cm; used {len(used)} of {len(views)}")
    if len(used) < 3:
        print("  fewer than 3 views agree: NOT saved")
        return
    if np.linalg.norm(t) > 0.06:
        print("  camera > 6 cm from where the sim puts it: the marker size (or spot) is likely wrong; NOT saved")
        return
    if np.linalg.norm(t) > 0.03:
        print("  camera 3-6 cm from where the sim puts it: possible for the new mount, but check the marker size")
    if np.median(deg[used]) > 5:
        print("  views disagree (median > 5 deg): keep the marker flat and the arm still; saved anyway")
    with open(MOUNT_JSON, "w") as f:
        json.dump({"R": R.tolist(), "t": t.tolist(), "marker_cm": [fwd, left], "views": len(views)}, f, indent=1)
    print(f"saved {MOUNT_JSON}")


# the rack marker seen steeply, washed out, cut at its black border with no white margin (2026-11-22): the default
# detector rejects it
RACK_DETECTOR = vision.LOOSE_DETECTOR


def find_rack_marker(img, marker_id=RACK_MARKER_ID):
    """Pixel corners (4, 2) of the rack marker, or None (vision.find_marker with RACK_DETECTOR)."""
    corners, ids, _ = RACK_DETECTOR.detectMarkers(vision.cv2.cvtColor(img, vision.cv2.COLOR_BGR2GRAY))
    if ids is None or marker_id not in ids.ravel():
        return None
    return corners[list(ids.ravel()).index(marker_id)].reshape(4, 2)


def marker_slot(img, joint_angles, marker_id=RACK_MARKER_ID, size=RACK_MARKER):
    """Slot 0's top centre (x, y, RACK_TOP) and the rack's yaw, from the rack marker in a wrist image, in the arm's
    own frame (so camera / joint errors cancel as with --teach). Returns (top, yaw, marker centre xyz) or None."""
    corners = find_rack_marker(img, marker_id)
    if corners is None:
        return None
    half = size / 2                      # ArUco corner order: top-left, top-right, bottom-right, bottom-left
    square = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]])
    ok, rvec, tvec = vision.cv2.solvePnP(square, corners.astype(float), WRIST_K, WRIST_DIST,
                                         flags=vision.cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        return None
    position, rotation = wrist_cam_pose(joint_angles)
    centre = position + rotation @ tvec.ravel()                     # marker centre, arm frame
    x_axis = rotation @ vision.cv2.Rodrigues(rvec)[0][:, 0]          # the marker's own x, in the arm frame
    yaw = (np.arctan2(x_axis[1], x_axis[0]) + np.pi / 4) % (np.pi / 2) - np.pi / 4   # taped square: nearest 90 deg
    slot0 = centre[:2] + np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]) @ [-0.06, -0.06]
    return np.array([*slot0, RACK_TOP]), float(yaw), centre


# --wrist-only: no wall camera. Eight raised views that together see 88 % of the mat below the jaws, within 40 cm,
# through the real wrist lens with the measured (upside-down) mount: greedy cover over random safe poses (camera
# >= 18 cm and tip >= 12 cm up, looking >= 37 deg down, no self-contact; 2026-11-22), sorted by pan. Each frame goes through the wall camera's own detector,
# vision.detect_vial: the mat plane is mapped through the camera pose the arm believes it has (forward kinematics).
# One view alone misreads a cut-off vial (or the rack's edge), so the answer is the reading most views agree on.
SCAN_VIEWS = np.array([[-0.71, -0.82, 0.37, 1.6, -0.17], [-0.55, -0.87, 0.3, 1.58, 1.46], [-0.29, -0.86, 0.4, 1.54, 0.3],
                       [-0.25, -1.44, 0.53, 1.55, 1.2], [0.21, -1.41, 0.73, 1.26, 1.44], [0.5, -1.08, 0.51, 1.6, -0.28],
                       [0.78, -1.15, 0.62, 1.47, 0.79], [1.0, -0.96, 0.57, 1.28, 1.07]])
JAW_ROWS = 0.65     # the mount is upside down: the jaws fill the image's top ~62 % (wrist_seen.jpg, 2026-11-22)


def wrist_cam_model(joint_angles, K=None):
    """The wrist camera as a vision.py camera dict (K, dist, R, t) at these joint angles, for detect_vial / project."""
    position, rotation = wrist_cam_pose(joint_angles)
    return {"K": WRIST_K if K is None else K, "dist": WRIST_DIST if K is None else np.zeros(5),
            "R": rotation.T, "t": -rotation.T @ position}


def scan_mat(arm, grab, K=None, save=None):
    """Visit SCAN_VIEWS; in each wrist frame detect the vial (below the jaws) and the rack marker. Returns (vial, rack):
    vial = (centre, axis to the cap) that most views agree on (within 2 cm, same line; the cap end by majority), rack =
    (slot 0 top, yaw, marker centre) as the median of marker_slot's readings; either may be None.
    grab() -> BGR frame (real camera or a sim render)."""
    readings, racks = [], []                              # vial: (centre, axis, how far inside the free image)
    live("phase.txt", "scanning the mat with the wrist camera")
    for k, view in enumerate(SCAN_VIEWS):
        real.swing(arm, [*view, arm.read()[5]])
        if arm.realtime:
            time.sleep(0.4)                               # still: sharp frame
        q, img = arm.read(), grab()
        live_wrist(img)
        if save:
            vision.cv2.imwrite(f"{save}_view{k}.jpg", img)
        rack = marker_slot(img, q)
        if rack is not None:
            racks.append(rack)
        h, w = img.shape[:2]
        free = img.copy()
        free[:int(JAW_ROWS * h)] = 0                      # black: neither vial (bright / blue) nor rack (yellow)
        cam = wrist_cam_model(q, K)
        found = vision.detect_vial(free, cam)
        # the bright table / wall past the mat's edge passes for a vial body (sim: 36 cm fwd in every scene)
        if found is None or np.any(np.abs(found[0][:2] - np.array(scene.MAT_CENTER[:2])) > np.array(scene.MAT_HALF[:2]) - 0.03):
            continue
        ends = vision.project(cam, [found[0] - 0.05 * found[1], found[0] + 0.05 * found[1]])
        inside = min(ends[:, 0].min(), (w - ends[:, 0]).min(), (ends[:, 1] - JAW_ROWS * h).min(), (h - ends[:, 1]).min())
        readings.append((found[0], found[1], inside))
        print(f"  scan view {k}: vial {real.describe(found[0], found[1])}")
    rack = None
    if racks:
        rack = (np.median([r[0] for r in racks], axis=0), float(np.median([r[1] for r in racks])),
                np.median([r[2] for r in racks], axis=0))
        print(f"  scan: rack marker in {len(racks)} views")
    if not readings:
        return None, rack
    same = lambda a, b: np.linalg.norm(a[0][:2] - b[0][:2]) < 0.02 and abs(a[1][:2] @ b[1][:2]) > 0.9
    best = max(readings, key=lambda a: (sum(same(a, b) for b in readings), a[2]))
    group = [b for b in readings if same(best, b)]
    cap_votes = sum(np.sign(b[1][:2] @ best[1][:2]) for b in group)
    print(f"  scan: {len(group)} of {len(readings)} vial readings agree")
    # one view alone: only a vial whole inside the free image (a cut-off one reads wrong); the vial look's cap markers
    # check it next (no marker seen there: skip)
    if len(group) < 2 and best[2] < 20:
        print("  scan: one view, vial cut off: not trusted")
        return None, rack
    return (np.mean([b[0] for b in group], axis=0), best[1] * (1 if cap_votes >= 0 else -1)), rack


RACK_LOOK = (np.array([640, 500]), 0.35)   # rack look: marker centre at this pixel, from this far (m): the whole
                                           # 4 cm marker below the jaws, room for the arm's error (2026-11-22: aimed
                                           # at 640,560 from 28 cm it landed ~110 px right, 90 down: cut off)


def look_at_rack(arm, rack, cam_state):
    """Slot 0's top and the rack's yaw from the rack marker, read from a still look pose at the scan's marker (like
    --vial-look: the arm's error at this pose is close to its error over the rack, so much of it cancels). rack: scan
    reading (top, yaw, marker centre). Returns (top, yaw): the look's median, or the scan's if the look sees nothing."""
    live("phase.txt", "rack look: reading the rack marker")
    # RACK_LOOK first; some rack spots have no pose there (2026-11-22: 9.6 cm aim error), so nearer / farther ones
    for pixel, distance in (RACK_LOOK, ((640, 500), 0.30), ((640, 500), 0.40), ((640, 530), 0.26), ((640, 470), 0.45)):
        pose, miss = look_pose(rack[2], [*real.HOME[:5], arm.read()[5]], distance=distance, pixel=np.array(pixel))
        if miss <= 0.003:
            break
    if miss > 0.003:
        print(f"  rack look: no pose reaches it (aim error {100 * miss:.1f} cm); using the wall camera's rack")
        return rack[:2]
    input("  Press Enter: the arm moves above the rack to read its marker (keep hands clear) ")
    real.swing(arm, [*real.HOME[:5], arm.read()[5]])
    real.swing(arm, pose)
    time.sleep(0.5)                                       # still: sharp frames
    frames = [(vision.grab(cam_state["wrist"]), arm.read()) for _ in range(5)]
    live_wrist(frames[-1][0])
    _LOOKS["rack"] = outline_markers(frames[-1][0].copy())
    found = [f for f in (marker_slot(img, q) for img, q in frames) if f is not None]
    if not found:
        vision.cv2.imwrite(os.path.join(HERE, "wrist_seen.jpg"), vision.grab(cam_state["wrist"]))
        print("  rack look: marker not seen (wrist_seen.jpg); using the scan's rack")
        return rack[:2]
    top, yaw = np.median([f[0] for f in found], axis=0), float(np.median([f[1] for f in found]))
    d = 100 * (top - rack[0])
    print(f"  rack look: {len(found)}/5 frames; slot 0 {d[0]:+.1f} fwd {d[1]:+.1f} left from the scan's, "
          f"rack turned {np.degrees(yaw):+.1f} deg")
    return top, yaw


# --gripper-check (2026-11-23): the hand-tuned --vial-shift / --tip-dz measured by the wall camera instead. Before the
# real run the arm stops where the sim preview had it 5 cm above its grasp, then 5 cm above its release; the wall camera
# reads the jaw tip from the FidEx boards on the gripper side (wrist board + the wrist roll servo, fixed-jaw board) and,
# in the same picture, the target is where the camera found it. The tip-to-target offset is what the arm still has to
# move, measured where it acts: joint offsets cancel (the arm returns to nearly the same pose), and so does most of
# camera.json's error: both ends go through it, and the target's height is taken from the rack marker (4 cm, PnP) rather
# than from camera.json. Sim, wall camera aimed at the mat's centre line: a board is seen in 84-95 % of grasp hovers and
# all release hovers (aimed as on 2026-11-22: 47 % / 67 %). Needs the camera at 1280x720 for the check (it switches).
CHECK_ABOVE = 0.045                    # check this far above the grasp / release (m), as the servos believe: the policy descends straight down. The real tip is ~1.7 cm lower than believed: 2.5-3.5 cm touched the vial (2026-11-30); 5 cm put the wrist board off the top of the wall view (2026-11-23)
CHECK_FLOOR = 0.085                    # ... and at least this high (m, servos' numbers): grasps close with the tip ~2 cm up, so
                                       # +4.5 left the real tip (~2 cm lower than believed) ~0.5 cm over the cap (2026-11-30)
CHECK_ABOVE_RELEASE = 0.025            # above the release: the vial is in the jaws (nothing to knock), and the arm often
                                       # comes in level with the slot: never 4.5 cm higher right above it (2026-11-30)
RELEASE_HIGH = 0.15                    # a release this high (servos' numbers) clears the rack: stop at the release pose itself
CHECK_JAW = 0.1                        # jaw angle during the check (rad): nearly shut (real: -0.16 shut, 1.71 open)
CHECK_BOARDS = ("wrist", "fixed_jaw")
CHECK_RES = (1280, 720)                # FidEx markers are ~30 px here, ~15 px (too small) at 640x480
CHECK_MAX = 0.04                       # a correction bigger than this (m) is a misreading: ignored
PLANE_MAX = 0.15                       # the rack-marker height step moves a target more than this (m): misread, ignored. Normal: 4-11 cm (12-07 checks)
# the jaw tip in the gripper's frame, measured by lift/tip_board.py after the 2026-12-01 gripper change; without the
# file the model's tip (site gripperframe, which matched the old black jaw) is used
GRIPPER_TIP_JSON = os.path.join(HERE, "..", "lift", "gripper_tip.json")
_RIG = {}


def hover_poses(log, top):
    """From the sim preview's log: the arm CHECK_ABOVE above its grasp and above its release, on its own way down.
    Returns {"grasp": q or None, "release": q or None}."""
    kin = real.Kin()
    tips = np.array([kin(q)[0] for q in log["q"]])
    jaw = log["target"][:, 5]
    closes = [k + 1 for k in np.flatnonzero((jaw[:-1] >= 0) & (jaw[1:] < 0)) if tips[k + 1, 2] < 0.05]
    opens = [k + 1 for k in np.flatnonzero((jaw[:-1] < 0) & (jaw[1:] >= 0))
             if np.linalg.norm(tips[k + 1, :2] - top[:2]) < 0.04]
    out = {}
    for name, event, rise, floor in (("grasp", closes[:1], CHECK_ABOVE, CHECK_FLOOR),
                                     ("release", opens[-1:], CHECK_ABOVE_RELEASE, 0.0)):
        above = [j for k in event for j in range(k)
                 if tips[j, 2] >= max(tips[k, 2] + rise, floor) and np.linalg.norm(tips[j, :2] - tips[k, :2]) < 0.025]
        out[name] = log["q"][above[-1]].copy() if above else None
        # a policy that lets go high (loop copies: ~20 cm) never rises above it: stop at the release pose itself
        if out[name] is None and name == "release" and event and tips[event[0], 2] >= RELEASE_HIGH:
            out[name] = log["q"][event[0] - 1].copy()
    return out


def seen_tip(img, joint_angles, cam):
    """The jaw tip in the world (through camera.json) from the gripper-side FidEx boards in a wall frame, or None.
    The seen corners are put in the gripper's frame through the servo angles (for the wrist board only the wrist roll
    matters), one PnP gives the gripper's pose in the camera, and the tip is a fixed point of it.
    Returns (tip or None, what was seen)."""
    cv2 = vision.cv2
    if not _RIG:
        _RIG.update(fidex.make_rig())
    found = fidex.detect(img, _RIG)
    ids = [i for i in found if _RIG["markers"][i][0] in CHECK_BOARDS]
    note = ", ".join(f"{b} {sum(_RIG['markers'][i][0] == b for i in ids)}" for b in CHECK_BOARDS) + " markers"
    if len(ids) < 4:
        return None, note
    corners = fidex.world_points(_RIG, joint_angles, ids)        # also poses _RIG["data"] at joint_angles
    data, gripper = _RIG["data"], real.MODEL.body("gripper").id
    rotation, origin = data.xmat[gripper].reshape(3, 3), data.xpos[gripper]
    local = (corners - origin) @ rotation                        # corners in the gripper's frame
    tip = (data.site_xpos[real.MODEL.site("gripperframe").id] - origin) @ rotation
    if os.path.exists(GRIPPER_TIP_JSON):       # the jaw's tip as measured after a gripper change (lift/tip_board.py)
        with open(GRIPPER_TIP_JSON) as f:
            measured = json.load(f)
        # jaws pointing down (the grasp) vs turned (the release, vial upright): measured separately, 1.2 cm apart
        # along the jaw (2026-12-03: one tip for both left the release check ~1.2 cm off, overshooting forward)
        jaws_down = (rotation @ [0.0, 0.0, -1.0])[2] < -0.7
        tip = np.array(measured["tip_in_gripper"] if jaws_down or "tip_turned" not in measured else measured["tip_turned"])
    pixels = np.concatenate([found[i] for i in ids]).astype(float)
    ok, rvec, tvec = cv2.solvePnP(local, pixels, cam["K"], cam["dist"], flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        return None, note + ", PnP failed"
    reproj = cv2.projectPoints(local, rvec, tvec, cam["K"], cam["dist"])[0].reshape(-1, 2) - pixels
    rms = float(np.sqrt(np.mean(np.sum(reproj ** 2, axis=1))))
    note += f", {rms:.1f} px rms"
    if rms > 2.0:
        return None, note + " (too high)"
    tip_cam = cv2.Rodrigues(rvec)[0] @ tip + tvec.ravel()
    return np.asarray(cam["R"]).T @ (tip_cam - np.ravel(cam["t"])), note


def seen_scene(img, joint_angles, cam, slot):
    """rel_obs's camera source: the jaw tip (gripper boards), the lying vial (centre, axis) and the slot's top centre,
    all from one wall frame through one camera model, so their gaps carry neither the servos' error nor the camera
    pose's. Returns {"tip", "vial", "axis", "top"}, each None when not seen. The vial and the slot need the arm out of
    the way (parked); the camera doesn't move, so they keep for the episode and pair with the tip of any later frame."""
    tip = seen_tip(img, joint_angles, cam)[0]
    # a board read on few markers can flip PnP to its mirror pose (sim, noisy frame: 4 wrist markers, 12 cm off at
    # 1.2 px rms): drop a tip farther from the servos' than any servo + camera-pose error (as the gripper check does)
    if tip is not None and np.linalg.norm(tip - real.Kin()(joint_angles)[0]) > CHECK_MAX:
        tip = None
    vial, rack, plane = vision.detect_vial(img, cam), vision.detect_rack(img, cam), rack_plane(img, cam)
    vial_pos = vial and vial[0]
    top = rack and np.array([*vision.rack_slot(rack[0], rack[1], slot), RACK_TOP])
    # the tip is a 3D point in the camera's frame (PnP), but the vial and slot are pixel rays met with a plane: through
    # the camera pose alone that plane's height is off with the pose (sim: camera 5 cm off -> gaps off 2-4 cm); the
    # rack marker measures the plane in the camera's frame, so all three are then camera-frame points
    if plane is not None:
        vial_pos = vial_pos if vial_pos is None else on_plane(vial_pos, cam, plane)
        top = top if top is None else on_plane(top, cam, plane)
    return {"tip": tip, "vial": vial_pos, "axis": vial and vial[1], "top": top}


class TipFix:
    """The continuous gripper check (ledger to-do 3): the jaw tip as the wall camera sees it (wrist board) on every frame
    it can read, and between reads the servos' tip plus the last offset seen. Replaces the two stop-and-look checks.
    One frame can't jerk the policy's target: each reading moves the offset SMOOTH of the way, and a reading farther
    than CHECK_MAX from the servos' tip is a misreading (PnP mirror flip). Fed to the policy as its tip input."""
    SMOOTH = 0.3

    def __init__(self):
        self.offset, self.reads, self.frames = np.zeros(3), 0, 0

    def see(self, img, joint_angles, cam, fk_tip):
        """One wall frame taken at joint_angles; fk_tip: the servos' tip at those angles (as the policy loop computes it)."""
        self.frames += 1
        tip = seen_tip(img, joint_angles, cam)[0]
        if tip is None or np.linalg.norm(tip - fk_tip) > CHECK_MAX:
            return
        self.offset = (tip - fk_tip) if not self.reads else self.offset + self.SMOOTH * (tip - fk_tip - self.offset)
        self.reads += 1

    def __call__(self, fk_tip):
        return fk_tip + self.offset


class WallTip(WristRecorder):
    """--continuous: records the wall camera (at CHECK_RES) like WristRecorder and feeds each frame to a TipFix, with
    the joint angles read nearest the frame's time (run_place appends them to .readings). In this thread: reading the
    board takes 20-40 ms, longer than a policy step."""

    # only frames taken with the arm nearly still: moving, the board blurs and the frame's joint reading is tens of ms
    # off (2026-11-30: reading every frame, 1 grasp in 5; the stop-and-look check, still frames, placed)
    STILL, WINDOW = np.radians(0.5), 0.1          # max joint change (rad) over the last WINDOW s

    def __init__(self, cap, path, cam):
        self.fix, self.cam, self.readings, self.kin, self.moving = TipFix(), cam, [], real.Kin(), 0
        super().__init__(cap, path)

    def on_frame(self, t, img):
        recent = list(self.readings)
        if not recent:
            return
        at = lambda when: min(recent, key=lambda r: abs(r[0] - when))[1]
        q = at(t)
        if np.abs(q[:5] - at(t - self.WINDOW)[:5]).max() > self.STILL:
            self.moving += 1
            return
        self.fix.see(img, q, self.cam, self.kin(q)[0])


def rack_plane(img, cam):
    """The rack marker's centre and its up direction in the camera's frame (PnP on its 4 corners), or None."""
    cv2 = vision.cv2
    corners = find_rack_marker(img)
    if corners is None:
        return None
    half = RACK_MARKER / 2
    square = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]])
    ok, rvec, tvec = cv2.solvePnP(square, corners.astype(float), cam["K"], cam["dist"], flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        return None
    up = cv2.Rodrigues(rvec)[0][:, 2]
    return tvec.ravel(), (-up if up @ tvec.ravel() > 0 else up)   # up: toward the camera


def on_plane(point, cam, plane):
    """A point the wall camera found on a level plane (through camera.json: the vial at LYING_Z, the slot at RACK_TOP),
    slid along its own pixel ray onto that height measured from the rack marker instead. camera.json's height / tilt
    error moves such a point along the ray (sim: ~0.7 cm per cm of height error), but not the jaw tip from the boards."""
    centre, up = plane
    R, t = np.asarray(cam["R"]), np.ravel(cam["t"])
    ray = R @ point + t                                  # the point in the camera's frame: its ray's direction
    on = centre + (point[2] - RACK_TOP) * up             # a point at the target's height, from the marker
    return R.T @ ((up @ on) / (up @ ray) * ray - t)


def grab_check(cap, arm, n=3):
    """n (wall frame, joint angles) at CHECK_RES, then the camera back at camera.json's 640x480; None if it won't."""
    cv2 = vision.cv2
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CHECK_RES[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CHECK_RES[1])
    frames = [(vision.grab(cap), arm.read()) for _ in range(n)]
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)              # back to camera.json's size (vial, rack, recording)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if frames[0][0].shape[1] != CHECK_RES[0]:
        print(f"  gripper check: the camera gave {frames[0][0].shape[1]} px wide frames, not {CHECK_RES[0]}: skipped")
        return None
    return frames


def gripper_check(arm, q, name, cam_state, intrinsics=None, save=None):
    """--gripper-check: the arm goes to q (above its grasp / release), the wall camera reads the jaw tip at 720p.
    Returns {"tip": (tip seen, tip the servos say), world (m), or None if no gripper board was read,
    "plane": rack_plane or None, "cam": the 720p camera model}."""
    cv2 = vision.cv2
    live("phase.txt", f"gripper check above the {name}")
    real.termios.tcflush(sys.stdin, real.termios.TCIFLUSH)
    input(f"  Press Enter: the arm moves {100 * CHECK_ABOVE:.1f} cm above its {name} for a wall-camera check "
          "(keep hands clear) ")
    # jaws nearly shut for the check: the open jaws knocked the vial / rack (2026-11-30). The tip (the fixed jaw's
    # frame) and the wrist board don't move with the jaw
    q = np.r_[q[:5], CHECK_JAW]
    real.swing(arm, [*real.HOME[:5], CHECK_JAW])
    real.swing(arm, q)
    time.sleep(0.5)                                     # still: sharp frames
    frames = grab_check(cam_state["cap"], arm)
    real.swing(arm, [*real.HOME[:5], arm.read()[5]])
    if frames is None:
        return None
    if save:
        cv2.imwrite(save, frames[-1][0])
    cam = fidex.wall_camera(CHECK_RES, intrinsics, frames[-1][0], cam_state.get("pose"))   # table board when seen
    seen = [(seen_tip(img, joints, cam), joints) for img, joints in frames]
    print(f"  gripper check above the {name}: {seen[-1][0][1]}")
    tips = [(tip, joints) for (tip, _), joints in seen if tip is not None]
    planes = [p for p in (rack_plane(img, cam) for img, _ in frames) if p is not None]
    check = {"cam": cam, "plane": (np.median([p[0] for p in planes], axis=0), np.median([p[1] for p in planes], axis=0))
             if planes else None,
             "tip": (np.median([t for t, _ in tips], axis=0), real.Kin()(np.median([j for _, j in tips], axis=0))[0])
             if tips else None}
    live_check(frames[-1][0], cam, check["tip"], name)
    return check


def live_check(img, cam, tip, name):
    """--live: the gripper check's wall frame with what it read: the wrist-board markers (yellow), the table board,
    cap and rack markers, the tip the camera sees (green dot), the tip the servos believe (red ring) and the gap."""
    if LIVE_DIR is None:
        return
    cv2 = vision.cv2
    board = fidex.detect(img, _RIG)
    img = outline_markers(img.copy())
    for corners in board.values():
        cv2.polylines(img, [np.asarray(corners, np.int32).reshape(-1, 1, 2)], True, (0, 255, 255), 2)
    if tip is None:
        text = "wrist board not read: no correction from this check"
    else:
        seen, believed = (tuple(p) for p in vision.project(cam, [tip[0], tip[1]]).astype(int))
        cv2.line(img, believed, seen, (255, 255, 255), 2)
        cv2.circle(img, seen, 12, (0, 255, 0), -1)
        cv2.circle(img, believed, 16, (0, 0, 255), 4)
        gap = 100 * (tip[0] - tip[1])
        text = f"tip off by {gap[0]:+.1f} fwd, {gap[1]:+.1f} left, {gap[2]:+.1f} up (cm)"
    for colour, thick in (((0, 0, 0), 6), ((255, 255, 255), 2)):
        cv2.putText(img, f"{name} check: {text}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.1, colour, thick)
    live("wall.jpg", img)
    live("phase.txt", f"gripper check above the {name}: {text}")


CAM_ARM_JSON = os.path.join(HERE, "..", "lift", "camera_arm.json")   # the pose camera_from_arm last solved


def use_pose(cam_state, camera, R, t):
    """Set the wall camera's pose for the vial / rack finding ("cam", 640x480) and the gripper check ("pose")."""
    if "cap" not in cam_state:
        cam_state["cap"], cam_state["cam"] = vision.open_camera(int(camera)), vision.load_camera()
    cam_state["pose"] = (np.asarray(R), np.asarray(t))
    cam_state["cam"] = {**cam_state["cam"], "R": np.asarray(R), "t": np.asarray(t)}


def saved_pose(cam_state, camera):
    """The pose camera_from_arm saved on an earlier run (camera_arm.json), if any; the log column."""
    if not os.path.exists(CAM_ARM_JSON):
        return {}
    with open(CAM_ARM_JSON) as file:
        saved = json.load(file)
    use_pose(cam_state, camera, saved["R"], saved["t"])
    print(f"  camera pose: saved from the arm on {saved['when']} (moved the camera? run with --camera-from-arm)")
    return {"cam_from_arm": f"saved {saved['when']}"}


def camera_from_arm(arm, cam_state, camera, intrinsics=None, save=None):
    """--camera-from-arm: the wall camera's pose from the gripper boards at fidex.SHOW_POSES (no corner-drag), saved to
    camera_arm.json so later runs reuse it (saved_pose). camera.json then only gives the lens. ~2 cm rough (the servos'
    error); the gripper check cancels that. Returns the log columns."""
    if "cap" not in cam_state:
        cam_state["cap"], cam_state["cam"] = vision.open_camera(int(camera)), vision.load_camera()
    if not _RIG:
        _RIG.update(fidex.make_rig())
    live("phase.txt", "camera from the arm: showing the gripper boards")
    frames = []
    for k, q in enumerate(fidex.SHOW_POSES):
        real.swing(arm, [*q, arm.read()[5]])
        time.sleep(0.5)                                  # still: sharp frames
        got = grab_check(cam_state["cap"], arm, 1)
        if got:
            frames += got
            if save and k == 0:
                vision.cv2.imwrite(save, got[0][0])
    real.to_park(arm)
    got = fidex.camera_from_arm(frames, fidex.wall_camera(CHECK_RES, intrinsics), _RIG)
    if got is None:
        print("  camera from the arm: too few gripper markers seen, camera.json's pose used")
        return {"cam_from_arm": "not solved"}
    cam, rms, n = got
    dist, ang = fidex.camera_difference(cam, vision.load_camera())
    print(f"  camera from the arm: {n} markers over {len(frames)} poses, {rms:.1f} px rms; "
          f"{dist:.1f} cm / {ang:.1f} deg from camera.json")
    use_pose(cam_state, camera, cam["R"], cam["t"])
    with open(CAM_ARM_JSON, "w") as file:
        json.dump({"R": np.asarray(cam["R"]).tolist(), "t": np.ravel(cam["t"]).tolist(),
                   "when": time.strftime("%Y-%m-%d %H:%M"), "markers": n, "rms_px": round(rms, 2)}, file, indent=1)
    return {"cam_from_arm": f"{n} markers {rms:.1f} px", "cam_vs_json_cm": f"{dist:.1f}", "cam_vs_json_deg": f"{ang:.1f}"}


def corrected(target, check, label):
    """The target as the policy should get it after a gripper check: where the arm believes its tip is, plus the
    seen target - tip, and the tip height error (for --tip-dz: + = the arm is lower than it believes). None: too far."""
    seen, believed = check
    new = believed + (target - seen)
    shift, dz = new[:2] - target[:2], seen[2] - believed[2]
    print(f"  gripper check: {label} moved {100 * shift[0]:+.1f} fwd {100 * shift[1]:+.1f} left, tip height "
          f"{100 * dz:+.1f} cm (camera - servos)")
    if max(np.abs(shift).max(), abs(dz)) > CHECK_MAX:
        print(f"  gripper check: more than {100 * CHECK_MAX:.0f} cm: not trusted, hand corrections used")
        return None
    return np.r_[new[:2], target[2]], dz


def continuous_aim(arm, cam_state, vial, top, intrinsics=None):
    """--continuous, arm parked: one 720p wall frame. Returns ((vial, slot top) on the rack marker's plane, or None if
    the marker isn't seen) and the 720p camera model WallTip reads the board with."""
    parked = grab_check(cam_state["cap"], arm, 1)
    if parked is None:
        raise SystemExit("--continuous: the wall camera won't give 1280x720 frames")
    cam = fidex.wall_camera(CHECK_RES, intrinsics, parked[0][0], cam_state.get("pose"))
    plane = rack_plane(parked[0][0], cam)
    if plane is None:
        print("  continuous check: rack marker not seen, vial / slot from the camera pose alone")
        return None, cam
    return ((on_plane(vial[0], cam, plane), vial[1]), on_plane(top, cam, plane)), cam


def check_episode(arm, plan, vial, top, args, cam_state, out, ep):
    """--gripper-check for one episode: both checks, each replacing its hand correction when it reads a board.
    plan: the sim preview's log. Returns (vial, slot top, tip_dz (MAT, RACK) in m) for run_place, and the names of the
    checks that read the wrist board ("grasp", "release"), for the log."""
    hand_dz = np.resize(np.array(args.tip_dz, float) / 100, 2)       # one value -> the same at the mat and the rack
    dz, read = hand_dz.copy(), []
    hovers = hover_poses(plan, top)
    pos, axis = vial
    parked = grab_check(cam_state["cap"], arm, 1)      # the rack marker with the arm out of the way (else: the checks')
    plane = parked and rack_plane(parked[0][0], fidex.wall_camera(CHECK_RES, args.intrinsics, parked[0][0],
                                                                  cam_state.get("pose")))
    for k, (name, target) in enumerate((("grasp", pos), ("release", top))):
        found = None
        if hovers[name] is None:
            print(f"  gripper check: the preview has no {name} to check above")
        else:
            check = gripper_check(arm, hovers[name], name, cam_state, args.intrinsics,
                                  os.path.join(out, f"ep{ep:03d}_check_{name}.jpg"))
            plane = plane or check and check["plane"]
            if check and check["tip"] is not None:
                seen = on_plane(target, check["cam"], plane) if plane else target
                if np.linalg.norm(seen - target) > PLANE_MAX:   # a misread marker sent the vial to 7 m (2026-12-10)
                    print(f"  gripper check: the rack marker moved the {name} target "
                          f"{100 * np.linalg.norm(seen - target):.0f} cm: not trusted, camera.json height used")
                    seen, plane = target, None
                print(f"  gripper check: target height from the {'rack marker' if plane else 'camera.json (rack marker not seen or not trusted)'}")
                found = corrected(seen, check["tip"], "vial" if name == "grasp" else "slot")
                if found:
                    found = (np.r_[found[0][:2], target[2]], found[1])
        if found is None:
            print(f"  gripper check above the {name}: no reading, hand corrections used")
            if name == "grasp" and args.vial_shift:
                pos = pos + np.r_[np.array(args.vial_shift) / 100, 0]
            continue
        dz[k] = found[1]
        read.append(name)
        if name == "grasp":
            pos = found[0]
        else:
            top = found[0]
    if any(args.check_dz_offset):         # the check's height reads high: closes above the vial (2026-12-03)
        offset = np.resize(np.array(args.check_dz_offset, float) / 100, 2)    # one value -> both; two: MAT RACK
        dz = dz + np.where([n in read for n in ("grasp", "release")], offset, 0.0)
    if args.slot_shift:                   # the release check's forward correction overshot ~3 cm (2026-12-03)
        top = top + np.r_[np.array(args.slot_shift) / 100, 0]
        print(f"  slot target shifted by hand: {args.slot_shift[0]:+.1f} fwd {args.slot_shift[1]:+.1f} left cm")
    print(f"  tip height corrections: mat {100 * dz[0]:+.1f}, rack {100 * dz[1]:+.1f} cm")
    return (pos, axis), top, dz, read


SIM_WRIST_H = 720
SIM_WRIST_K = np.array([[WRIST_K[1, 1], 0, WRIST_SIZE[0] / 2], [0, WRIST_K[1, 1], SIM_WRIST_H / 2], [0, 0, 1]])


def sim_wrist_frame(arm):
    """--sim --wrist-only: the wrist camera's view in the sim scene, with the real lens's field of view (no distortion)."""
    from so101 import render
    m, d = arm.m, arm.d
    m.vis.global_.offwidth, m.vis.global_.offheight = WRIST_SIZE[0], SIM_WRIST_H
    m.cam_fovy[m.camera("wrist_cam").id] = np.degrees(2 * np.arctan(SIM_WRIST_H / 2 / SIM_WRIST_K[1, 1]))
    mujoco.mj_forward(m, d)
    # the measured mount (upside down, shifted): the renderer reads the camera pose from d, so set it there
    position, rotation = wrist_cam_pose(arm.read())
    cam = m.camera("wrist_cam").id
    d.cam_xpos[cam], d.cam_xmat[cam] = position, (rotation @ np.diag([1.0, -1.0, -1.0])).ravel()
    # ponytail: hide the sim's hand (from the measured spot its mesh fills ~60 % of the frame, not the real jaws'
    # region); scan_mat blanks the real jaws' rows (JAW_ROWS) instead
    hand = np.isin(m.geom_bodyid, [m.body(n).id for n in ("wrist", "gripper", "camera_mount", "moving_jaw_so101_v1")])
    alpha = m.geom_rgba[hand, 3].copy()
    m.geom_rgba[hand, 3] = 0
    img = render.render(m, d, "wrist_cam", SIM_WRIST_H, WRIST_SIZE[0])
    m.geom_rgba[hand, 3] = alpha
    return vision.cv2.cvtColor(img, vision.cv2.COLOR_RGB2BGR)


LOOK_PIXEL = (640, 530)   # where --vial-look puts the cap: below the jaws (tilted mount, 2026-11-20: at the centre
                          # the jaw tips hid it; at 590 the arm's error put it off the bottom edge, 2026-11-22)


def look_pose(marker, start, distance=0.22, pixel=None):
    """Joint angles that point the wrist camera straight at the marker point (image centre) from `distance` away,
    from above (straight down is out of reach over the rack). Damped least squares on the sim's wrist_cam; the
    gripper stays as in `start`. Returns (q, aim error in m)."""
    q = np.array(start, float)
    ray = np.array([0.0, 0.0, 1.0]) if pixel is None else np.linalg.solve(WRIST_K, [*pixel, 1.0])
    ray /= np.linalg.norm(ray)              # the view ray (camera frame) the marker should lie on: centre by default
    def res(q):
        position, rotation = wrist_cam_pose(q)
        to_marker = marker - position
        return np.r_[0.2 * (to_marker / np.linalg.norm(to_marker) - rotation @ ray),   # look straight at it
                     np.linalg.norm(to_marker) - distance,
                     0.05 * min(0.0, position[2] - marker[2] - 0.15)]                   # camera >= 15 cm above it
    for _ in range(100):
        r = res(q)
        J = np.column_stack([(res(q + e) - r) / 1e-5 for e in 1e-5 * np.eye(6)[:5]])
        q[:5] = np.clip(q[:5] - np.linalg.solve(J.T @ J + 1e-4 * np.eye(5), J.T @ r), real.LO[:5], real.HI[:5])
    position, rotation = wrist_cam_pose(q)
    off_axis = np.cross(rotation @ ray, marker - position)          # how far the view ray passes from the marker
    return q, float(np.hypot(np.linalg.norm(off_axis), np.linalg.norm(marker - position) - distance))


def cmd_marker_check(args):
    """--marker-check: hold the limp arm so the wrist camera sees the rack marker; prints slot 0 from it next to the
    hand-taught one (taught_slot.json). Enter per reading, q + Enter to stop."""
    taught = taught_top(real.load_cal())[0] if os.path.exists(TAUGHT_JSON) else None
    if args.look and taught is None:
        raise SystemExit("--look aims at the taught rack: run --teach first")
    arm = real.RealArm(args.port, args.id, limp=not args.look)
    wrist = vision.open_camera(args.wrist, *WRIST_SIZE)
    if args.look:      # one fixed pose above the marker every time: the arm's error there repeats, so it cancels
        slot3 = taught[:2] + np.array([0.06, 0.06])          # rack turn ignored for aiming (it is < 5 deg)
        # ponytail: always solve from HOME so the pose doesn't depend on where the arm was (from a raised start it
        # found an elbow-backwards pose straight up)
        pose, miss = look_pose(np.r_[slot3, RACK_TOP], [*real.HOME[:5], arm.read()[5]], distance=RACK_LOOK[1],
                               pixel=RACK_LOOK[0])   # as --rack-look
        print(f"look pose {np.round(pose[:5], 2)} (aim error {100 * miss:.1f} cm); moving there (raised route)")
        if miss > 0.003:
            raise SystemExit("aim error over 0.3 cm: odd pose, not moving")
        input("Press Enter: the arm moves above the rack (keep hands clear). ")
        real.swing(arm, [*real.HOME[:5], arm.read()[5]])
        real.swing(arm, pose)
    # ponytail: one constant correction for the camera-mount / wrist error, turned with the look pose's pan (the
    # error turns with it); --save-fix measures it against the teach. Upgrade: fit the mount if it doesn't hold.
    turn = lambda a: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    fix = np.array(json.load(open(MARKER_FIX_JSON))["offset"]) if args.look and os.path.exists(MARKER_FIX_JSON) \
        and not args.save_fix else np.zeros(2)
    if fix.any():
        print(f"marker fix {100 * fix.round(3)} cm (pan frame) applied")
    misses = []
    try:
        while input("Press Enter to take a reading (the arm stays still), or q + Enter to finish: ").strip() != "q":
            img = vision.grab(wrist)
            live_wrist(img)
            found = marker_slot(img, arm.read())
            if found is None:
                vision.cv2.imwrite(os.path.join(HERE, "wrist_seen.jpg"), img)   # what the camera actually gave
                print(f"  marker {RACK_MARKER_ID} not seen (seen: {vision.marker_ids(img) or 'none'}; "
                      f"image {img.shape[1]}x{img.shape[0]} saved to wrist_seen.jpg)")
                continue
            top, yaw, centre = found
            if args.look:
                top[:2] += turn(pose[0]) @ fix
            fwd, left = 100 * (top[:2] - real.PAN_XY)
            line = (f"  slot 0: {fwd:.1f} fwd, {left:.1f} left, rack turned {np.degrees(yaw):+.1f} deg; marker "
                    f"{100 * (centre[2] - RACK_TOP):+.1f} cm from the rack top height")
            if taught is not None:
                line += f"; vs taught: {100 * (top[:2] - taught[:2]).round(3)} cm"
                misses.append(taught[:2] - top[:2])
            print(line)
        if args.save_fix and args.look and misses:
            fix = turn(-pose[0]) @ np.mean(misses, axis=0)
            json.dump({"offset": fix.tolist(), "pan": float(pose[0])}, open(MARKER_FIX_JSON, "w"))
            print(f"saved marker fix {100 * fix.round(3)} cm (pan frame) to {os.path.basename(MARKER_FIX_JSON)}")
    finally:
        if args.look:
            real.to_park(arm)
        arm.close()


def rack_pose(model, data):
    """The sim rack's near-right corner (x, y) and turn (rad)."""
    rack_body = data.body("rack")
    rotation = rack_body.xmat.reshape(3, 3)
    # yaw (turn about the vertical axis) from the rotation matrix's first column
    return rack_body.xpos[:2].copy(), float(np.arctan2(rotation[1, 0], rotation[0, 0]))


def main():
    """Command line: run --episodes attempts (sim or real), judge each, and log them to real_runs/<time>/.

    Each real attempt: park aside so the camera sees the mat -> you place the vial -> the camera finds the vial and the
    rack -> HOME -> run_place (the policy, inside the safety layers) -> park -> the camera checks for a standing vial
    and you confirm. trials.csv gets one row per attempt (scene + outcome), the input of failure_loop/fail2sim.py;
    epNNN.npz keeps every step's joint angles, targets and actions."""
    global STEPS                       # set from --steps below
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sim", action="store_true", help="sim arm in PlaceEnv's scene (true vial pose, random slot)")
    parser.add_argument("--port")
    parser.add_argument("--dry-run", action="store_true", help="with --port: read the real arm and the camera, but "
                        "send every command to a sim arm started from the real pose (the camera's scene), and audit them")
    parser.add_argument("--id", default="lab_follower")
    parser.add_argument("--camera", default="0", help="camera index for the vial")
    parser.add_argument("--slot", type=int, default=0, help="target slot: 0 near-right, 1 far-right, 2 near-left, 3 far-left")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--stop-after", type=int, help="run only this many policy steps, then hold (watched tests)")
    parser.add_argument("--policy", default="policy-slow", help="folder with model.zip + vecnormalize.pkl, or 'expert': "
                        "so101/expert.py's deploy-mode expert (2026-12-07; its retry log-only unless --expert-retry)")
    parser.add_argument("--expert-retry", action="store_true", help="with --policy expert: let the expert act on its "
                        "feel for the vial (a jaw on it: up, 1.5 cm sideways, down again). Off: it only logs the signal "
                        "(trials.csv expert_stall_mm, epNNN_expert.json), the sim's 16 mm being unproven on the real arm")
    parser.add_argument("--p-gain", type=int, default=16, help="servo position P gain (LeRobot 16, factory 32): higher = less stopping short")
    parser.add_argument("--max-delta", type=float, default=real.MAX_DELTA)
    parser.add_argument("--steps", type=int, default=STEPS, help="policy steps per episode; policy-slow 840, older policies 600")
    parser.add_argument("--speed", type=float, default=1.0, help="loop speed as a fraction of training's 60 Hz; policy-slow is already slow (1.0: 76 %% in --sim, 200 scenes), older policies: 0.8")
    parser.add_argument("--torque", type=float, default=real.ARM_TORQUE, help="arm servos' torque cap, 0-1")
    parser.add_argument("--rack", type=float, nargs=2, metavar=("FWD_CM", "LEFT_CM"),
                        help="rack's top near-right corner as the arm reads it (mirror), instead of the camera's; the turn still comes from the camera")
    parser.add_argument("--cap", type=float, help="the cap's direction (deg; 0 = away from the robot, 90 = left), overriding the wall camera's")
    parser.add_argument("--vial-mat", type=float, nargs=3, metavar=("FWD", "LEFT", "CAP_DEG"), help="no run: score the wall and wrist cameras against a vial placed by hand: centre cm forward of the mat's near edge, cm left of its centre line (as real.py touch's spots), cap direction (0 = away from the robot, 90 = left)")
    parser.add_argument("--wrist-only", action="store_true", help="no wall camera: the arm scans the mat with the wrist camera for the vial (6 raised views); the slot is the taught one (--teach). With --sim: rendered wrist frames")
    parser.add_argument("--rack-look", action="store_true", help="before each run, the arm looks at the rack's ArUco (id 1, over slot 3) and takes the slot from it (arm's own frame); no --teach needed, the rack can be anywhere")
    parser.add_argument("--vial-look", action="store_true", help="before each run, the arm looks at the vial's cap markers from above and takes the vial from them (arm's own frame)")
    parser.add_argument("--wrist-vial", action="store_true", help="vial input from the wrist camera until the grasp (the ArUco markers on the cap; test a run without it first: analyse its wrist video)")
    parser.add_argument("--vial-check", action="store_true", help="limp arm: the wall camera's vial vs where the arm says it is when gripping it")
    parser.add_argument("--marker-check", action="store_true", help="limp arm: slot 0 from the rack marker in the wrist camera, vs the taught one")
    parser.add_argument("--save-fix", action="store_true", help="with --marker-check --look: save the mean marker-vs-taught offset as the marker fix")
    parser.add_argument("--look", action="store_true", help="with --marker-check: the arm drives itself to one fixed look pose above the marker")
    parser.add_argument("--wrist", type=int, default=1, help="wrist camera index; real runs record it (-1: don't)")
    parser.add_argument("--teach", action="store_true", help="record the taught slot pose (limp arm, by hand), then exit")
    parser.add_argument("--taught", action="store_true", help="slot from the --teach pose instead of the camera (rack fixed to the base); the vial is shifted by the same camera-vs-arm offset")
    parser.add_argument("--pause-release", action="store_true", help="hold still just before letting go (to measure aim)")
    parser.add_argument("--tip-dz", type=float, nargs="+", metavar="CM", help="real arm default 2 -1 (2026-11-22). cm added to the tip height (mirror reads -x on the mat: give +x); two values MAT RACK: one for the grasp, one for the carry/place (positive = the arm goes lower)")
    parser.add_argument("--gripper-check", action="store_true", help="before each real run, the arm stops 5 cm above its grasp and its release (from the sim preview) and the wall camera measures the jaw tip (FidEx boards) against the vial / slot: replaces --vial-shift / --tip-dz (each falls back to them if no gripper board is read)")
    parser.add_argument("--check-dz-offset", type=float, nargs="+", default=[0.0], metavar="CM", help="with --gripper-check: one value, or two (MAT RACK): cm added to the check's tip height correction (+ = the arm goes lower). 2026-12-03: the check said -2.6 cm and the jaws closed ~1 cm above the vial's middle; touch said ~-1.7")
    parser.add_argument("--slot-shift", type=float, nargs=2, metavar=("FWD", "LEFT"), help="with --gripper-check: cm added to the slot target after the release check (2026-12-03: the vial came down ~3 cm too far forward after a +3.4 fwd check correction: try -3 0)")
    parser.add_argument("--yolo", action="store_true", help="find the vial with yolo_vial.py's keypoint model (yolo/vial.pt) instead of the colour detector; run with `uv run --no-sync` (ultralytics is installed outside uv sync)")
    parser.add_argument("--continuous", action="store_true", help="the continuous gripper check (no stops): during the run the wall camera (1280x720) reads the wrist board on every frame and the policy's tip input is the servos' plus the camera's offset (TipFix); the vial and slot get the rack marker's plane. Needs the saved camera pose (--camera-from-arm once)")
    parser.add_argument("--camera-from-arm", action="store_true", help="run this after moving the wall camera: in the first episode the arm shows its gripper boards to it at 5 poses (tip 16+ cm up, clear of the rack) and the camera's pose is solved from them (no corner-drag; camera.json then only gives the lens) and saved to lift/camera_arm.json. Later --gripper-check runs reuse the saved pose without this flag")
    parser.add_argument("--intrinsics", help="with --gripper-check: the wall camera's lens calibration at 1280x720 (lift/, vision.py intrinsics --res 1280 720 --out FILE); default: camera.json's scaled")
    parser.add_argument("--vial-shift", type=float, nargs=2, metavar=("FWD", "LEFT"), help="real arm default -2 1 (2026-11-22). cm added to the vial position before the run (after --vial-look): if the jaws land 1 cm to the robot's right of the vial, give 0 1")
    parser.add_argument("--mount-cal", type=float, nargs=2, metavar=("FWD", "LEFT"), help="no run: measure the wrist camera mount from aruco.png (id 0) flat on the mat, centre FWD cm forward of its near edge, LEFT cm left of its centre line, top edge away from the robot; saves wrist_mount.json")
    parser.add_argument("--marker-size", type=float, default=100 * vision.MARKER, help="with --mount-cal: the printed marker's black square side (cm); the 17.5 cm one is too big to fit the views")
    parser.add_argument("--marker-id", type=int, default=0, help="with --mount-cal: ArUco id (0: aruco.png; 1: the rack's 4 cm marker, which works as well in the offline test)")
    parser.add_argument("--live", metavar="DIR", help="write live state / camera frames here for wizard.py")
    parser.add_argument("--session", default=time.strftime("%Y%m%d"), help="lab session name for trials.csv (default: today's date)")
    parser.add_argument("--vial-id", help="which vial is on the mat, for trials.csv (e.g. plain = blue cap, marked = "
                                          "marker strip on the cap); the camera finds them differently")
    parser.add_argument("--retry", action="store_true",
                        help="recovery: after a missed grasp or a drop, offer one retry from where the vial lies now "
                             "(you confirm it; it is a full attempt: camera, sim preview, gripper check, every guard; "
                             "logged with retry_of = the first try's episode; it doesn't count toward --episodes)")
    parser.add_argument("--scene-id", help="the scene's id from a failure_loop/scene_list.py list (e.g. collect-04, "
                                           "eval-07), for trials.csv; eval-... rows are held out of training")
    # default ideal (2026-11-25): with the fitted servos (Nov 12-19 fit) the preview turned away a scene the real arm
    # had placed that day (24.3 fwd 8.6 right: fitted 0/3, ideal 3/3). Replays (failure_loop/replay.py) keep fitted.
    parser.add_argument("--sim-servo", choices=("fitted", "ideal"), default="ideal",
                        help="sim arm (preview, --sim, --dry-run): ideal = MuJoCo's servos, which reach each target "
                             "within a step; fitted = its servos lag and sag like the real ones (servo_fit.json, "
                             "failure_loop/fit_servo.py; fitted at --p-gain 16 and the default torque; refit it first)")
    args = parser.parse_args()
    if args.yolo:                     # the YOLO keypoint vial (yolo_vial.py) wherever the colour detector ran
        import yolo_vial
        vision.detect_vial = yolo_vial.detect
    global LIVE_DIR
    if args.live:
        LIVE_DIR = args.live
        os.makedirs(LIVE_DIR, exist_ok=True)
    if args.mount_cal:
        return cmd_mount_cal(args)
    if args.marker_check:
        return cmd_marker_check(args)
    if args.vial_check:
        return cmd_vial_check(args)
    if args.teach:
        if not args.port:
            parser.error("--teach needs --port")
        return cmd_teach(args)
    if args.wrist_only and args.dry_run:
        parser.error("--wrist-only moves the arm to scan: no --dry-run (each real run still previews its scene in sim first)")
    if args.taught and not args.sim and not os.path.exists(TAUGHT_JSON):
        parser.error("--taught takes the slot from the taught pose: run --teach first")
    if args.wrist_only and not args.sim:
        args.vial_look = True               # the scan finds the vial roughly; the look reads its cap markers
    if args.continuous and args.gripper_check:
        parser.error("--continuous replaces --gripper-check's stops: give one of them")
    if (args.gripper_check or args.continuous) and (args.sim or args.dry_run or args.wrist_only or args.vial_look
                                                    or args.rack_look or args.taught):
        parser.error("--gripper-check / --continuous measure against the wall camera's vial and rack on the real arm: no --sim / "
                     "--dry-run / --wrist-only / --vial-look / --rack-look / --taught")
    if args.camera_from_arm and (args.sim or args.dry_run or args.wrist_only):
        parser.error("--camera-from-arm moves the real arm in front of the wall camera: no --sim / --dry-run / --wrist-only")
    if args.dry_run and (args.sim or not args.port):
        parser.error("--dry-run reads the real arm: give --port (not --sim)")
    if not args.sim and not args.port:
        parser.error("--port is needed for the real arm (or use --sim)")
    real.SPEED, real.ARM_TORQUE, STEPS = args.speed, args.torque, args.steps
    # the real arm's measured corrections (2026-11-22, 4 placed with these); none in sim (its arm is exact) and none
    # with --gripper-check (2026-11-29): the check measures them; a check that reads no board leaves the aim as is
    if args.tip_dz is None:
        args.tip_dz = [0.0] if args.sim or args.gripper_check or args.continuous else [2.0, -1.0]
    if args.vial_shift is None and not args.sim and not args.gripper_check and not args.continuous:
        args.vial_shift = [-2.0, 1.0]
    servo = load_servo_fit() if args.sim_servo == "fitted" else None
    if args.sim_servo == "fitted" and servo is None:
        print("no servo_fit.json (failure_loop/fit_servo.py): the sim arm uses MuJoCo's servos")
        args.sim_servo = "ideal"
    policy = None if args.policy == "expert" else load_policy(os.path.join(HERE, args.policy))
    # -sim / -dry-sim folders are sim results (gitignored), never mixed up with real trials for fail2sim
    out = os.path.join(HERE, "real_runs", time.strftime("%Y%m%d-%H%M%S")
                       + ("-sim" if args.sim else "-dry-sim" if args.dry_run else ""))
    os.makedirs(out)
    trials = open(os.path.join(out, "trials.csv"), "w", newline="")
    # one row per attempt: the scene (all from the camera on the real arm) + the outcome. failure_loop/fail2sim.py reads
    # this. Since 2026-11-21 every attempt gets a row, skipped and guard-stopped ones too, and the columns after "note"
    # say how it ended and what the sim preview predicted (failure_loop/relabel.py adds the same columns to old logs).
    header = ["episode", "slot", "vial_fwd_cm", "vial_left_cm", "cap_deg", "rack_fwd_cm", "rack_left_cm", "rack_deg",
              "cap_to_slot_cm", "label", "success", "note",
              "run_type", "ended", "reason", "sim_preview", "preview_label", "preview_flags", "grasp_hold_steps",
              "steps_run", "label_version", "options", "session_id",
              # --gripper-check (2026-11-25): which checks read the wrist board (grasp / release), how far the aim
              # ended up from the camera's vial / slot (cm; the hand corrections when none was read) and the tip
              # heights it set. The aim shift includes the move onto the rack marker's height, so it can differ from
              # the "vial moved ..." the check prints (that one is measured after that move)
              "check_read", "check_vial_fwd_cm", "check_vial_left_cm", "check_slot_fwd_cm", "check_slot_left_cm",
              "check_dz_mat_cm", "check_dz_rack_cm",
              # which vial (--vial-id), and how the wall camera found it: the cap cue it used (blue cap / cap markers /
              # dark squares) and its blob's size (mm). 2026-11-25: a marked vial (white marker strip on the cap) missed
              # two grasps at the cap end; the centre's CAP_SHIFT was measured on the blue-cap vial. Pictures:
              # epNNN_scene.jpg (the wall frame the vial and rack came from), epNNN_vial_map.jpg (the detector's map)
              "vial_id", "vial_cue", "vial_blob_length_mm", "vial_blob_width_mm",
              # --camera-from-arm (2026-11-29): markers / rms of the camera solved from the gripper boards, and how far
              # it is from camera.json (the corner-drag's pose)
              "cam_from_arm", "cam_vs_json_cm", "cam_vs_json_deg",
              # --continuous: what its reads gave (these were set but had no column: DictWriter refused the row)
              "continuous_plane", "continuous_reads", "continuous_offset_cm",
              # 2026-12-02: the scene list's id (failure_loop/scene_list.py; "eval-..." rows never feed training), the
              # wall camera's own verdict after the release (placed / not placed / no reading: cap_to_slot_cm against
              # vision.PLACED_TOL), and who set the label: "camera" (Enter kept its guess), "operator" (typed y / n)
              "scene_id", "camera_guess", "label_source",
              # --retry (2026-12-02): the episode this attempt retries (the vial left where the first try put it)
              "retry_of",
              # --policy expert (2026-12-07): the stall at each grasp (mm, the tip's reading above its target vs at the
              # top of the descent; sim: free ~+10, a jaw on the vial +19-25) and the retries it made; the step-by-step
              # trace and phases are in epNNN_expert.json (the preview's too)
              "expert_stall_mm", "expert_retries"]
    extra_cols = {}                            # this attempt's --gripper-check and vial-detection columns
    expert_info = {}                           # --policy expert: this attempt's preview and run (epNNN_expert.json)
    writer = csv.DictWriter(trials, fieldnames=header)
    writer.writeheader()
    # attempt: a real try that counts; test: a short watched run (--stop-after); sim / dry run: no real arm moved
    run_type = "test" if args.stop_after else "dry run" if args.dry_run else "sim" if args.sim else "attempt"
    options = ";".join(f"{name}={value}" for name, value in (
        ("policy", args.policy), ("steps", STEPS), ("speed", args.speed), ("p_gain", args.p_gain),
        ("max_delta", args.max_delta), ("torque", args.torque), ("taught", args.taught), ("vial_look", args.vial_look),
        ("wrist_vial", args.wrist_vial), ("tip_dz", args.tip_dz), ("rack", args.rack), ("cap", args.cap),
        ("pause_release", args.pause_release), ("stop_after", args.stop_after), ("sim_servo", args.sim_servo),
        ("gripper_check", args.gripper_check), ("intrinsics", args.intrinsics), ("vial_shift", args.vial_shift),
        ("wrist_only", args.wrist_only), ("rack_look", args.rack_look), ("slot", args.slot),
        ("camera_from_arm", args.camera_from_arm), ("expert_retry", args.expert_retry)))
    vial_id = args.vial_id or ("sim" if args.sim else "unrecorded")
    if vial_id == "unrecorded":
        print("no --vial-id: trials.csv will say 'unrecorded' (give e.g. --vial-id plain or --vial-id marked)")

    def write_row(ep, ended, reason="", vial=None, corner=None, yaw=None, slot=None, log=None, placed=False,
                  dist=np.nan, note="", preview=None):
        """One trials.csv row; scene fields stay empty when the attempt ended before they were known. Returns the
        label: label() of the step log for a run that finished, else the `ended` word ("skipped", "guard stop", ...):
        a run cut off at step 60 has not "missed" a grasp it never reached."""
        row = {key: "" for key in header}
        row.update(episode=ep, success=int(placed), note=note, run_type=run_type, ended=ended, reason=reason,
                   cap_to_slot_cm=f"{100 * dist:.1f}", label_version=LABEL_VERSION, options=options,
                   session_id=args.session, slot="" if slot is None else slot, vial_id=vial_id,
                   scene_id=args.scene_id or "")
        if vial is not None:                   # PAN_XY: the shoulder-pan axis, so cm forward / left of the arm's base
            vial_fwd, vial_left = 100 * (vial[0][:2] - real.PAN_XY)
            row.update(vial_fwd_cm=f"{vial_fwd:.1f}", vial_left_cm=f"{vial_left:.1f}",
                       cap_deg=f"{np.degrees(np.arctan2(vial[1][1], vial[1][0])):.0f}")   # cap direction (deg)
        if corner is not None:
            rack_fwd, rack_left = 100 * (corner - real.PAN_XY)
            row.update(rack_fwd_cm=f"{rack_fwd:.1f}", rack_left_cm=f"{rack_left:.1f}", rack_deg=f"{np.degrees(yaw):.1f}")
        if preview is not None:
            row.update(sim_preview=preview["result"], preview_label=preview["label"],
                       preview_flags=";".join(preview["flags"]))
        row.update(extra_cols)
        row["label"] = ended
        if log is not None and len(log["q"]):
            row.update(grasp_hold_steps=grasp_hold_steps(log), steps_run=len(log["q"]))
            if ended == "completed":
                row["label"] = label(log, placed)
        writer.writerow(row)
        trials.flush()                         # write each row now, so a crash keeps the finished trials
        return row["label"]

    # cam_state: filled by real.vial_from_args: the open camera (cap), its calibration (cam), the last frame
    sim_arm = args.sim or args.dry_run                     # the commands go to a MuJoCo arm
    real_arm = None if args.sim else real.RealArm(args.port, args.id, p_gain=args.p_gain)   # --dry-run: connected, read, never written
    cam_state, results, arm, cam_pose_cols = {}, [], real_arm, {}
    firsts, retry_next = 0, None                         # --retry: first tries done; the episode a retry is for
    tries = []                                           # (retry_of or None, placed) per finished real attempt
    try:
        for ep in itertools.count():
            # --episodes counts first tries; a confirmed retry (--retry) runs on top of them
            this_retry, retry_next = retry_next, None
            if this_retry is None:
                if firsts >= args.episodes:
                    break
                firsts += 1
            vial = corner = yaw = slot = preview = None   # what this attempt's row can say if it ends early
            aim = None                                    # --gripper-check: (vial, slot top) the policy is given
            wall_cam = None                               # --continuous: the 720p camera model (continuous_aim)
            extra_cols.clear()
            expert_info.clear()
            extra_cols["retry_of"] = "" if this_retry is None else this_retry
            if args.sim:
                arm = real.Audit(PlaceSimArm(seed=20_000 + ep, servo=servo), args.id, args.max_delta)   # validation scenes
                slot, vial = arm.env.slot, real.lift.vial_pose(arm.m, arm.d)   # sim: true pose, no camera
                if args.wrist_only:                 # sim: the scan on rendered wrist frames instead of the true pose
                    truth, vial = vial, scan_mat(arm, lambda arm=arm: sim_wrist_frame(arm), SIM_WRIST_K)[0]
                    if vial is None:
                        print("scan: no vial found; skipping")
                        write_row(ep, "skipped", "wrist scan found no vial", slot=slot)
                        continue
                    print(f"  scan vs true: {100 * np.linalg.norm(vial[0][:2] - truth[0][:2]):.1f} cm, "
                          f"axis {'ok' if vial[1][:2] @ truth[1][:2] > 0.9 else 'WRONG'}")
                corner, yaw = rack_pose(arm.m, arm.d)
                top = np.array([*slot_xy(arm.d, slot), RACK_TOP])
                real.move(arm, [*real.HOME[:5], 0.0], 1.0)
            else:
                if not args.dry_run:
                    real.to_park(arm)
                live("phase.txt", f"episode {ep}: place the vial (and rack), hands clear, then Enter")
                _LOOKS.clear()
                if this_retry is not None:
                    cool_down(arm)
                input((f"\nEpisode {ep}: RETRY of episode {this_retry}: leave the vial where it lies, hands clear, then "
                       "press Enter " if this_retry is not None else
                       f"\nEpisode {ep}: put the vial and rack on the mat, hands clear, then press Enter ")
                      + ("(the arm shows its gripper to the wall camera, high above the mat, then parks and the camera looks). "
                         if args.camera_from_arm and "pose" not in cam_state else "(the wall camera looks; the arm stays still). "))
                live("phase.txt", f"episode {ep}: finding the vial and rack")
                if args.wrist_only:                 # no wall camera: the wrist scans the mat for the vial and the rack
                    if "wrist" not in cam_state:
                        cam_state["wrist"] = vision.open_camera(args.wrist, *WRIST_SIZE)
                    vial, rack = scan_mat(arm, lambda: vision.grab(cam_state["wrist"]),
                                          save=os.path.join(out, f"ep{ep:03d}_scan"))
                    if vial is None:
                        print("scan: no vial found; skipping")
                        write_row(ep, "skipped", "wrist scan found no vial")
                        continue
                    slot = args.slot
                    if args.taught:                 # the taught slot (rack fixed where it was taught)
                        top0, yaw = taught_top(real.load_cal())[0], 0.0
                    elif rack is None:
                        print(f"scan: rack marker {RACK_MARKER_ID} not seen; skipping")
                        write_row(ep, "skipped", "wrist scan did not see the rack marker", vial, slot=slot)
                        continue
                    else:
                        top0, yaw = look_at_rack(arm, rack, cam_state)
                    corner = top0[:2] - vision.rack_slot(np.zeros(2), yaw, 0)
                    top = np.array([*vision.rack_slot(corner, yaw, slot), RACK_TOP])
                else:
                    if "pose" in cam_state:                  # solved or loaded earlier this run: keep it
                        pass
                    elif args.camera_from_arm:               # once per run, saved for later runs
                        cam_pose_cols = camera_from_arm(arm, cam_state, args.camera, args.intrinsics,
                                                          os.path.join(out, f"ep{ep:03d}_cam_from_arm.jpg"))
                    elif args.gripper_check or args.continuous:
                        cam_pose_cols = saved_pose(cam_state, args.camera)
                    extra_cols.update(cam_pose_cols)
                    vial = real.vial_from_args(argparse.Namespace(vial=None, camera=args.camera), arm, cam_state)
                    # what the wall camera saw, kept with the attempt (found or not): the frame, the detector's map
                    vision.cv2.imwrite(os.path.join(out, f"ep{ep:03d}_scene.jpg"), cam_state["frame"])
                    info = cam_state.get("vial_info")
                    if info:
                        vision.cv2.imwrite(os.path.join(out, f"ep{ep:03d}_vial_map.jpg"), info["debug"])
                        extra_cols.update(vial_cue=info["cue"], vial_blob_length_mm=f"{info['length_mm']:.0f}",
                                          vial_blob_width_mm=f"{info['width_mm']:.0f}")
                if args.cap is not None and vial is not None:   # the camera may flip the cap end (marker strip hides the blue)
                    old = vial[1]
                    vial = (vial[0], np.array([np.cos(np.radians(args.cap)), np.sin(np.radians(args.cap)), 0.0]))
                    if old @ vial[1] < 0:           # the camera took the other end for the cap: its centre shifted the other way
                        vial = (vial[0] - 2 * vision.CAP_SHIFT * vial[1], vial[1])   # detect_vial: centre - CAP_SHIFT * axis
                if args.vial_mat:                   # a hand-measured vial: score both cameras against it, no run
                    compare_cameras(arm, vial, args, cam_state)
                    continue
                if vial is None:
                    print("no vial found; skipping")
                    write_row(ep, "skipped", "no vial found")
                    continue
                if not args.wrist_only:             # the wall camera's rack (and the taught shift)
                    slot = args.slot
                    rack = vision.detect_rack(cam_state["frame"], cam_state["cam"])   # same frame the vial came from
                    if rack is None:
                        print("no rack found; skipping")
                        write_row(ep, "skipped", "no rack found", vial, slot=slot)
                        continue
                    corner, yaw, _ = rack
                    if args.rack:                       # 2026-10-27: camera and arm disagreed ~2.6 cm on the corner
                        corner = np.array(args.rack) / 100 + real.PAN_XY
                    top = np.array([*vision.rack_slot(corner, yaw, slot), RACK_TOP])   # the target slot's top centre
                    if "cam" in cam_state:          # --live: the wall camera's finds, before the arm moves
                        _WALL.update(cam=cam_state["cam"], vial=vial, slot=slot,
                                     slots=[vision.rack_slot(corner, yaw, k) for k in range(4)])
                        live_wall(cam_state["frame"])
                    if args.rack_look and not args.dry_run:   # the wrist reads the rack marker (over slot 3) up close
                        if "wrist" not in cam_state:
                            cam_state["wrist"] = vision.open_camera(args.wrist, *WRIST_SIZE)
                        guess = (np.array([*vision.rack_slot(corner, yaw, 0), RACK_TOP]), yaw,
                                 np.array([*vision.rack_slot(corner, yaw, 3), RACK_TOP]))
                        top0, yaw = look_at_rack(arm, guess, cam_state)
                        corner = top0[:2] - vision.rack_slot(np.zeros(2), yaw, 0)
                        top = np.array([*vision.rack_slot(corner, yaw, slot), RACK_TOP])
                    elif args.taught:
                        camera_top = top
                        top = taught_top(real.load_cal())[0]
                        print(f"taught slot: {100 * (top - camera_top).round(3)} cm from the camera's slot {slot} (x, y, z)")
                        corner = corner + (top - camera_top)[:2]   # the rack where the arm says it is (the dry run's sim rack)
                        # the same camera-vs-arm shift, measured at the rack, applied to the vial (2026-11-18: the first
                        # taught run reached ~3 cm left of the vial, as the camera's slot was 2.3 cm left of the taught one)
                        vial = (vial[0] + np.r_[(top - camera_top)[:2], 0], vial[1])
                if args.vial_look and not args.dry_run:
                    looked = look_at_vial(arm, vial, cam_state, args.wrist)
                    if looked is None:
                        write_row(ep, "skipped", "vial look gave no usable reading", vial, corner, yaw, slot)
                        continue
                    vial = looked
                if args.vial_shift and not args.gripper_check:   # hand-measured grasp miss (cm, the arm's frame): aim there instead
                    vial = (vial[0] + np.r_[np.array(args.vial_shift) / 100, 0], vial[1])
                # PAN_XY: the shoulder-pan axis, so these read as cm forward / left of the arm's base
                rack_fwd, rack_left = 100 * (corner - real.PAN_XY)
                print(f"episode {ep}: {real.describe(*vial)}; rack corner {rack_fwd:.1f} fwd {rack_left:.1f} left, "
                      f"turned {np.degrees(yaw):.0f} deg; slot {slot}")
                if "cam" in cam_state and "frame" in cam_state:   # --live: what the run will use, on the wall frame
                    _WALL.update(cam=cam_state["cam"], vial=vial, slot=slot,
                                 slots=[vision.rack_slot(corner, yaw, k) for k in range(4)])
                    live_wall(cam_state["frame"])
                # the camera's scene, rebuilt in sim, the arm where the real one is
                scene_sim = lambda: PlaceSimArm(20_000 + ep, {
                    "vial_pos": np.array([*vial[0][:2], scene.MAT_TOP + 0.02]),
                    "vial_quat": lying_quat(np.arctan2(vial[1][1], vial[1][0])),
                    "rack_pos": corner, "rack_yaw": yaw, "slot": slot}, servo=servo)
                if args.dry_run:
                    sim = scene_sim()
                    real.start_at(sim, real.dry_run_start(real_arm, args.id))
                    arm = real.Audit(sim, args.id, args.max_delta)
                else:                               # preview: this exact scene in sim first (2026-11-18: a real run
                    sim = scene_sim()               # went to a far vial the earlier dry run hadn't checked)
                    real.start_at(sim, real_arm.read())
                    preview_arm = real.Audit(sim, args.id, args.max_delta)
                    real.swing(preview_arm, [*real.HOME[:5], 0.0])
                    live("phase.txt", "sim preview of this scene")
                    preview_run, preview_policy, preview_expert = policy_for_run(policy, preview_arm, sim.env,
                                                                                 args.expert_retry)
                    _PREVIEW.clear()
                    _PREVIEW["sim"] = sim
                    plan = run_place(preview_run, preview_policy, vial, top, args.max_delta, False)   # also --gripper-check's hovers
                    expert_info["preview"] = expert_summary(preview_expert)
                    LIVE_LOG.clear()                # the preview's log is not a real episode's
                    # kept beside the real episode: the two can be compared step by step (where the real arm left
                    # the sim's path), and the preview's outcome sorts a real failure into policy weakness / sim gap
                    np.savez(os.path.join(out, f"ep{ep:03d}_preview.npz"), **plan)
                    # servo range: the folded rest pose sits ~1 deg past the elbow's end and is clipped on the arm
                    flagged = [k for k, v in preview_arm.bad.items() if v and k != "servo range"]
                    past_stop = np.degrees(plan["target"][:, 2] - REAL_ELBOW_STOP) if len(plan["target"]) else [0]
                    if (np.asarray(past_stop) > 0).sum() >= 10:   # the real elbow can't follow (2026-12-07)
                        flagged.append(f"elbow {np.max(past_stop):.0f} deg past the real arm's stop")
                    # 2026-12-07: policy-C-r2 twice went down beside the rack for vials 24.8-25.2 cm out (its approach
                    # swings ~9 cm past the vial); its real places were all 19-23.7 cm out
                    vial_fwd = 100 * (vial[0][0] - real.PAN_XY[0])
                    if vial_fwd > VIAL_FWD_MAX:
                        flagged.append(f"vial {vial_fwd:.1f} cm out, past {VIAL_FWD_MAX:.0f}: move it nearer the robot")
                    sim_placed = is_placed(sim.m, sim.d, slot, sim.env.slot0)
                    ok = sim_placed and not flagged
                    preview = {"result": "placed" if ok else "fails", "label": label(plan, sim_placed),
                               "flags": flagged}
                    live_preview("SIM PREVIEW: PLACED" if ok else "SIM PREVIEW FAILS: " + (", ".join(flagged) or "not placed"),
                                 (0, 220, 0) if ok else (0, 0, 255))
                    _PREVIEW.clear()
                    print(f"  sim preview of this scene: {'placed' if ok else 'FAILS'}"
                          f"{' (audit: ' + ', '.join(flagged) + ')' if flagged else ''}")
                    if not ok and input("  The sim preview failed for this scene. Press Enter to skip it (then move the vial), or type run + Enter to drive the real arm anyway: ") != "run":
                        # logged anyway: a scene the sim predicts to fail is information too (and it keeps the counts honest)
                        write_row(ep, "skipped", "sim preview fails; not run on the arm", vial, corner, yaw, slot,
                                  preview=preview)
                        continue
                    # last look before the real arm moves: what was found, as pictures (--live) and numbers (above)
                    live_looks()
                    if "cam" in _WALL:
                        live_wall(cam_state["frame"])
                    live("phase.txt", "check what was found, then Enter to run (s + Enter skips)")
                    real.termios.tcflush(sys.stdin, real.termios.TCIFLUSH)
                    if input("  Check the pictures (wall: vial magenta, target slot green; wrist: the looks, markers "
                             "outlined). Press Enter to start the real run (the arm grabs the vial), or s + Enter to skip: "
                             ).strip().lower() == "s":
                        write_row(ep, "skipped", "skipped by the operator after the preview", vial, corner, yaw, slot,
                                  preview=preview)
                        continue
                    if args.gripper_check:
                        # the policy is aimed where the arm believes the vial and slot are; vial / top stay the
                        # camera's: the scene in the log (fail2sim rebuilds it) and the slot the camera judges against
                        # (2026-11-25: judged against the shifted slot, a vial standing in it read "3.9 cm off")
                        aim_vial, aim_top, tip_dz, read = check_episode(arm, plan, vial, top, args, cam_state, out, ep)
                        aim = (aim_vial, aim_top)
                        # what the check changed (cm; with no board read it is the hand correction): failure data
                        extra_cols["check_read"] = ";".join(read)
                        for name, before, after in (("vial", vial[0], aim_vial[0]), ("slot", top, aim_top)):
                            fwd, left = 100 * (after[:2] - before[:2])
                            extra_cols.update({f"check_{name}_fwd_cm": f"{fwd:.1f}",
                                               f"check_{name}_left_cm": f"{left:.1f}"})
                        extra_cols.update(check_dz_mat_cm=f"{100 * tip_dz[0]:.1f}",
                                          check_dz_rack_cm=f"{100 * tip_dz[1]:.1f}")
                    if args.continuous:     # arm parked: the rack marker's plane for the vial / slot, the 720p model
                        aim, wall_cam = continuous_aim(arm, cam_state, vial, top, args.intrinsics)
                        extra_cols["continuous_plane"] = "rack marker" if aim else "not seen (camera pose only)"
                real.swing(arm, [*real.HOME[:5], 0.0])   # from PARK: raised, clear of the rack
            wall_tip = None
            if wall_cam is not None:     # --continuous: the wall camera at 720p, read for the wrist board on every frame (and recorded)
                cam_state["cap"].set(vision.cv2.CAP_PROP_FRAME_WIDTH, CHECK_RES[0])
                cam_state["cap"].set(vision.cv2.CAP_PROP_FRAME_HEIGHT, CHECK_RES[1])
                wall_tip = WallTip(cam_state["cap"], os.path.join(out, f"ep{ep:03d}.mp4"), wall_cam)
            rec = (real.Recorder(cam_state["cap"], os.path.join(out, f"ep{ep:03d}.mp4"))
                   if "cap" in cam_state and not args.dry_run and not wall_tip else None)
            if not sim_arm and args.wrist >= 0 and "wrist" not in cam_state:
                cam_state["wrist"] = vision.open_camera(args.wrist, *WRIST_SIZE)
            wrist_rec = (WristRecorder(cam_state["wrist"], os.path.join(out, f"ep{ep:03d}_wrist.mp4"))
                         if not sim_arm and args.wrist >= 0 else None)
            if rec and LIVE_DIR is not None:
                threading.Thread(target=live_frames, args=(rec,), daemon=True).start()
            live("phase.txt", f"episode {ep}: running the policy")
            snap = None
            if rec:                                 # at the pause: the held tube as the camera sees it (the recorder's
                snap = lambda step, ep=ep: rec.frames and vision.cv2.imwrite(   # latest frame: one reader per camera)
                    os.path.join(out, f"ep{ep:03d}_pause_step{step}.jpg"), rec.frames[-1])
            if not args.gripper_check:
                tip_dz = args.tip_dz[0] / 100 if len(args.tip_dz) == 1 else np.array(args.tip_dz[:2]) / 100
            aim_vial, aim_top = aim if aim else (vial, top)
            # --policy expert: on the scene as found (sim / dry run: the sim arm's own; real: rebuilt fresh, as the
            # preview's sim may have moved the rack)
            run_arm, run_policy, run_expert = policy_for_run(policy, arm, arm.env if sim_arm else scene_sim().env,
                                                             args.expert_retry)

            def note_expert():
                """--policy expert: its stalls in this attempt's row, everything in epNNN_expert.json."""
                expert_info["run"] = expert_summary(run_expert)
                if run_expert is None:
                    return
                stalls = expert_info["run"]["stalls_mm"]
                extra_cols.update(expert_stall_mm=";".join("" if s is None else f"{s:.1f}" for s in stalls),
                                  expert_retries=run_expert.unsticks)
                with open(os.path.join(out, f"ep{ep:03d}_expert.json"), "w") as f:
                    json.dump(expert_info, f)
                print(f"  expert: stall at the grasp {stalls} mm (sim: free ~+10, jaw on the vial +19-25; "
                      f"retries {run_expert.unsticks} of {run_expert.max_unsticks} allowed)")
            try:
                log = run_place(run_arm, run_policy, aim_vial, aim_top, args.max_delta, not sim_arm, tip_dz,
                                args.pause_release, snap, args.stop_after, wrist_rec if args.wrist_vial else None,
                                wall_tip)
                note_expert()
            except (real.ServoStop, Exception) as err:   # ServoStop is a SystemExit, not an Exception
                # the attempt still gets its row (the step log is saved as epNNN_partial.npz below), then the
                # error goes on as before: after a guard stop the arm is not moved again
                ended = "guard stop" if isinstance(err, real.ServoStop) else "crashed"
                try:
                    note_expert()
                except Exception as note_err:                # never hide the run's own error
                    print(f"  expert log not saved: {note_err}")
                partial = {key: np.array(value) for key, value in LIVE_LOG.items()}
                write_row(ep, ended, STOP["reason"] or str(err).strip() or type(err).__name__, vial, corner, yaw,
                          slot, partial, preview=preview)
                for recorder in (rec, wrist_rec, wall_tip):   # keep the failure's videos (they are written on close)
                    if recorder:
                        try:
                            recorder.close()
                        except Exception as video_err:        # never hide the run's own error
                            print(f"  video not saved: {video_err}")
                raise
            np.savez(os.path.join(out, f"ep{ep:03d}.npz"), **log)      # saved before the arm moves again
            LIVE_LOG.clear()        # saved: else a later skipped episode's crash save copies it as its epNNN_partial
            if not sim_arm and len(log["q"]) < STEPS:   # stopped early (--stop-after, Ctrl-C, missed grasp): wait for a person
                real.termios.tcflush(sys.stdin, real.termios.TCIFLUSH)
                input("The arm stopped and holds still. Hands clear, then press Enter: it swings back to park. ")
            if rec:
                rec.close()
            if wrist_rec:
                wrist_rec.close()
            if wall_tip:
                wall_tip.close()
                cam_state["cap"].set(vision.cv2.CAP_PROP_FRAME_WIDTH, 640)    # back to camera.json's size
                cam_state["cap"].set(vision.cv2.CAP_PROP_FRAME_HEIGHT, 480)
                fix = wall_tip.fix
                print(f"  continuous check: {wall_tip.moving} frames skipped (arm moving); board read in "
                      f"{fix.reads}/{fix.frames} still frames, last offset "
                      f"{100 * fix.offset.round(3)} cm")
                extra_cols.update(continuous_reads=f"{fix.reads}/{fix.frames}",
                                  continuous_offset_cm=";".join(f"{100 * v:.1f}" for v in fix.offset))
            if sim_arm:                              # sim: the env's own success test
                placed, note, dist = is_placed(arm.m, arm.d, slot, arm.env.slot0), "", np.nan
                extra_cols.update(camera_guess="", label_source="sim")
                real.to_park(arm)                    # audit the way back too, as a real run ends
                print(arm.report())
            else:                                    # real: swing aside, then the camera judges; a person confirms
                real.to_park(arm)
                dist = (vision.detect_placed(vision.grab(cam_state["cap"]), cam_state["cam"], top[:2])[0]
                        if "cap" in cam_state else None)                    # --wrist-only: no wall camera to judge
                guess = dist is not None and dist < vision.PLACED_TOL
                seen = "no standing vial seen" if dist is None else f"cap {100 * dist:.1f} cm from the slot"
                real.termios.tcflush(sys.stdin, real.termios.TCIFLUSH)
                answer = input(f"Is the vial standing in the slot? Press y or n (Enter keeps the camera's guess: "
                               f"{'yes' if guess else 'no'}, {seen}) ")
                placed = answer.strip().lower().startswith("y") if answer.strip() else guess   # Enter keeps the guess
                # failure detection's own record: the camera's verdict, and whether a person overrode it
                extra_cols.update(camera_guess="no reading" if dist is None else "placed" if guess else "not placed",
                                  label_source="operator" if answer.strip() else "camera")
                note = input("Type a note on what went wrong, or press Enter to skip: ").strip()
                dist = np.nan if dist is None else dist
            live("phase.txt", f"episode {ep}: done")
            # a Ctrl+C stop is the operator's call and --stop-after a watched test, not the policy's outcome; the
            # one-try stop after a missed grasp is a finished run (failure_loop/relabel.py marks old logs the same way)
            ended = ("operator stop" if STOP["reason"].startswith("operator")
                     else "stopped early" if STOP["reason"].startswith("stop-after") else "completed")
            what = write_row(ep, ended, STOP["reason"], vial, corner, yaw, slot, log, placed, dist, note, preview)
            print(f"  {what}")
            results.append(placed)
            tries.append((this_retry, placed))
            # --retry (recovery): a first try that missed the grasp or dropped the vial gets one more go from where the
            # vial lies, if a person says so. A vial on the rack or against it is not retried (the policy only learned
            # to pick a vial lying on the mat): the person answers n and resets it by hand
            if (args.retry and not sim_arm and this_retry is None and ended == "completed"
                    and what in ("missed grasp", "dropped")):
                real.termios.tcflush(sys.stdin, real.termios.TCIFLUSH)
                if input(f"  Recovery: retry episode {ep} from where the vial lies now? Only if it lies flat on the mat, "
                         "clear of the rack. Enter = retry, n = no: ").strip().lower() != "n":
                    retry_next = ep
            print(f"  {'placed' if placed else 'failed'} ({len(log['q'])} steps, loop dt mean {1000 * log['dt'].mean():.1f} ms)")
    finally:
        if LIVE_LOG.get("q") and not os.path.exists(os.path.join(out, f"ep{ep:03d}.npz")) and not sim_arm:
            np.savez(os.path.join(out, f"ep{ep:03d}_partial.npz"), **LIVE_LOG)   # died mid-episode: keep what ran
            print(f"partial log saved: ep{ep:03d}_partial.npz ({len(LIVE_LOG['q'])} steps)")
        if real_arm is not None:
            # after a servo-guard stop, don't move the arm again; a dry run never moved it
            if not args.dry_run and not isinstance(sys.exc_info()[1], real.ServoStop):
                real.to_park(real_arm)
            real_arm.close()                # asks you to support the arm, then switches the motors off
    print(f"\n{sum(results)}/{len(results)} placed -> {out}")
    if args.retry and tries:
        first = [placed for retry_of, placed in tries if retry_of is None]
        retried = [placed for retry_of, placed in tries if retry_of is not None]
        print(f"recovery: {sum(first)}/{len(first)} placed on the first try; {len(retried)} retries, {sum(retried)} placed; "
              f"{sum(first) + sum(retried)}/{len(first)} placed with recovery")


if __name__ == "__main__":
    main()
