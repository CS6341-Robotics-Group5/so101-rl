"""Run the lift-v1 policy on the real SO-101, or on a MuJoCo stand-in. Plain script (not written by a notebook).

  uv run python real.py run --sim --episodes 20            # the whole pipeline against MuJoCo, no hardware
  uv run python real.py run --sim --camera sim             # ... vial found in the rendered C920 image
  uv run python real.py zero --port PORT                   # arm held in the sim's zero pose -> joint offsets
  uv run python real.py touch --port PORT                  # touch 6 marked spots -> offsets refined to ~1 cm
  uv run mjpython real.py mirror --port PORT               # move the limp arm by hand; the sim copy follows
  uv run python real.py run --sim --vial 20 -6 30          # shadow: a sim arm lifts a vial at a real, measured pose
  uv run python real.py run --sim --camera 0               # shadow, vial pose from the real C920
  uv run python real.py run --port PORT --vial 20 -6 30    # real arm, vial measured by hand
  uv run python real.py run --port PORT --camera 0         # real arm, vial found by the C920

--vial FWD LEFT YAW: vial centre in cm forward of / left of the centre of the rotating base (shoulder-pan axis), and
the direction its cap points in degrees (0 = away from the robot, 90 = to the robot's left). Sim frame: origin at the
robot base, x forward, y left, z up (m); the base axis is PAN_XY = 3.9 cm in front of it.

Every episode: arm to PARK (swung aside, so the camera sees the mat) -> find the vial -> swing to HOME -> 450 policy
steps at 60 Hz (7.5 s, as in training) -> hold -> open the jaw. Logs go to real_runs/<time>/.

How this fits: camera (vision.py) -> vial pose -> VialTracker (tracked.py) -> policy observation -> joint targets ->
LeRobot -> servos. This file is the glue. The policy is a small neural network trained with PPO (a reinforcement-
learning method) in MuJoCo (a physics simulator); it never sees images, only 30 numbers per step. Key ideas:
- Reproduce the training observation exactly: same units (sim radians), same frame, same 60 Hz step, same input
  normalisation (VecNormalize). Any mismatch is part of the sim-to-real gap (sim and real behaving differently).
- Joint calibration: LeRobot reports degrees around the middle of each joint's swept range; the sim measures radians
  from its own zero pose. real_cal.json holds a per-joint sign and offset that map one onto the other.
- Forward kinematics (joint angles -> tip pose) through the MuJoCo model gives the tip position, the floor check and
  the self-collision guard without any extra sensors.
- Timing: the policy outputs small target changes per step, so running the loop slower or faster than 60 Hz changes
  how fast the arm moves compared with training. Every loop sleeps out the rest of its 1/60 s.
SimArm and RealArm share one interface (read / write), so the whole loop can be tested in sim (--sim) first.
"""
import argparse
import csv
import json
import os
import sys
import termios
import threading
import time

import mujoco
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from so101 import lift, render, sampler, scene
from so101.env import ARM, MAX_DELTA, SUBSTEPS
from so101.lift import PAN_XY, LiftEnv
from tracked import REAL_HOLD_Q, TICK, VialTracker

HERE = os.path.dirname(os.path.abspath(__file__))
CAL_JSON = os.path.join(HERE, "real_cal.json")
DT = SUBSTEPS / 240                    # one policy step: 1/60 s (sim physics runs at 240 Hz, SUBSTEPS per action)
STEPS = 450                            # 7.5 s, as in training
HOME = sampler.HOME                    # training starts within 0.1 rad of this
PARK = np.array([-1.5, *HOME[1:]])     # HOME swung 86 deg to the side: tip 12 cm up, the camera sees the whole mat
LEAD = 0.35                            # an arm-joint target may lead the measured angle by at most this (rad)
# (Position servos push harder the further the target is from where they are; a capped lead caps the force.)
GRIP_OPEN = 0.8                        # jaw angle used to let go (as in the scripted grasp)
MODEL = mujoco.MjModel.from_xml_path(scene.SCENE_XML)
LO, HI = MODEL.actuator_ctrlrange.T.copy()   # per-joint target limits from the sim model (rad)
# Self-collision guard. lift-v1 learned to lift by folding the arm back until the wrist camera mount pressed on the
# upper arm (sim: 24/30 episodes touch, mostly mount vs upper arm, some gripper vs shoulder). On the real arm that
# snapped the mount off. Targets that bring robot parts within SELF_MARGIN of each other are refused.
# Sim: self-contact 24/30 -> 0/30 episodes, lifted 20/30 -> 19/30.
SELF_MARGIN = 0.02
ROBOT = {MODEL.body(n).id for n in ("base", "shoulder", "upper_arm", "lower_arm", "wrist", "gripper",
                                     "moving_jaw_so101_v1", "camera_mount")}


# ---------- units: LeRobot (degrees; gripper 0-100 % of its range) <-> sim radians ----------

def load_cal():
    """sign / offset turn LeRobot degrees into sim radians: q = sign * radians(deg) + offset (5 arm joints).
    grip_flip: LeRobot's 0 % is the jaw fully open instead of closed."""
    if os.path.exists(CAL_JSON):
        with open(CAL_JSON) as f:
            return json.load(f)
    return {"sign": [1, 1, 1, 1, 1], "offset": [0, 0, 0, 0, 0], "grip_flip": False}


def to_sim(raw, cal):
    # raw: LeRobot readings (5 arm joints in degrees + gripper in %) -> q: sim joint angles (rad), as the policy saw
    q = np.empty(6)
    q[:5] = np.array(cal["sign"]) * np.radians(raw[:5]) + cal["offset"]
    g = raw[5] / 100                        # gripper: % of its range -> the same fraction of the sim jaw's range
    q[5] = LO[5] + (1 - g if cal["grip_flip"] else g) * (HI[5] - LO[5])
    return q


def to_real(q, cal):
    # the exact inverse of to_sim: sim targets (rad) -> what LeRobot's send_action expects (degrees, %)
    raw = np.empty(6)
    raw[:5] = np.degrees((q[:5] - cal["offset"]) / np.array(cal["sign"]))
    g = (q[5] - LO[5]) / (HI[5] - LO[5])
    raw[5] = 100 * (1 - g if cal["grip_flip"] else g)
    return raw


# ---------- arms: read() -> 6 joint angles (sim rad), write(target) ----------

class SimArm:
    """MuJoCo stand-in with the real arm's interface: angles come through a 12-bit encoder, writes advance 1/60 s."""
    realtime = False

    def __init__(self, seed=0, vial=None, video=False):
        self.env = LiftEnv()
        self.env.reset(seed=seed)                  # random vial pose (or set below) + start near HOME
        self.m, self.d = self.env.model, self.env.data
        if vial is not None:
            pos, axis = vial
            yaw = np.arctan2(axis[1], axis[0])
            scene.place_free_body(self.m, self.d, "vial0", [pos[0], pos[1], scene.MAT_TOP + 0.02], lift.lying_quat(yaw))
            mujoco.mj_step(self.m, self.d, nstep=lift.SETTLE)
        self.z0 = lift.vial_low_end(self.m, self.d)
        self.frames, self.renderer = [], mujoco.Renderer(self.m, 480, 640) if video else None

    def read(self):
        # rounded to whole encoder steps, so the sim test sees the same coarse readings as the real servos
        return np.round(self.d.qpos[self.env.qadr] / TICK) * TICK

    def write(self, target):
        # ctrl = position targets for the sim's servos; stepping SUBSTEPS physics steps = 1/60 s of time passing
        self.d.ctrl[:] = target
        mujoco.mj_step(self.m, self.d, nstep=SUBSTEPS)
        if self.renderer and self.d.time * 30 >= len(self.frames):     # 30 fps video from the C920's view
            self.renderer.update_scene(self.d, camera="c920")
            self.frames.append(self.renderer.render())

    def lifted(self):
        """The training success test: grasped, off the mat, lower end >= 5 cm up, moving < 5 cm/s."""
        m, d = self.m, self.d
        speed = np.linalg.norm(d.joint("vial0_free").qvel[:3])
        return bool(lift.is_grasped(m, d) and lift.is_airborne(m, d)
                    and lift.vial_low_end(m, d) - self.z0 >= lift.LIFT_OK and speed < lift.LIFT_STILL)

    def close(self):
        pass


class RealArm:
    """The SO-101 through LeRobot (calibrate it first with lerobot-calibrate, same --id).

    LeRobot (Hugging Face's robot library) talks to the servos over USB serial. Each read/write is a bus round trip
    of a few ms, which is why the 60 Hz loop below measures its own timing."""
    realtime = True                                 # real time passes on its own: the loop must sleep to keep 60 Hz

    def __init__(self, port, robot_id, limp=False):
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        self.robot = SO101Follower(SO101FollowerConfig(port=port, id=robot_id, use_degrees=True,
                                                       disable_torque_on_disconnect=False))
        self.robot.connect(calibrate=False)        # torque on: the arm holds where it is
        if not self.robot.is_calibrated:
            raise SystemExit(f"no LeRobot calibration for id '{robot_id}': run lerobot-calibrate first")
        self.limp = limp
        if limp:                                    # torque off: moved by hand (zero / touch / mirror)
            self.robot.bus.disable_torque()
        elif not os.path.exists(CAL_JSON):          # placeholder offsets would send the arm somewhere wrong
            self.robot.bus.disable_torque()
            self.robot.disconnect()
            raise SystemExit("no real_cal.json yet: run `real.py zero` (and check signs with `mirror`) first")
        self.cal = load_cal()

    def raw(self):
        obs = self.robot.get_observation()
        return np.array([obs[f"{j}.pos"] for j in ARM])

    def read(self):
        return to_sim(self.raw(), self.cal)

    def write(self, target):
        self.robot.send_action({f"{j}.pos": float(v) for j, v in zip(ARM, to_real(target, self.cal))})

    def close(self):
        if not self.limp:                           # motors are holding the arm: it drops when they switch off
            input("Support the arm, then press Enter to switch the motors off. ")
        self.robot.bus.disable_torque()
        self.robot.disconnect()


# ---------- what the policy sees ----------

class Kin:
    """Forward kinematics on a private MjData: joint angles -> tip position and orientation."""

    def __init__(self):
        self.d, self.tip = mujoco.MjData(MODEL), MODEL.site("gripperframe").id

    def __call__(self, q):
        # no physics step: just place the links at these angles and read where the tip site ends up
        self.d.qpos[:6] = q
        mujoco.mj_kinematics(MODEL, self.d)
        return self.d.site_xpos[self.tip].copy(), self.d.site_xmat[self.tip].reshape(3, 3).copy()


class SelfGuard:
    """True when joint angles q would bring two robot parts within SELF_MARGIN (a private model with that margin)."""

    def __init__(self, margin=SELF_MARGIN):
        self.m = mujoco.MjModel.from_xml_path(scene.SCENE_XML)
        # a geom margin makes MuJoCo report "contacts" between shapes up to this far apart: a cheap distance test
        self.m.geom_margin[[g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] in ROBOT]] = margin
        self.d = mujoco.MjData(self.m)

    def __call__(self, q):
        self.d.qpos[:6] = q
        mujoco.mj_fwdPosition(self.m, self.d)       # kinematics + collision detection only, no time step
        b = self.m.geom_bodyid[self.d.contact.geom[:self.d.ncon]]
        return any(x in ROBOT and y in ROBOT for x, y in b)


def load_policy(folder="policy"):
    """obs (30 numbers) -> action (6 numbers in [-1, 1]: target change per joint, scaled by max_delta below)."""
    # The network was trained on normalised inputs ((obs - running mean) / std). Those statistics live in
    # vecnormalize.pkl; without them the network gets numbers on the wrong scale and behaves nonsensically.
    norm = VecNormalize.load(os.path.join(HERE, folder, "vecnormalize.pkl"), DummyVecEnv([LiftEnv]))
    norm.training = False                           # freeze the statistics: don't keep updating them at deployment
    model = PPO.load(os.path.join(HERE, folder, "model.zip"), device="cpu")
    # deterministic=True: take the policy's most likely action instead of sampling (sampling helps only in training)
    return lambda obs: np.clip(model.predict(norm.normalize_obs(obs), deterministic=True)[0], -1, 1)


# ---------- motion ----------

TOUCH = SelfGuard(0.0)      # actual contact (no margin): the backstop for slow moves


def move(arm, goal, seconds):
    """Straight line in joint space at 60 Hz (slow moves outside the policy: to PARK / HOME, open the jaw).
    Refused if any point on the way would make the arm touch itself (move it clear by hand, then retry)."""
    start = arm.read()
    path = [start + s * (np.asarray(goal) - start) for s in np.linspace(0, 1, max(int(seconds / DT), 1))[1:]]
    if any(TOUCH(q) for q in path):                 # checked in sim before the real arm moves at all
        print("move refused: the path would make the arm touch itself.")
        if isinstance(arm, RealArm):
            input("Support the arm, then press Enter: the motors switch off so you can move it. ")
            arm.robot.bus.disable_torque()
            input("Move it clear (upright, jaw away from the upper arm), hold it there, then press Enter. ")
            arm.write(arm.read())                       # hold where it is now, not the old target
            arm.robot.bus.enable_torque()
            return move(arm, goal, seconds)
        return
    for q in path:
        t0 = time.perf_counter()
        arm.write(q)
        if arm.realtime:
            time.sleep(max(0, DT - (time.perf_counter() - t0)))    # sleep out the rest of the 1/60 s


def to_park(arm):
    """From wherever (e.g. holding the vial up): open the jaw over HOME, then swing aside."""
    q = arm.read()
    move(arm, [*HOME[:5], q[5]], 2.0)
    move(arm, [*HOME[:5], GRIP_OPEN], 0.5)
    move(arm, [*PARK[:5], 0.0], 2.0)


def run_policy(arm, policy, vial, max_delta, floor, truth=None, one_try=False):
    """One episode from HOME. Returns the log (dict of arrays). truth(): ground-truth vial pose (sim baseline).
    one_try: end the episode when the jaw reopens after closing on nothing (a missed grasp); on the real arm the
    retries pressed into the mat."""
    closed = False
    kin, tracker, guard = Kin(), VialTracker(*vial, real=isinstance(arm, RealArm)), SelfGuard()
    # the policy steers by nudging the previous *target* (not the measured angle), as in training
    target = arm.read().copy()
    q_prev, t_prev, prev_action = target.copy(), time.perf_counter(), np.zeros(6)
    log = {k: [] for k in ("q", "target", "action", "vial", "dt")}
    try:
        for _ in range(STEPS):
            t0 = time.perf_counter()
            q = arm.read()
            dt = (t0 - t_prev) if arm.realtime else DT
            qvel, t_prev = (q - q_prev) / max(dt, 1e-3), t0     # speed by finite difference (servos give none)
            tip, R = kin(q)                                     # forward kinematics: where the gripper is
            pos, axis = truth() if truth else tracker.update(q, q_prev, target, tip, R)
            q_prev = q
            # built by the same function the training env uses, so the 30 numbers match in order and units
            action = policy(lift.lift_obs(q, qvel, tip, pos, axis, prev_action))
            new = np.clip(target + max_delta * action, LO, HI)  # at most max_delta rad per step, within joint limits
            # Safety clamps below run after the policy, on its proposed target. Each one only ever holds or shortens
            # a move, never invents one.
            new[:5] = np.clip(new[:5], q[:5] - LEAD, q[:5] + LEAD)    # no target far ahead of the arm
            if floor is not None and kin(new)[0][2] < floor:          # off by default: see --floor help
                new[:5] = target[:5]                                  # would drive the tip below the floor: hold
            if guard(new):
                new[:5] = target[:5]                                  # would fold the arm into itself: hold
            closed |= q[5] < -0.1                 # the jaw closed on nothing (holding a vial it stops near +0.07)
            # one-try rule: after an empty close, the jaw reopening means the policy is about to retry. On the real
            # arm retries pressed into the mat, so the episode ends here instead (--retry turns this off).
            if one_try and closed and new[5] > 0.3:
                print("  missed the grasp: stopping (one try)")
                break
            target = new
            arm.write(target)
            prev_action = action                  # the last action is part of the next observation
            for k, v in zip(log, (q, target, action, np.concatenate([pos, axis]), dt)):
                log[k].append(v)
            if arm.realtime:
                # keep the 60 Hz step of training: a slower loop moves the arm slower per second, and slowing the
                # arm (smaller --max-delta) broke the policy in sim tests
                time.sleep(max(0, DT - (time.perf_counter() - t0)))
    except KeyboardInterrupt:
        print("\nstopped: holding the last target")
    return {k: np.array(v) for k, v in log.items()}


def holding(log):
    """Auto-judge for the real arm: at the end the jaw is told to close, has stalled short of closed (a vial between
    the jaws) and the tip is well above the mat. Session 2: holding ends at +0.07, an empty close at -0.15..-0.17."""
    # The real arm has no way to know the true vial pose, so this is only a suggested answer; the operator confirms.
    q, target = log["q"][-1], log["target"][-1]
    return bool(target[5] < 0 and -0.05 < q[5] < REAL_HOLD_Q[1] and Kin()(q)[0][2] > scene.MAT_TOP + 0.04)


class Recorder:
    """Records the C920 to an mp4 on a background thread while the policy runs (vision.py frames: 640x480)."""

    def __init__(self, cap, path):
        import cv2
        self.cap, self.path, self.frames, self.stop = cap, path, [], threading.Event()
        self.t0 = time.perf_counter()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        # a separate thread, so slow camera reads never stretch the 60 Hz control loop
        while not self.stop.is_set():
            ok, img = self.cap.read()
            if ok:
                self.frames.append(img)

    def close(self):
        import cv2
        self.stop.set()
        self.thread.join()
        if self.frames:
            h, w = self.frames[0].shape[:2]
            fps = len(self.frames) / (time.perf_counter() - self.t0)   # actual capture rate, so playback is real-time
            out = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            for img in self.frames:
                out.write(img)
            out.release()


# ---------- where the vial is ----------

def vial_from_args(a, arm, cam_state):
    """(pos, axis) in the sim frame from --vial, the camera, or (plain --sim) the simulator's own vial."""
    import cv2
    import vision
    if a.vial:
        # typed cm from the base axis -> sim metres from the robot base origin (+ PAN_XY); z: lying on the mat
        fwd, left, yaw = a.vial
        return (np.array([fwd / 100 + PAN_XY[0], left / 100 + PAN_XY[1], vision.LYING_Z]),
                np.array([np.cos(np.radians(yaw)), np.sin(np.radians(yaw)), 0.0]))
    if a.camera is None:
        return lift.vial_pose(arm.m, arm.d)
    if a.camera == "sim":
        # render what the simulated C920 sees and use its exact camera model: tests detection without hardware
        img = cv2.cvtColor(render.render(arm.m, arm.d, "c920"), cv2.COLOR_RGB2BGR)   # MuJoCo RGB -> OpenCV BGR
        cam = vision.sim_camera(arm.m, arm.d)
    else:
        if "cap" not in cam_state:                  # open the camera once and reuse it across episodes
            cam_state["cap"], cam_state["cam"] = vision.open_camera(int(a.camera)), vision.load_camera()
        img, cam = vision.grab(cam_state["cap"]), cam_state["cam"]
    found = vision.detect_vial(img, cam)
    cam_state["frame"] = img
    if found is None:
        return None
    return found[0], found[1]


def describe(pos, axis):
    fwd, left = 100 * (pos[:2] - PAN_XY)
    return f"vial {fwd:.1f} cm fwd, {left:.1f} cm left, cap at {np.degrees(np.arctan2(axis[1], axis[0])):.0f} deg"


# ---------- commands ----------

def cmd_run(a):
    policy = load_policy(a.policy)
    out = os.path.join(HERE, "real_runs", time.strftime("%Y%m%d-%H%M%S") + ("-sim" if a.sim else ""))
    os.makedirs(out)
    trials = open(os.path.join(out, "trials.csv"), "w", newline="")
    writer = csv.writer(trials)
    writer.writerow(["episode", "vial_fwd_cm", "vial_left_cm", "cap_deg", "success", "note"])
    cam_state, results = {}, []
    shadow = a.sim and (a.vial or a.camera not in (None, "sim"))      # sim arm, vial pose from the real world
    # (a "shadow" run checks a real vial placement in sim first, before risking the real arm on it)
    arm = None if a.sim else RealArm(a.port, a.id)
    try:
        for ep in range(a.episodes):
            if a.sim:
                real_vial = vial_from_args(a, None, cam_state) if shadow else None
                arm = SimArm(seed=a.seed + ep, vial=real_vial, video=ep == 0 or a.video)
                move(arm, PARK, 1.0)
            else:
                to_park(arm)
                input(f"\nEpisode {ep}: put the vial down, hands clear, then press Enter. ")
            found = real_vial if shadow else vial_from_args(a, arm, cam_state)
            if found is None:
                print("no vial found (see vision.py detect); skipping"); continue
            print(f"episode {ep}: {describe(*found)}")
            move(arm, [*HOME[:5], 0.0], 2.0)
            # --truth: an upper bound for comparison (what the policy does with perfect vial knowledge, sim only)
            truth = (lambda: lift.vial_pose(arm.m, arm.d)) if (a.sim and a.truth) else None
            rec = Recorder(cam_state["cap"], os.path.join(out, f"ep{ep:03d}.mp4")) if "cap" in cam_state else None
            log = run_policy(arm, policy, found, a.max_delta, a.floor, truth, one_try=not a.retry)
            if rec:
                rec.close()
            if a.sim:
                ok, note = arm.lifted(), ""
                if arm.frames:
                    import mediapy
                    mediapy.write_video(os.path.join(out, f"ep{ep:03d}.mp4"), arm.frames, fps=30)
            else:
                termios.tcflush(sys.stdin, termios.TCIFLUSH)    # drop keys pressed while the policy ran
                guess = holding(log)                            # auto-judge: becomes the default answer (Enter)
                ans = input(f"Lifted and held? [{'Y/n' if guess else 'y/N'}] (auto: {'yes' if guess else 'no'}) ")
                ok = ans.strip().lower().startswith("y") if ans.strip() else guess
                note = input("Note (Enter to skip): ").strip()
            results.append(ok)
            np.savez(os.path.join(out, f"ep{ep:03d}.npz"), **log)
            fwd, left = 100 * (found[0][:2] - PAN_XY)
            writer.writerow([ep, f"{fwd:.1f}", f"{left:.1f}", f"{np.degrees(np.arctan2(found[1][1], found[1][0])):.0f}",
                             int(ok), note])
            trials.flush()
            print(f"  {'lifted' if ok else 'failed'} (loop dt mean {1000 * log['dt'].mean():.1f} ms, "
                  f"max {1000 * log['dt'].max():.1f} ms)")
    finally:
        if not a.sim and arm is not None:
            to_park(arm)
            arm.close()
    print(f"\n{sum(results)}/{len(results)} lifted -> {out}")
    return results


def cmd_zero(a):
    arm = RealArm(a.port, a.id, limp=True)
    input("Hold the arm in the zero pose (zero_pose.png: upper arm straight up, forearm pointing straight forward,\n"
          "wrist in line with the forearm, jaw as in the picture), then press Enter. ")
    raw = arm.raw()
    cal = load_cal()
    # in this pose every sim joint is 0, so solving 0 = sign * radians(raw) + offset gives each offset
    cal["offset"] = list(-np.array(cal["sign"]) * np.radians(raw[:5]))
    with open(CAL_JSON, "w") as f:
        json.dump(cal, f, indent=1)
    print("LeRobot degrees in the zero pose:", np.round(raw[:5], 1), f"\nsaved offsets (rad) to {CAL_JSON}:",
          np.round(cal["offset"], 3), "\nNext: mjpython real.py mirror, to check each joint's direction.")
    arm.close()


MAT_EDGE = scene.MAT_CENTER[0] - scene.MAT_HALF[0]     # the mat's near edge (x, sim frame): 7.9 cm past the base axis
TOUCH_SPOTS = [(6, 0), (16, 0), (6, -12), (16, -12), (11, -6), (11, 6)]   # cm from the mat's near edge / centre line


def fit_offsets(qs, targets, iters=60):
    """Corrections to the offsets of the first 4 joints that put the tip on the touched spots (least squares).

    qs: joint angles read while touching; targets: the true tip positions (sim frame). Hand-held zero poses are a
    few degrees off; spots touched with the tip pin the offsets down to the policy's accuracy needs (~1 cm)."""
    kin = Kin()
    # residuals: tip position predicted by forward kinematics (with offset corrections c) minus the true spot
    res = lambda c: np.concatenate([kin(q + np.r_[c, 0, 0])[0] - t for q, t in zip(qs, targets)])
    c = np.zeros(4)
    # Gauss-Newton: linearise the residuals (numerical Jacobian J), solve for the step that best cancels them
    for _ in range(iters):
        r = res(c)
        J = np.column_stack([(res(c + 1e-5 * e) - r) / 1e-5 for e in np.eye(4)])
        c -= np.linalg.solve(J.T @ J + 1e-6 * np.eye(4), J.T @ r)    # tiny damping keeps the solve well-posed
    return c, res(np.zeros(4)).reshape(-1, 3), res(c).reshape(-1, 3)


def cmd_touch(a):
    arm = RealArm(a.port, a.id, limp=True)
    print("Mark these spots on the mat (cm forward of its near edge, cm left of its centre line; negative = right).\n"
          "For each: close the jaw, rest the point between the jaw tips on the mark, hold still, press Enter.\n"
          "Vary the gripper's tilt between spots. The mat must sit where the sim has it (near edge 7.9 cm in front\n"
          "of the base axis, centred on it).")
    qs, targets = [], []
    for fwd, left in TOUCH_SPOTS:
        input(f"  spot {fwd:+.0f} fwd, {left:+.0f} left: touch it and press Enter ")
        qs.append(arm.read())
        targets.append(np.array([MAT_EDGE + fwd / 100, left / 100, scene.MAT_TOP]))
    arm.close()
    with open(os.path.join(HERE, "touch_points.json"), "w") as f:      # raw readings: refit later if a spot was off
        json.dump({"spots_cm": TOUCH_SPOTS, "q": [list(q) for q in qs], "offset_used": load_cal()["offset"]}, f, indent=1)
    c, before, after = fit_offsets(qs, targets)
    for (fwd, left), b, f in zip(TOUCH_SPOTS, before, after):
        print(f"  {fwd:+3.0f},{left:+4.0f}: error {100 * np.linalg.norm(b):4.1f} cm -> {100 * np.linalg.norm(f):4.1f} cm")
    rms = 100 * np.sqrt((after ** 2).sum(1).mean())
    print(f"offset corrections (deg) pan/lift/elbow/wrist: {np.degrees(c).round(1)}; remaining error {rms:.1f} cm rms")
    if rms > 1.5 and not input("That's large (a spot touched wrong?). Save anyway? [y/N] ").lower().startswith("y"):
        return
    cal = load_cal()
    cal["offset"] = list(np.array(cal["offset"]) + np.r_[c, 0])
    with open(CAL_JSON, "w") as f:
        json.dump(cal, f, indent=1)
    print(f"saved to {CAL_JSON}. Check with mirror: touching a spot should read within ~1 cm.")


def cmd_mirror(a):
    import mujoco.viewer
    arm = RealArm(a.port, a.id, limp=True)
    d = mujoco.MjData(MODEL)
    kin = Kin()
    print("Move the arm by hand. The sim arm should move the same way; if a joint turns the opposite way, flip its "
          "sign in real_cal.json (then re-run zero).\nThe tip position is printed: touch the tip to a point on the "
          "mat to check the frame. Close the viewer to stop.")
    # passive viewer: we set the sim's joint angles ourselves (no physics), so it mirrors the real arm's pose
    with mujoco.viewer.launch_passive(MODEL, d) as v:
        while v.is_running():
            q = arm.read()                          # through the calibration: a wrong sign or offset shows up here
            d.qpos[:6] = q
            mujoco.mj_forward(MODEL, d)
            v.sync()
            tip = kin(q)[0]
            fwd, left = 100 * (tip[:2] - PAN_XY)
            print(f"\rq {' '.join(f'{x:+.2f}' for x in q)} | tip {fwd:5.1f} fwd {left:5.1f} left "
                  f"{100 * (tip[2] - scene.MAT_TOP):5.1f} above mat (cm)", end="", flush=True)
            time.sleep(1 / 30)
    arm.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("run", "zero", "touch", "mirror"):
        s = sub.add_parser(name)
        s.add_argument("--port", help="from lerobot-find-port, e.g. /dev/tty.usbmodem5A7A0123451")
        s.add_argument("--id", default="lab_follower", help="the --robot.id used with lerobot-calibrate")
    r = sub.choices["run"]
    r.add_argument("--sim", action="store_true", help="MuJoCo arm instead of the real one")
    r.add_argument("--vial", type=float, nargs=3, metavar=("FWD_CM", "LEFT_CM", "CAP_DEG"))
    r.add_argument("--camera", help="'sim' (rendered C920) or a camera index, e.g. 0")
    r.add_argument("--policy", default="policy", help="folder (in lift/) with model.zip + vecnormalize.pkl")
    r.add_argument("--episodes", type=int, default=1)
    r.add_argument("--seed", type=int, default=10_000, help="sim: first vial pose (10000+ were never trained on)")
    r.add_argument("--max-delta", type=float, default=MAX_DELTA, help="max target change per step (rad); trained 0.05")
    r.add_argument("--floor", type=float, help="lowest tip target height (m). Off by default: the policy aims the tip "
                   "3-17 cm below the mat while grasping (pressing is how the position servos squeeze), and any floor "
                   "cut sim success from 93 to 60-80 %%")
    r.add_argument("--truth", action="store_true", help="sim: give the policy the true vial pose every step")
    r.add_argument("--retry", action="store_true", help="let the policy try again after a missed grasp")
    r.add_argument("--video", action="store_true", help="sim: save a video of every episode, not just the first")
    a = p.parse_args()
    if not (a.cmd == "run" and a.sim) and not a.port:
        p.error("--port is needed for the real arm (lerobot-find-port)")
    {"run": cmd_run, "zero": cmd_zero, "touch": cmd_touch, "mirror": cmd_mirror}[a.cmd](a)


if __name__ == "__main__":
    main()
