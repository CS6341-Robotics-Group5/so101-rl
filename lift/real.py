"""Run the lift policy (policy-tracked) on the real SO-101, or on a MuJoCo stand-in.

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
# Joint order everywhere (ARM): shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll, gripper (jaw).
LEAD = 0.35                            # an arm-joint target may lead the measured angle by at most this (rad)
SPEED = 0.8                            # the control loop runs at this fraction of training's 60 Hz (--speed): each
# policy step takes 1 / (60 * SPEED) s, so the whole motion is slower. The policy is unchanged and sees the same
# numbers per step. Through this script's --sim path, 200 episodes each (2026-11-13), speed 1.0 / 0.8 / 0.67 / 0.5:
# place-wide 61.5 / 63.5 / 47 / 41 %, lift-tracked 57 / 53 / 48 / 43 %. So 0.8 costs nothing measurable; slower does.
# Why: the real shoulder lift trailed its target by > 10 deg in 24 % of fast steps and stripped its gears.
ARM_TORQUE = 0.8                       # servo-side torque cap on the five arm joints, as a fraction of full (--torque)
# (sim, place-wide at speed 0.8, 200 episodes: 63.5 % uncapped, 62.5 % at 0.8, 62.5 % at 0.6. Not yet run on the arm.)
ACCELERATION = 100                     # servo-side acceleration cap, in 100 steps/s^2 (~880 deg/s^2). LeRobot's 254 = max
# (Position servos push harder the further the target is from where they are; a capped lead caps the force.)
# Two separate limits on each step's target: MAX_DELTA (from training, 0.05 rad) caps how far the policy may move
# the target per step; LEAD caps how far the target may get ahead of where the joint really is (e.g. when the arm
# is blocked and the policy keeps pushing). A position servo's force grows with that gap, so LEAD bounds it.
TEMP_MAX = 60                          # deg C: stop the run if any servo is hotter (the servos cut out at 70)
CURRENT_MAX = 1.8                      # A: stop if an arm joint draws more than this for HEALTH_STRIKES readings in a row
# ponytail: CURRENT_MAX is ~80 % of what an STS3215 C018 draws at our 80 % torque cap (stall ~2.7 A at 12 V), not yet
# measured on our arm. Each real episode prints its peaks: once a few normal runs are logged, set it just above them.
HEALTH_EVERY = 15                      # policy steps between servo-health readings (4 a second; each is a bus round trip)
HEALTH_STRIKES = 2                     # consecutive over-current readings before stopping (~0.5 s: not a brief spike)
GRIP_OPEN = 0.8                        # jaw angle used to let go (as in the scripted grasp)
MODEL = mujoco.MjModel.from_xml_path(scene.SCENE_XML)   # the sim scene, used here only for geometry (no physics)
LO, HI = MODEL.actuator_ctrlrange.T.copy()   # per-joint target limits from the sim model (rad)
# Self-collision guard. lift-v1 learned to lift by folding the arm back until the wrist camera mount pressed on the
# upper arm (sim: 24/30 episodes touch, mostly mount vs upper arm, some gripper vs shoulder). On the real arm that
# snapped the mount off. Targets that bring robot parts within SELF_MARGIN of each other are refused.
# Sim: self-contact 24/30 -> 0/30 episodes, lifted 20/30 -> 19/30.
SELF_MARGIN = 0.02
ROBOT = {MODEL.body(n).id for n in ("base", "shoulder", "upper_arm", "lower_arm", "wrist", "gripper",
                                     "moving_jaw_so101_v1", "camera_mount")}


# ---------- units: LeRobot (degrees; gripper 0-100 % of its range) <-> sim radians ----------
# Two conventions for the same physical angle: LeRobot measures degrees from the middle of each joint's range (set by
# lerobot-calibrate); the sim measures radians from its zero pose (zero_pose.png), and a joint may also turn the
# other way round. So per arm joint: sim = sign * radians(lerobot) + offset, where sign is +1 or -1 and offset (rad)
# is the sim angle when LeRobot reads 0. `real.py zero` measures the offsets (arm held in the zero pose) and writes
# them to real_cal.json; `real.py touch` then refines them. The gripper is a percentage, mapped linearly instead.

def load_cal():
    """sign / offset turn LeRobot degrees into sim radians: q = sign * radians(deg) + offset (5 arm joints).
    grip_flip: LeRobot's 0 % is the jaw fully open instead of closed."""
    if os.path.exists(CAL_JSON):
        with open(CAL_JSON) as f:
            return json.load(f)
    return {"sign": [1, 1, 1, 1, 1], "offset": [0, 0, 0, 0, 0], "grip_flip": False}


def to_sim(raw, calibration):
    """LeRobot readings -> sim joint angles (rad). calibration: the dict from load_cal()."""
    # raw: LeRobot readings (5 arm joints in degrees + gripper in %) -> q: sim joint angles (rad), as the policy saw
    joint_angles = np.empty(6)
    joint_angles[:5] = np.array(calibration["sign"]) * np.radians(raw[:5]) + calibration["offset"]
    grip_fraction = raw[5] / 100           # gripper: % of its range -> the same fraction of the sim jaw's range
    # LO[5] / HI[5]: the sim jaw's lowest / highest allowed angle (rad)
    joint_angles[5] = LO[5] + (1 - grip_fraction if calibration["grip_flip"] else grip_fraction) * (HI[5] - LO[5])
    return joint_angles


def to_real(joint_angles, calibration):
    """Sim joint angles (rad) -> LeRobot units (degrees, gripper %). The inverse of to_sim."""
    # the exact inverse of to_sim: sim targets (rad) -> what LeRobot's send_action expects (degrees, %)
    raw = np.empty(6)
    # solve sim = sign * radians(deg) + offset for deg (sign is +-1, so dividing by it is the same as multiplying)
    raw[:5] = np.degrees((joint_angles[:5] - calibration["offset"]) / np.array(calibration["sign"]))
    grip_fraction = (joint_angles[5] - LO[5]) / (HI[5] - LO[5])
    raw[5] = 100 * (1 - grip_fraction if calibration["grip_flip"] else grip_fraction)
    return raw


# ---------- arms: read() -> 6 joint angles (sim rad), write(target) ----------

class SimArm:
    """MuJoCo stand-in with the real arm's interface: angles come through a 12-bit encoder, writes advance 1/60 s."""
    realtime = False

    def __init__(self, seed=0, vial=None, video=False):
        """seed: picks the random start (and vial pose, if vial is None). vial: (pos, axis) to place it at instead.
        video: record frames from the C920's sim viewpoint."""
        self.env = LiftEnv()
        self.env.reset(seed=seed)                  # random vial pose (or set below) + start near HOME
        self.m, self.d = self.env.model, self.env.data   # MuJoCo's model (fixed description) and data (state)
        if vial is not None:
            pos, axis = vial
            yaw = np.arctan2(axis[1], axis[0])
            scene.place_free_body(self.m, self.d, "vial0", [pos[0], pos[1], scene.MAT_TOP + 0.02], lift.lying_quat(yaw))
            mujoco.mj_step(self.m, self.d, nstep=lift.SETTLE)
        self.z0 = lift.vial_low_end(self.m, self.d)
        self.frames, self.renderer = [], mujoco.Renderer(self.m, 480, 640) if video else None

    def read(self):
        """The 6 joint angles (sim rad), as an encoder would report them."""
        # rounded to whole encoder steps, so the sim test sees the same coarse readings as the real servos
        return np.round(self.d.qpos[self.env.qadr] / TICK) * TICK

    def write(self, target):
        """Send 6 joint targets (sim rad) and advance the simulation by one 1/60 s policy step."""
        # ctrl = position targets for the sim's servos; stepping SUBSTEPS physics steps = 1/60 s of time passing
        self.d.ctrl[:] = target
        mujoco.mj_step(self.m, self.d, nstep=round(SUBSTEPS / SPEED))   # a slower loop: more time per step
        if self.renderer and self.d.time * 30 >= len(self.frames):     # 30 fps video from the C920's view
            self.renderer.update_scene(self.d, camera="c920")
            self.frames.append(self.renderer.render())

    def lifted(self):
        """The training success test: grasped, off the mat, lower end >= 5 cm up, moving < 5 cm/s."""
        model, data = self.m, self.d
        speed = np.linalg.norm(data.joint("vial0_free").qvel[:3])   # the free joint's first 3 velocities: linear (m/s)
        return bool(lift.is_grasped(model, data) and lift.is_airborne(model, data)
                    and lift.vial_low_end(model, data) - self.z0 >= lift.LIFT_OK and speed < lift.LIFT_STILL)

    def close(self):
        """Nothing to release in sim (RealArm.close switches the motors off)."""
        pass


class RealArm:
    """The SO-101 through LeRobot (calibrate it first with lerobot-calibrate, same --id).

    LeRobot (Hugging Face's robot library) talks to the servos over USB serial. Each read/write is a bus round trip
    of a few ms, which is why the 60 Hz loop below measures its own timing."""
    realtime = True                                 # real time passes on its own: the loop must sleep to keep 60 Hz

    def __init__(self, port, robot_id, limp=False):
        """port: the USB serial device; robot_id: LeRobot calibration name; limp: torque off, to move it by hand."""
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
        if not limp:
            # Servo-side limits, enforced by the motors themselves whatever this program sends. Both are RAM
            # registers: nothing permanent, and a power cycle restores the servo's own defaults.
            for joint in ARM:
                self.robot.bus.write("Acceleration", joint, ACCELERATION)
                if joint != "gripper":             # LeRobot already caps the gripper at 50 %
                    self.robot.bus.write("Torque_Limit", joint, int(1000 * ARM_TORQUE))

    def raw(self):
        """The 6 readings in LeRobot's units: arm joints in degrees, gripper in % (no calibration applied)."""
        observation = self.robot.get_observation()
        return np.array([observation[f"{joint}.pos"] for joint in ARM])

    def read(self):
        """The 6 joint angles in sim radians (through real_cal.json), the same units the policy was trained on."""
        return to_sim(self.raw(), self.cal)

    def write(self, target):
        """Send 6 joint targets (sim rad); returns at once (the servos then move on their own)."""
        self.robot.send_action({f"{joint}.pos": float(value) for joint, value in zip(ARM, to_real(target, self.cal))})

    def health(self):
        """(temperature of each servo in deg C, current of each in A), read from the servos' own sensors."""
        temps = self.robot.bus.sync_read("Present_Temperature", normalize=False)
        currents = self.robot.bus.sync_read("Present_Current", normalize=False)
        # current: units of 6.5 mA; bit 15 is the direction, so mask it off for the size
        return (np.array([temps[joint] for joint in ARM], float),
                np.array([(currents[joint] & 0x7FFF) * 0.0065 for joint in ARM]))

    def close(self):
        """Switch the motors off (after a prompt if they are holding the arm up) and disconnect."""
        if not self.limp:                           # motors are holding the arm: it drops when they switch off
            input("Support the arm, then press Enter to switch the motors off. ")
        self.robot.bus.disable_torque()
        self.robot.disconnect()


# ---------- what the policy sees ----------

class ServoStop(SystemExit):
    """Raised by the control loop when HealthWatch trips: ends the run, and the cleanup skips the move to PARK."""


class HealthWatch:
    """Servo temperature and current guard for the real arm, checked every HEALTH_EVERY steps of an episode.
    The servos protect themselves too (they cut out at 70 deg C or on long overload), but by then the run is lost and
    the gears have taken the strain; this stops earlier. Call once per step; returns a reason to stop, or None.
    On a stop the caller holds the arm where it is (target = measured angle: the servo stops pushing) and the run
    ends, so the motors can cool before the next one."""

    def __init__(self):
        self.strikes, self.peak_temp, self.peak_current = 0, 0.0, 0.0

    def __call__(self, arm, step):
        if not arm.realtime or step % HEALTH_EVERY:       # sim arms have no sensors; read 4 times a second
            return None
        temps, currents = arm.health()
        self.peak_temp, self.peak_current = max(self.peak_temp, temps.max()), max(self.peak_current, currents[:5].max())
        if temps.max() > TEMP_MAX:
            return f"{ARM[temps.argmax()]} at {temps.max():.0f} deg C (limit {TEMP_MAX})"
        self.strikes = self.strikes + 1 if currents[:5].max() > CURRENT_MAX else 0   # gripper excluded: it squeezes
        if self.strikes >= HEALTH_STRIKES:
            return f"{ARM[currents[:5].argmax()]} drawing {currents[:5].max():.2f} A (limit {CURRENT_MAX})"
        return None

    def report(self):
        return f"servo peaks: {self.peak_temp:.0f} deg C, {self.peak_current:.2f} A"


class Kin:
    """Forward kinematics on a private MjData: joint angles -> tip position and orientation.

    Forward kinematics: given every joint angle, chain the fixed link shapes together to get where each part (here
    the tip between the jaws) sits in the world. MuJoCo does this from the robot's model; no sensor is needed."""

    def __init__(self):
        # a private MjData (state), so these "what if" poses never touch any other simulation
        self.d, self.tip = mujoco.MjData(MODEL), MODEL.site("gripperframe").id

    def __call__(self, joint_angles):
        """joint_angles (6, rad) -> (tip position (3,) in m, tip rotation matrix (3, 3)), both in the sim frame."""
        # no physics step: just place the links at these angles and read where the tip site ends up
        self.d.qpos[:6] = joint_angles      # the arm's 6 joints are the first entries of qpos in this scene
        mujoco.mj_kinematics(MODEL, self.d)
        return self.d.site_xpos[self.tip].copy(), self.d.site_xmat[self.tip].reshape(3, 3).copy()


class SelfGuard:
    """True when joint angles q would bring two robot parts within SELF_MARGIN (a private model with that margin)."""

    def __init__(self, margin=SELF_MARGIN):
        # its own model copy, because the margin below changes the model (MODEL stays untouched)
        self.m = mujoco.MjModel.from_xml_path(scene.SCENE_XML)
        # a geom margin makes MuJoCo report "contacts" between shapes up to this far apart: a cheap distance test
        # (a geom is one collision shape; a body such as "wrist" is made of several)
        self.m.geom_margin[[g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] in ROBOT]] = margin
        self.d = mujoco.MjData(self.m)

    def __call__(self, joint_angles):
        """True if the arm posed at joint_angles (6, rad) would come within the margin of itself."""
        self.d.qpos[:6] = joint_angles
        mujoco.mj_fwdPosition(self.m, self.d)       # kinematics + collision detection only, no time step
        # each contact lists the 2 geoms involved; map both to the body they belong to: (ncon, 2) body ids
        contact_bodies = self.m.geom_bodyid[self.d.contact.geom[:self.d.ncon]]
        # robot vs robot = self-contact (robot vs mat or vial is allowed: grasping needs it)
        return any(body_a in ROBOT and body_b in ROBOT for body_a, body_b in contact_bodies)


def load_policy(folder="policy-tracked"):
    """obs (30 numbers) -> action (6 numbers in [-1, 1]: target change per joint, scaled by max_delta below)."""
    # The network was trained on normalised inputs ((obs - running mean) / std). Those statistics live in
    # vecnormalize.pkl; without them the network gets numbers on the wrong scale and behaves nonsensically.
    # (DummyVecEnv([LiftEnv]) is only a placeholder env that VecNormalize.load requires; it is never stepped)
    obs_normalizer = VecNormalize.load(os.path.join(HERE, folder, "vecnormalize.pkl"), DummyVecEnv([LiftEnv]))
    obs_normalizer.training = False                 # freeze the statistics: don't keep updating them at deployment
    model = PPO.load(os.path.join(HERE, folder, "model.zip"), device="cpu")
    # deterministic=True: take the policy's most likely action instead of sampling (sampling helps only in training)
    return lambda obs: np.clip(model.predict(obs_normalizer.normalize_obs(obs), deterministic=True)[0], -1, 1)


# ---------- motion ----------

TOUCH = SelfGuard(0.0)      # actual contact (no margin): the backstop for slow moves


def move(arm, goal, seconds):
    """Straight line in joint space at 60 Hz (slow moves outside the policy: to PARK / HOME, open the jaw).
    Refused if any point on the way would make the arm touch itself (move it clear by hand, then retry)."""
    start = arm.read()
    # one waypoint per 1/60 s step, evenly spaced from start to goal (fraction 0 = start itself is skipped)
    path = [start + fraction * (np.asarray(goal) - start)
            for fraction in np.linspace(0, 1, max(int(seconds / DT), 1))[1:]]
    if any(TOUCH(waypoint) for waypoint in path):   # checked in sim before the real arm moves at all
        print("move refused: the path would make the arm touch itself.")
        if isinstance(arm, RealArm):
            input("Support the arm, then press Enter: the motors switch off so you can move it. ")
            arm.robot.bus.disable_torque()
            input("Move it clear (upright, jaw away from the upper arm), hold it there, then press Enter. ")
            arm.write(arm.read())                       # hold where it is now, not the old target
            arm.robot.bus.enable_torque()
            return move(arm, goal, seconds)
        return
    for waypoint in path:
        step_start = time.perf_counter()
        arm.write(waypoint)
        if arm.realtime:
            time.sleep(max(0, DT - (time.perf_counter() - step_start)))    # sleep out the rest of the 1/60 s


def to_park(arm):
    """From wherever (e.g. holding the vial up): open the jaw over HOME, then swing aside."""
    joint_angles = arm.read()
    move(arm, [*HOME[:5], joint_angles[5]], 2.0)        # keep the jaw as it is (still holding) while moving
    move(arm, [*HOME[:5], GRIP_OPEN], 0.5)
    move(arm, [*PARK[:5], 0.0], 2.0)


def run_policy(arm, policy, vial, max_delta, floor, truth=None, one_try=False):
    """One episode from HOME. Returns the log (dict of arrays). truth(): ground-truth vial pose (sim baseline).
    one_try: end the episode when the jaw reopens after closing on nothing (a missed grasp); on the real arm the
    retries pressed into the mat."""
    closed = False
    kin, tracker, guard, watch = Kin(), VialTracker(*vial, real=True), SelfGuard(), HealthWatch()
    # the policy steers by nudging the previous *target* (not the measured angle), as in training
    target = arm.read().copy()
    prev_joint_angles, prev_step_start, prev_action = target.copy(), time.perf_counter(), np.zeros(6)
    # log keys: q = measured joint angles, target = command sent, action = raw policy output, vial = (pos, axis)
    # given to the policy, dt = measured loop period (s)
    log = {key: [] for key in ("q", "target", "action", "vial", "dt")}
    try:
        # Control loop, once per 1/60 s: read joints -> build observation -> policy -> clamp target -> write -> sleep
        for step in range(STEPS):
            step_start = time.perf_counter()
            joint_angles = arm.read()
            problem = watch(arm, step)          # servo temperature / current (real arm only)
            if problem:
                arm.write(np.r_[joint_angles[:5], target[5]])   # hold where it is: the servos stop pushing
                raise ServoStop(f"  servo guard: {problem}. Stopped; let the motors cool before the next run.")
            # real: the time that really passed, counted in training's time (a loop slowed by SPEED covers the
            # same angle per step as training did, so the speeds the policy sees stay the ones it learned on)
            step_dt = (step_start - prev_step_start) * SPEED if arm.realtime else DT
            # speed by finite difference (servos give none)
            joint_velocities, prev_step_start = (joint_angles - prev_joint_angles) / max(step_dt, 1e-3), step_start
            tip, tip_rotation = kin(joint_angles)               # forward kinematics: where the gripper is
            pos, axis = truth() if truth else tracker.update(joint_angles, prev_joint_angles, target, tip, tip_rotation)
            prev_joint_angles = joint_angles
            # built by the same function the training env uses, so the 30 numbers match in order and units
            action = policy(lift.lift_obs(joint_angles, joint_velocities, tip, pos, axis, prev_action))
            # at most max_delta rad per step, within joint limits
            new_target = np.clip(target + max_delta * action, LO, HI)
            # Safety clamps below run after the policy, on its proposed target. Each one only ever holds or shortens
            # a move, never invents one.
            # no target far ahead of the arm (arm joints only; the jaw may squeeze, which is how it grips)
            new_target[:5] = np.clip(new_target[:5], joint_angles[:5] - LEAD, joint_angles[:5] + LEAD)
            if floor is not None and kin(new_target)[0][2] < floor:   # off by default: see --floor help
                new_target[:5] = target[:5]                           # would drive the tip below the floor: hold
            if guard(new_target):               # SelfGuard: tested on the target pose in a private sim, before sending
                new_target[:5] = target[:5]                           # would fold the arm into itself: hold
            closed |= joint_angles[5] < -0.1      # the jaw closed on nothing (holding a vial it stops near +0.07)
            # one-try rule: after an empty close, the jaw reopening means the policy is about to retry. On the real
            # arm retries pressed into the mat, so the episode ends here instead (--retry turns this off).
            if one_try and closed and new_target[5] > 0.3:
                print("  missed the grasp: stopping (one try)")
                break
            target = new_target
            arm.write(target)
            prev_action = action                  # the last action is part of the next observation
            for key, value in zip(log, (joint_angles, target, action, np.concatenate([pos, axis]), step_dt)):
                log[key].append(value)
            if arm.realtime:
                # one policy step lasts DT / SPEED: slower than training's 1/60 s when SPEED < 1. (Slowing the
                # arm with a smaller --max-delta instead broke the policy in sim tests.)
                # (sleep only what is left of the step after the read, policy and write took their time)
                time.sleep(max(0, DT / SPEED - (time.perf_counter() - step_start)))
    except KeyboardInterrupt:
        print("\nstopped: holding the last target")
    if arm.realtime:
        print(f"  {watch.report()}")
    return {key: np.array(values) for key, values in log.items()}


def holding(log):
    """Auto-judge for the real arm: at the end the jaw is told to close, has stalled short of closed (a vial between
    the jaws) and the tip is well above the mat. Session 2: holding ends at +0.07, an empty close at -0.15..-0.17."""
    # The real arm has no way to know the true vial pose, so this is only a suggested answer; the operator confirms.
    joint_angles, target = log["q"][-1], log["target"][-1]     # the last step of the episode
    return bool(target[5] < 0 and -0.05 < joint_angles[5] < REAL_HOLD_Q[1]
                and Kin()(joint_angles)[0][2] > scene.MAT_TOP + 0.04)


class Recorder:
    """Records the C920 to an mp4 on a background thread while the policy runs (vision.py frames: 640x480)."""

    def __init__(self, cap, path):
        """cap: an open cv2.VideoCapture (shared with vision); path: the mp4 to write on close()."""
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
        """Stop recording and write the mp4."""
        import cv2
        self.stop.set()
        self.thread.join()
        if self.frames:
            height, width = self.frames[0].shape[:2]
            fps = len(self.frames) / (time.perf_counter() - self.t0)   # actual capture rate, so playback is real-time
            video = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            for img in self.frames:
                video.write(img)
            video.release()


# ---------- where the vial is ----------

def vial_from_args(args, arm, cam_state):
    """(pos, axis) in the sim frame from --vial, the camera, or (plain --sim) the simulator's own vial.
    args: the parsed command line. cam_state: a dict kept across episodes (open camera, its model, last frame).
    Returns None if the camera found no vial."""
    import cv2
    import vision
    if args.vial:
        # typed cm from the base axis -> sim metres from the robot base origin (+ PAN_XY); z: lying on the mat
        fwd, left, yaw = args.vial
        return (np.array([fwd / 100 + PAN_XY[0], left / 100 + PAN_XY[1], vision.LYING_Z]),
                np.array([np.cos(np.radians(yaw)), np.sin(np.radians(yaw)), 0.0]))
    if args.camera is None:
        return lift.vial_pose(arm.m, arm.d)
    if args.camera == "sim":
        # render what the simulated C920 sees and use its exact camera model: tests detection without hardware
        img = cv2.cvtColor(render.render(arm.m, arm.d, "c920"), cv2.COLOR_RGB2BGR)   # MuJoCo RGB -> OpenCV BGR
        cam = vision.sim_camera(arm.m, arm.d)
    else:
        if "cap" not in cam_state:                  # open the camera once and reuse it across episodes
            cam_state["cap"], cam_state["cam"] = vision.open_camera(int(args.camera)), vision.load_camera()
        img, cam = vision.grab(cam_state["cap"]), cam_state["cam"]
    found = vision.detect_vial(img, cam)             # (pos, axis, debug info) or None
    cam_state["frame"] = img
    if found is None:
        return None
    return found[0], found[1]


def describe(pos, axis):
    """Vial pose as text, in the hand-measured units (cm from the base axis, cap direction in degrees)."""
    fwd, left = 100 * (pos[:2] - PAN_XY)
    return f"vial {fwd:.1f} cm fwd, {left:.1f} cm left, cap at {np.degrees(np.arctan2(axis[1], axis[0])):.0f} deg"


# ---------- commands ----------

def cmd_run(args):
    """`real.py run`: episodes of PARK -> find vial -> HOME -> policy -> judge, logged to real_runs/<time>/."""
    policy = load_policy(args.policy)
    out = os.path.join(HERE, "real_runs", time.strftime("%Y%m%d-%H%M%S") + ("-sim" if args.sim else ""))
    os.makedirs(out)
    trials = open(os.path.join(out, "trials.csv"), "w", newline="")
    writer = csv.writer(trials)
    writer.writerow(["episode", "vial_fwd_cm", "vial_left_cm", "cap_deg", "success", "note"])
    cam_state, results = {}, []
    shadow = args.sim and (args.vial or args.camera not in (None, "sim"))      # sim arm, vial pose from the real world
    # (a "shadow" run checks a real vial placement in sim first, before risking the real arm on it)
    arm = None if args.sim else RealArm(args.port, args.id)
    try:
        for ep in range(args.episodes):
            if args.sim:
                real_vial = vial_from_args(args, None, cam_state) if shadow else None
                arm = SimArm(seed=args.seed + ep, vial=real_vial, video=ep == 0 or args.video)
                move(arm, PARK, 1.0)
            else:
                to_park(arm)
                input(f"\nEpisode {ep}: put the vial down, hands clear, then press Enter. ")
            found = real_vial if shadow else vial_from_args(args, arm, cam_state)
            if found is None:
                print("no vial found (see vision.py detect); skipping"); continue
            print(f"episode {ep}: {describe(*found)}")
            move(arm, [*HOME[:5], 0.0], 2.0)
            # --truth: an upper bound for comparison (what the policy does with perfect vial knowledge, sim only)
            truth = (lambda: lift.vial_pose(arm.m, arm.d)) if (args.sim and args.truth) else None
            # video of the real camera during the policy (only when a real camera is open)
            recorder = Recorder(cam_state["cap"], os.path.join(out, f"ep{ep:03d}.mp4")) if "cap" in cam_state else None
            log = run_policy(arm, policy, found, args.max_delta, args.floor, truth, one_try=not args.retry)
            if recorder:
                recorder.close()
            if args.sim:
                ok, note = arm.lifted(), ""
                if arm.frames:
                    import mediapy
                    mediapy.write_video(os.path.join(out, f"ep{ep:03d}.mp4"), arm.frames, fps=30)
            else:
                termios.tcflush(sys.stdin, termios.TCIFLUSH)    # drop keys pressed while the policy ran
                guess = holding(log)                            # auto-judge: becomes the default answer (Enter)
                answer = input(f"Lifted and held? [{'Y/n' if guess else 'y/N'}] (auto: {'yes' if guess else 'no'}) ")
                ok = answer.strip().lower().startswith("y") if answer.strip() else guess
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
        if not args.sim and arm is not None:
            if not isinstance(sys.exc_info()[1], ServoStop):   # after a servo-guard stop, don't move the arm again
                to_park(arm)
            arm.close()
    print(f"\n{sum(results)}/{len(results)} lifted -> {out}")
    return results


def cmd_zero(args):
    """`real.py zero`: with the limp arm held in the sim's zero pose, solve each joint's offset into real_cal.json."""
    arm = RealArm(args.port, args.id, limp=True)
    input("Hold the arm in the zero pose (zero_pose.png: upper arm straight up, forearm pointing straight forward,\n"
          "wrist in line with the forearm, jaw as in the picture), then press Enter. ")
    raw = arm.raw()                                 # LeRobot degrees, before any calibration
    calibration = load_cal()                        # keeps the existing signs and grip_flip
    # in this pose every sim joint is 0, so solving 0 = sign * radians(raw) + offset gives each offset
    calibration["offset"] = list(-np.array(calibration["sign"]) * np.radians(raw[:5]))
    with open(CAL_JSON, "w") as file:
        json.dump(calibration, file, indent=1)
    print("LeRobot degrees in the zero pose:", np.round(raw[:5], 1), f"\nsaved offsets (rad) to {CAL_JSON}:",
          np.round(calibration["offset"], 3), "\nNext: mjpython real.py mirror, to check each joint's direction.")
    arm.close()


MAT_EDGE = scene.MAT_CENTER[0] - scene.MAT_HALF[0]     # the mat's near edge (x, sim frame): 7.9 cm past the base axis
TOUCH_SPOTS = [(6, 0), (16, 0), (6, -12), (16, -12), (11, -6), (11, 6)]   # cm from the mat's near edge / centre line


def fit_offsets(joint_readings, targets, iters=60):
    """Corrections to the offsets of the first 4 joints that put the tip on the touched spots (least squares).

    joint_readings: joint angles read while touching; targets: the true tip positions (sim frame). Hand-held zero
    poses are a few degrees off; spots touched with the tip pin the offsets down to the policy's accuracy needs
    (~1 cm). Returns (corrections (4,) rad, tip errors before (n, 3), tip errors after (n, 3)) in m."""
    kin = Kin()
    # residuals: tip position predicted by forward kinematics (with offset corrections c) minus the true spot
    residuals = lambda corr: np.concatenate([kin(joint_angles + np.r_[corr, 0, 0])[0] - target
                                             for joint_angles, target in zip(joint_readings, targets)])
    corrections = np.zeros(4)                       # pan, shoulder lift, elbow, wrist flex (rad)
    # Gauss-Newton: linearise the residuals (numerical Jacobian J), solve for the step that best cancels them
    # (J: how each residual changes per radian of each correction, found by nudging one correction by 1e-5 at a time)
    for _ in range(iters):
        residual = residuals(corrections)
        J = np.column_stack([(residuals(corrections + 1e-5 * nudge) - residual) / 1e-5 for nudge in np.eye(4)])
        # solves the "normal equations" (J^T J) step = J^T r: the least-squares step for the linearised problem
        # tiny damping keeps the solve well-posed
        corrections -= np.linalg.solve(J.T @ J + 1e-6 * np.eye(4), J.T @ residual)
    return corrections, residuals(np.zeros(4)).reshape(-1, 3), residuals(corrections).reshape(-1, 3)


def cmd_touch(args):
    """`real.py touch`: touch marked mat spots with the limp arm, then refine the joint offsets by least squares."""
    arm = RealArm(args.port, args.id, limp=True)
    print("Mark these spots on the mat (cm forward of its near edge, cm left of its centre line; negative = right).\n"
          "For each: close the jaw, rest the point between the jaw tips on the mark, hold still, press Enter.\n"
          "Vary the gripper's tilt between spots. The mat must sit where the sim has it (near edge 7.9 cm in front\n"
          "of the base axis, centred on it).")
    joint_readings, targets = [], []
    for fwd, left in TOUCH_SPOTS:
        input(f"  spot {fwd:+.0f} fwd, {left:+.0f} left: touch it and press Enter ")
        joint_readings.append(arm.read())
        targets.append(np.array([MAT_EDGE + fwd / 100, left / 100, scene.MAT_TOP]))
    arm.close()
    with open(os.path.join(HERE, "touch_points.json"), "w") as file:   # raw readings: refit later if a spot was off
        json.dump({"spots_cm": TOUCH_SPOTS, "q": [list(joint_angles) for joint_angles in joint_readings],
                   "offset_used": load_cal()["offset"]}, file, indent=1)
    corrections, before, after = fit_offsets(joint_readings, targets)
    for (fwd, left), err_before, err_after in zip(TOUCH_SPOTS, before, after):
        print(f"  {fwd:+3.0f},{left:+4.0f}: error {100 * np.linalg.norm(err_before):4.1f} cm -> "
              f"{100 * np.linalg.norm(err_after):4.1f} cm")
    rms = 100 * np.sqrt((after ** 2).sum(1).mean())     # root-mean-square tip error over the spots (cm)
    print(f"offset corrections (deg) pan/lift/elbow/wrist: {np.degrees(corrections).round(1)}; "
          f"remaining error {rms:.1f} cm rms")
    if rms > 1.5 and not input("That's large (a spot touched wrong?). Save anyway? [y/N] ").lower().startswith("y"):
        return
    calibration = load_cal()
    calibration["offset"] = list(np.array(calibration["offset"]) + np.r_[corrections, 0])   # wrist roll unchanged
    with open(CAL_JSON, "w") as file:
        json.dump(calibration, file, indent=1)
    print(f"saved to {CAL_JSON}. Check with mirror: touching a spot should read within ~1 cm.")


def cmd_mirror(args):
    """`real.py mirror`: the limp arm's readings drive a sim viewer, to check the calibration's signs and offsets."""
    import mujoco.viewer
    arm = RealArm(args.port, args.id, limp=True)
    data = mujoco.MjData(MODEL)
    kin = Kin()
    print("Move the arm by hand. The sim arm should move the same way; if a joint turns the opposite way, flip its "
          "sign in real_cal.json (then re-run zero).\nThe tip position is printed: touch the tip to a point on the "
          "mat to check the frame. Close the viewer to stop.")
    # passive viewer: we set the sim's joint angles ourselves (no physics), so it mirrors the real arm's pose
    with mujoco.viewer.launch_passive(MODEL, data) as viewer:
        while viewer.is_running():
            joint_angles = arm.read()               # through the calibration: a wrong sign or offset shows up here
            data.qpos[:6] = joint_angles
            mujoco.mj_forward(MODEL, data)
            viewer.sync()
            tip = kin(joint_angles)[0]
            fwd, left = 100 * (tip[:2] - PAN_XY)
            print(f"\rq {' '.join(f'{angle:+.2f}' for angle in joint_angles)} | tip {fwd:5.1f} fwd {left:5.1f} left "
                  f"{100 * (tip[2] - scene.MAT_TOP):5.1f} above mat (cm)", end="", flush=True)
            time.sleep(1 / 30)
    arm.close()


def main():
    """Command line: real.py run | zero | touch | mirror (see the module docstring)."""
    global SPEED, ARM_TORQUE, STEPS    # set from --speed / --torque / --steps below
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="cmd", required=True)
    for name in ("run", "zero", "touch", "mirror"):
        subparser = subparsers.add_parser(name)
        subparser.add_argument("--port", help="from lerobot-find-port, e.g. /dev/tty.usbmodem5A7A0123451")
        subparser.add_argument("--id", default="lab_follower", help="the --robot.id used with lerobot-calibrate")
    run_parser = subparsers.choices["run"]
    run_parser.add_argument("--sim", action="store_true", help="MuJoCo arm instead of the real one")
    run_parser.add_argument("--vial", type=float, nargs=3, metavar=("FWD_CM", "LEFT_CM", "CAP_DEG"))
    run_parser.add_argument("--camera", help="'sim' (rendered C920) or a camera index, e.g. 0")
    run_parser.add_argument("--policy", default="policy-tracked", help="folder (in lift/) with model.zip + vecnormalize.pkl")
    run_parser.add_argument("--episodes", type=int, default=1)
    run_parser.add_argument("--seed", type=int, default=10_000,
                            help="sim: first vial pose (10000+ were never trained on)")
    run_parser.add_argument("--speed", type=float, default=SPEED, help="loop speed as a fraction of training's 60 Hz")
    run_parser.add_argument("--torque", type=float, default=ARM_TORQUE, help="arm servos' torque cap, 0-1")
    run_parser.add_argument("--steps", type=int, default=STEPS, help="policy steps per episode; trained 450")
    run_parser.add_argument("--max-delta", type=float, default=MAX_DELTA,
                            help="max target change per step (rad); trained 0.05")
    run_parser.add_argument("--floor", type=float, help="lowest tip target height (m). Off by default: the policy aims "
                            "the tip 3-17 cm below the mat while grasping (pressing is how the position servos squeeze), "
                            "and any floor cut sim success from 93 to 60-80 %%")
    run_parser.add_argument("--truth", action="store_true", help="sim: give the policy the true vial pose every step")
    run_parser.add_argument("--retry", action="store_true", help="let the policy try again after a missed grasp")
    run_parser.add_argument("--video", action="store_true",
                            help="sim: save a video of every episode, not just the first")
    args = parser.parse_args()
    if args.cmd == "run":
        SPEED, ARM_TORQUE, STEPS = args.speed, args.torque, args.steps
    if not (args.cmd == "run" and args.sim) and not args.port:
        parser.error("--port is needed for the real arm (lerobot-find-port)")
    {"run": cmd_run, "zero": cmd_zero, "touch": cmd_touch, "mirror": cmd_mirror}[args.cmd](args)


if __name__ == "__main__":
    main()
