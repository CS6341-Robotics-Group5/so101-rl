"""Vial pick-and-place into the rack.

How this fits: this file is the task itself. Pipeline: scene (scene.py builds the MuJoCo world) -> PlaceEnv (here)
-> scripted demo (scripted_place, here) -> behaviour cloning (imitate.py, lift_and_place/robust_bc.py) -> policy-slow/ -> tracked and
real-arm evaluation (tracked_place.py, real_place.py). Key ideas for a newcomer:
- Gymnasium env: reset() starts an episode and returns the first observation; step(action) advances one control
  step and returns (observation, reward, terminated, truncated, info). terminated = the task ended (here: placed);
  truncated = time ran out (600 steps = 10 s).
- Reward: place_reward is "staged shaping" (partial credit for each sub-goal, so RL gets a signal long before the
  first success), and success pays a one-time sparse reward PLACED. The final policy is copied from the script
  (behaviour cloning), so the reward now mainly serves as a progress signal and for evaluation; RL runs 1-10 used it.
- MuJoCo terms: a "freejoint" body (the vial, the rack) can move and rotate freely, its pose in 7 qpos numbers
  (xyz + quaternion); a "site" is a named point/frame on a body (gripperframe = the tip between the jaws);
  "contacts" are the touching geom pairs the physics found this step.
- Inverse kinematics (IK): solving for joint angles that put the tip at a wanted position/orientation.
"""
import os

import gymnasium as gym
import mujoco
import numpy as np

from so101 import sampler, scene
from so101.env import MAX_DELTA, SUBSTEPS
from so101.lift import (LIFT_STILL, MAX_R, PAN_XY, SETTLE, SMOOTH, LiftEnv, ik, is_airborne, is_grasped, lift_obs,
                        lying_quat, vial_contacts, vial_low_end, vial_pose)

RACK_TOP = scene.MAT_TOP + scene.RACK_H    # the rack is 7.9 cm tall (scene.py)
SLOT_FLOOR = scene.MAT_TOP + scene.RACK_FLOOR   # top of its 4 mm base plate
SLOTS = np.array([[0.03, 0.03], [0.09, 0.03], [0.03, 0.09], [0.09, 0.09]])   # slot centers, from the rack's corner
# Where scenes come from (sample_place): the vial anywhere on the mat within reach (MAX_R), any heading; the rack
# anywhere on the mat, turned up to RACK_YAW, with the target slot SLOT_REACH from the pan axis. The hand-written
# script places 69-77 % with the slot 22-31 cm out but 0-30 % closer in (the arm folds holding the upright vial), so
# closer slots are left out. RACK_YAW stays inside what vision.detect_rack measures well (6 deg).
SLOT_REACH = (0.22, 0.31)
RACK_YAW = np.radians(5)
VIAL_GAP = 0.02       # the lying vial at least 2 cm clear of the rack
UP = np.array([0.0, 0.0, 1.0])
SIDES = (-1,)         # wrist orientation: jaw y points toward the vial's base, so once upright the wrist-camera holder
                      # (3-9 cm along the jaw's -y) rides above the grip instead of hanging past the vial's bottom. With
                      # both sides (1, -1) the gripper pressed on the rack in 61 % of scenes (up to 57 N); with -1 only,
                      # 24 % (holder alone 8 %), placed 77 % either way (100 scenes, 2026-11-16). It turns wrist_roll to
                      # about +2.77 rad: the real servo must be calibrated with its range centred on the sim's zero.
GRIP_ALONG = 0.035    # grip the vial 3.5 cm from its center, toward the cap
GRIP_LOW = 0.005      # ... this far below its centre line (the jaws wrap more of it)
GRIP_OPEN = 0.8       # jaw opening while approaching (rad)
GRIP_SIDE = -0.004    # aim 4 mm toward the moving jaw (along the tip's -z). Only the moving jaw opens, so a camera
                      # error toward the fixed jaw put that jaw on top of the vial and the grip didn't hold. With the
                      # 5 mm / 3 deg detection error the script placed 75 % at 0, 83 % here (85 % without error)
SLOT_TOL = 0.015      # success: vial center within 1.5 cm of the slot center (xy) ...
DEPTH_OK = 0.03       # ... its lower end at least 3 cm below the rack top ...
UPRIGHT_OK = 0.9      # ... cap up (axis z >= 0.9) ...
RACK_MOVED = 0.01     # ... and the target slot moved less than 1 cm (no shoving the rack under the vial)
PLACED = 1000.0       # success ends the episode with this one-time reward. Holding the vial in the slot pays up to
                      # 7 per step (~350 forever at gamma 0.98); letting go pays ~4.5 per step for the 5-16 steps
                      # it takes to settle. At 400, letting go won by only ~20 % and a PPO fine-tune drifted to holding.
RELEASE_UP = 0.03     # let go with the vial's bottom 3 cm above the slot floor (4.5 cm into the 7.5 cm hole). With the
                      # holder on top (SIDES) the script can go this low: placed 79 % (1.5 cm: 77 %, 100 scenes). The
                      # old wrist side needed 7 cm (holder hanging below the vial), and the copies of that scored 50-60 %.
HOVER = 0.03          # the 'down' reward starts 3 cm above the rack top
SCRIPT_T = 16.0       # head starts stop the hand-written motion at a random moment up to here (s);
                      # scripted_hover is within 1.5 cm of the slot from ~8.2 s and done at 10.4 s, so about half start
                      # at or over the slot. At 11.5 (a third), run 7 never learned to stay there: it carried the vial away.


def place_rack(model, data, corner, yaw=0.0):
    """Put the rack on the mat with its corner at (x, y), turned yaw (rad) about that corner."""
    scene.place_free_body(model, data, "rack", [*corner, scene.MAT_TOP], [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])


def slot_xy(data, slot_index):
    """Center (x, y) of slot slot_index (0-3), in metres, world frame. Follows the rack if it gets pushed or turned."""
    rack = data.body("rack")
    # xpos / xmat: the rack body's world position and 3x3 rotation, as computed by the last physics step
    return (rack.xpos + rack.xmat.reshape(3, 3) @ [*SLOTS[slot_index], 0])[:2]


def ik_axis(model, pos, axis, start_joints, iters=300):
    """Joint angles putting the tip at pos with the jaws' y-axis (the vial's axis while held) along axis.

    Like lift.ik, but only that one direction is asked for, so the approach direction is free.
    pos is in metres (world frame), axis a unit vector, start_joints the 6 joint angles (rad) to start from.
    Returns (q, error): error is in m, plus 1 cm per 0.1 of axis mismatch."""
    scratch = mujoco.MjData(model)      # scratch copy of the state: IK must not disturb the live simulation
    tip = model.site("gripperframe").id
    joint_angles = np.array(start_joints, dtype=float)
    # position / rotation Jacobians: 3 rows (x, y, z), one column per degree of freedom (model.nv)
    jac_pos, jac_rot = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    for _ in range(iters):              # iterative IK: nudge the joints toward the goal, repeat
        scratch.qpos[:6] = joint_angles
        mujoco.mj_kinematics(model, scratch)  # joint angles -> body/site positions (no physics, no time step)
        mujoco.mj_comPos(model, scratch)      # needed before mj_jacSite
        err_p = pos - scratch.site_xpos[tip]
        # rotation that would align jaw y with axis (column 1 of the tip's rotation matrix = its y-axis)
        err_r = np.cross(scratch.site_xmat[tip].reshape(3, 3)[:, 1], axis)
        mujoco.mj_jacSite(model, scratch, jac_pos, jac_rot, tip)   # Jacobian: tip motion per unit joint motion
        jacobian = np.vstack([jac_pos[:, :5], jac_rot[:, :5]])    # the 5 arm joints; the gripper doesn't move the tip
        # damped least squares: the joint step that best cuts the error; 1e-4 keeps it stable near singularities
        joint_step = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 1e-4 * np.eye(6),
                                                  np.concatenate([err_p, 0.5 * err_r]))
        joint_angles[:5] = np.clip(joint_angles[:5] + joint_step, model.jnt_range[:5, 0], model.jnt_range[:5, 1])
    scratch.qpos[:6] = joint_angles
    mujoco.mj_kinematics(model, scratch)
    jaw_y = scratch.site_xmat[tip].reshape(3, 3)[:, 1]
    return joint_angles, float(np.linalg.norm(pos - scratch.site_xpos[tip]) + 0.1 * np.linalg.norm(jaw_y - axis))


def touches_robot(model, data):
    """True when the vial touches any part of the robot (it hasn't been let go)."""
    robot = model.body("base").id
    # body_rootid: the top of each body's tree; every robot link hangs under "base"
    return any(model.body_rootid[body] == robot for body in vial_contacts(model, data))


def is_placed(model, data, slot_index, start_slot_xy):
    """Success: vial released, upright cap up, inside slot slot_index, still, and the slot (at episode start:
    start_slot_xy) not moved."""
    pos, axis = vial_pose(model, data)   # vial centre (m) and its unit axis pointing toward the cap
    slot = slot_xy(data, slot_index)
    speed = np.linalg.norm(data.joint("vial0_free").qvel[:3])   # the vial freejoint's linear velocity (m/s)
    # every piece must hold at once: let go, cap up, centred, deep enough, at rest, rack not shoved
    return bool(not touches_robot(model, data) and axis[2] >= UPRIGHT_OK
                and np.linalg.norm(pos[:2] - slot) < SLOT_TOL and vial_low_end(model, data) <= RACK_TOP - DEPTH_OK
                and speed < LIFT_STILL and np.linalg.norm(slot - start_slot_xy) < RACK_MOVED)


def vial_bottom(model, data):
    """The center of the vial's lower end (3D point): where it touches the slot floor when placed."""
    pos, axis = vial_pose(model, data)
    ends = [pos + axis * (scene.VIAL_L / 2 + 0.0166), pos - axis * scene.VIAL_L / 2]   # cap end (+cap length), base
    return min(ends, key=lambda end: end[2])   # the lower of the two (smaller z)


def _driver(model, data, record):
    """sim(seconds) runs physics; glide(q, seconds) moves the arm targets to q in small steps.

    data.ctrl holds the actuator targets: position servos, so each entry is a joint angle (rad) the motor pulls
    toward. The script only ever sets targets and lets physics run; it never sets joint angles directly."""
    def sim(seconds):                   # physics runs at 240 steps per second; the actuators chase data.ctrl
        for step in range(int(seconds * 240)):
            mujoco.mj_step(model, data)   # advance the physics by one timestep (1/240 s)
            if record and step % 8 == 0:
                record(data)

    def glide(joint_targets, seconds):  # ramp the 5 arm targets (not the gripper) so the arm doesn't jerk
        start_targets = data.ctrl[:5].copy()
        n_steps = max(int(seconds / 0.05), 1)   # one target update every 50 ms
        for fraction in np.linspace(0, 1, n_steps + 1)[1:]:
            data.ctrl[:5] = start_targets + fraction * (joint_targets[:5] - start_targets)
            sim(seconds / n_steps)
    return sim, glide


def scripted_hover(model, data, slot_index, record=None):
    """Hand-written (no RL): grip the lying vial toward its cap, lift it high, turn it upright (cap up), and carry
    it until its lower end is 3 cm above slot slot_index. Returns (s, q, aim) for scripted_place to finish with:
    the chosen wrist side (+1/-1), the last joint angles, and the corrected xy aim point.

    record(data) is called every 8 physics steps (e.g. to grab video frames).
    Steps: choose a grasp pose by IK -> open -> approach from above -> descend -> close -> lift -> turn upright ->
    carry over the slot -> correct the aim using where the vial really is."""
    sim, glide = _driver(model, data, record)
    pos, axis = vial_pose(model, data)
    flat_axis = np.array([axis[0], axis[1], 0.0])   # the lying vial's direction (toward the cap), flattened to the mat
    flat_axis /= np.linalg.norm(flat_axis)
    down = np.array([0.0, 0.0, -1.0])
    goal = pos + GRIP_ALONG * flat_axis + [0, 0, -GRIP_LOW]   # grip point: 3.5 cm toward the cap, a bit below centre
    z_turn = RACK_TOP + 0.04 + scene.VIAL_L / 2 + GRIP_ALONG      # tip height that keeps the upright vial clear
    options = []
    for side in SIDES:                  # two wrist orientations, 180 deg apart: keep the one that can also turn cap-up
        # tip frame as a rotation matrix (columns = the tip's x, y, z axes in world): x points down, jaw y along vial
        rotation = np.column_stack([down, side * flat_axis, np.cross(down, side * flat_axis)])
        grip_point = goal + GRIP_SIDE * rotation[:, 2]  # shifted toward the moving jaw: see GRIP_SIDE
        joints, err, ik_data = ik(model, grip_point, rotation, [0, -0.5, 0.5, 1.2, 0, 0])      # grasp pose
        # upright pose (jaw y = cap direction pointing up), tried from 3 starting guesses since IK can get stuck
        q_turn, err_turn = min((ik_axis(model, np.array([*pos[:2], z_turn]), side * UP, guess)
                                for guess in (joints, np.zeros(6), [0, -1, 1, 0, 1.5, 0])),
                               key=lambda result: result[1])
        # score: IK errors, and prefer the wrist camera higher up (out of the way); ik_data is IK's posed scratch state
        options.append((100 * (err + err_turn) - ik_data.geom("camera_box2").xpos[2], side, rotation, joints, q_turn,
                        grip_point))
    _, side, rotation, grasp_joints, q_turn, goal = min(options, key=lambda option: option[0])
    move = lambda height: ik(model, goal + [0, 0, height], rotation, grasp_joints)[0]   # grasp pose raised by height

    data.ctrl[5] = GRIP_OPEN            # open, approach from above, close (ctrl[5] is the gripper's jaw target, rad)
    sim(0.5)
    glide(move(0.06), 1.0)              # 6 cm above the grip point
    for height in np.linspace(0.05, 0, 6):   # descend straight down in 1 cm steps
        data.ctrl[:5] = move(height)[:5]
        sim(0.15)
    sim(0.3)
    data.ctrl[5] = -0.17                # close: target past the vial's width, so the jaw squeezes it
    sim(0.7)
    glide(move(0.17), 1.5)              # straight up, high above everything
    here = vial_pose(model, data)[0][:2]
    glide(q_turn, 1.5)                  # turn upright, cap up, where it was picked
    sim(0.3)
    slot = slot_xy(data, slot_index)
    z_hi = RACK_TOP + 0.03 + scene.VIAL_L / 2 + GRIP_ALONG          # vial bottom 3 cm above the rack
    joints = q_turn
    # carry along a straight line in space (in joint space it swings into the rack): 10 IK waypoints along the line
    for fraction in np.linspace(0, 1, 11)[1:]:
        joints, _ = ik_axis(model, np.array([*(here + fraction * (slot - here)), z_hi]), side * UP, joints)
        glide(joints, 0.15)
    sim(0.5)
    aim = slot.copy()
    for _ in range(3):                  # the vial sits a few mm off the tip: aim by where the vial really is
        aim += slot - vial_pose(model, data)[0][:2]   # shift the aim by the vial's remaining xy miss
        joints, _ = ik_axis(model, np.array([*aim, z_hi]), side * UP, joints)
        glide(joints, 0.3)
        sim(0.3)
    return side, joints, aim


def scripted_place(model, data, slot_index, record=None):
    """scripted_hover, then lower the vial into slot slot_index, let go, and back away.

    This is the "expert" that behaviour cloning (imitate.py) copies."""
    side, joints, aim = scripted_hover(model, data, slot_index, record)
    sim, glide = _driver(model, data, record)
    # tip height = vial bottom RELEASE_UP above the floor + half the vial + the grip offset along it
    joints, _ = ik_axis(model, np.array([*aim, SLOT_FLOOR + RELEASE_UP + scene.VIAL_L / 2 + GRIP_ALONG]), side * UP, joints)
    glide(joints, 1.0)                  # lower it just into the hole, then let it drop
    sim(0.3)
    data.ctrl[5] = 0.8                  # let go
    sim(0.5)
    joints, _ = ik_axis(model, np.array([*aim, RACK_TOP + 0.08 + scene.VIAL_L / 2 + GRIP_ALONG]), side * UP, joints)
    glide(joints, 0.7)                  # back away upward
    sim(1.0)


def rack_frame(points, corner, yaw):
    """Points (n x 2, world) in the rack's frame: (0, 0) its near-right corner, (0.12, 0.12) the far-left one."""
    cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
    # shift to the corner, then undo the yaw (row vectors times the 2D rotation matrix = rotate by -yaw)
    return (np.asarray(points) - corner) @ np.array([[cos_yaw, -sin_yaw], [sin_yaw, cos_yaw]])


def sample_place(rng, q_low, q_high):
    """Place scene: a lying vial, the rack and a target slot (see SLOT_REACH). Rejection sampling: draw until the
    vial is reachable, the slot is in range and the vial is clear of the rack."""
    # randomising the scene each episode makes the policy learn the task, not one fixed layout
    mat_low = np.array(scene.MAT_CENTER) - scene.MAT_HALF    # mat corners (x, y), metres
    mat_high = np.array(scene.MAT_CENTER) + scene.MAT_HALF
    while True:
        xy = rng.uniform(mat_low + 0.03, mat_high - 0.03)       # vial centre
        heading = rng.uniform(-np.pi, np.pi)                    # vial direction on the mat (rad)
        corner, yaw, slot_index = (rng.uniform(mat_low + 0.005, mat_high - 0.125), rng.uniform(-RACK_YAW, RACK_YAW),
                                   int(rng.integers(4)))       # the 12 cm rack must fit on the mat
        cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
        slot = corner + np.array([[cos_yaw, -sin_yaw], [sin_yaw, cos_yaw]]) @ SLOTS[slot_index]   # slot in world xy
        # PAN_XY: where the arm's base rotation (pan) axis meets the mat; distances from it = reach
        if np.linalg.norm(xy - PAN_XY) > MAX_R or not SLOT_REACH[0] <= np.linalg.norm(slot - PAN_XY) <= SLOT_REACH[1]:
            continue
        # 5 points along 13.4 cm of the vial, expressed in the rack's frame, where the rack is the square 0..0.12
        vial_points = rack_frame(xy + np.outer(np.linspace(-0.067, 0.067, 5), [np.cos(heading), np.sin(heading)]),
                                 corner, yaw)
        gap = np.maximum(np.maximum(-vial_points, vial_points - 0.12), 0)   # outside distance to the rack, per point
        if np.linalg.norm(gap, axis=1).min() >= VIAL_GAP:
            break
    return {"vial_pos": np.array([*xy, scene.MAT_TOP + 0.02]), "vial_quat": lying_quat(heading),
            "q_start": np.clip(sampler.HOME + rng.uniform(-0.1, 0.1, 6), q_low, q_high),
            "rack_pos": corner, "rack_yaw": yaw, "slot": slot_index}


def place_reward(tip, vial_pos, vial_axis, rise, grasped, held, slot, depth, vial_speed):
    """Staged, each stage 0..1: reach (the grip point 3.5 cm toward the cap), grasp, lift (held, off the mat), upright (cap up), over the slot,
    on target (precisely), down into it; minus a cost for moving the vial fast. (The success reward PLACED replaces all of this;
    the env adds the smooth-action cost.)

    Once the vial is upright within 1.5 cm of the slot ("lined up"), the lift stage counts as done, and
    "down" grows all the way from 3 cm above the rack to the slot floor. Otherwise every step down from
    the hover point would cost lift reward and earn nothing, and the policy just hovers (run 1).
    "Upright" needs the vial gripped, not "held off everything": with "held", brushing the rack rim on the
    way in cost ~2 per step, so the policy kept the vial 10 cm above the rack (run 2).
    Reach aims at the grip point, not the center: gripped in the middle, too little vial hangs below the jaws
    to go 3 cm into the slot before the gripper meets the rack (run 3).
    "On target" (once lined up) is sharp: about 1 only with the vial's bottom within ~2 mm of the slot center and
    a lean under ~2 deg. The slot fits a lean of ~7 deg and ~4 mm off center; "over" barely tells 10 mm from 1 mm,
    so run 4 stalled at the rim, wedged (leaning 7-8 deg) or 10 mm off."""
    # 1 - tanh(k * distance) is the usual shaping curve: 1 at the goal, falling smoothly to 0 farther away.
    # Multiplying a stage by an earlier one (e.g. "* upright") pays it only once that earlier stage is reached.
    dxy = np.linalg.norm(vial_pos[:2] - slot)              # horizontal distance vial centre -> slot centre (m)
    lined_up = dxy < SLOT_TOL and vial_axis[2] >= UPRIGHT_OK
    in_slot = dxy < SLOT_TOL and depth > 0                  # depth: how far the lower end is below the rack top
    reach = 1 - np.tanh(10 * np.linalg.norm(tip - (vial_pos + GRIP_ALONG * vial_axis)))   # grip toward the cap
    lift = 1.0 if lined_up else np.tanh(max(rise, 0.0) / 0.05) * held     # ~1 once raised 5+ cm off the mat
    upright = max(vial_axis[2], 0.0) * (grasped or in_slot)    # gripped: brushing the rack doesn't cancel it
    over = (1 - np.tanh(10 * dxy)) * upright                   # coarse: horizontally near the slot, while upright
    down = np.clip((depth + HOVER) / (HOVER + RACK_TOP - SLOT_FLOOR), 0, 1) * lined_up   # 0 at hover .. 1 at floor
    bottom = vial_pos[:2] - vial_axis[:2] * scene.VIAL_L / 2          # what has to fit into the slot
    tilt = np.arccos(np.clip(vial_axis[2], -1, 1))                    # angle from vertical (rad)
    on_target = (1 - np.tanh(np.linalg.norm(bottom - slot) / 0.004)) * (1 - np.tanh(tilt / 0.05)) * lined_up
    # grasped (a bool) counts as 0 or 1; the speed cost discourages flinging the vial
    return float(reach + grasped + lift + upright + over + on_target + down - np.tanh(vial_speed))


def place_obs(qpos, qvel, tip, vial_pos, vial_axis, prev_action, slot_top, progress):
    """Lift's 30 values + the target slot's top center (3) + slot - vial (3) + the episode's progress, 0 to 1 (1)
    = 37. Progress tells a policy copied from the hand-written version where in the sequence it is: without it,
    copies trained the same way scored 0-83 % (they can't tell "hold still here" from "move on"), with it 83-89 %.

    The observation is everything the policy (the neural network choosing actions) sees each step. It must be
    computable on the real arm too: tracked_place.py and real_place.py rebuild it from sensors with this function."""
    return np.concatenate([lift_obs(qpos, qvel, tip, vial_pos, vial_axis, prev_action),
                           slot_top, slot_top - vial_pos, [progress]]).astype(np.float32)


def rel_obs(qpos, qvel, tip, vial_pos, vial_axis, prev_action, slot_top, progress):
    """place_obs with no position measured from the robot's base: joints (6) + joint speeds (6) + tip->vial (3) +
    vial axis (3) + vial->slot (3) + tip->slot (3) + last action (6) + progress (1) = 31.
    Same arguments as place_obs, two sources: sim truth in training; on the real arm the tip the wall camera sees
    (wrist board, not the servos' FK), the vial and the slot, all through one camera model. The servos' error and
    the camera pose's error then mostly cancel in the gaps (real_place.seen_scene, lift_and_place/test_rel_obs.py)."""
    return np.concatenate([qpos, qvel, vial_pos - tip, vial_axis, slot_top - vial_pos, slot_top - tip, prev_action,
                           [progress]]).astype(np.float32)


# ponytail: one env var switches every env (PlaceEnv, tracked_place's) and every Pool worker, which re-import this
# module; a policy must be run with the same setting it was trained with (31 inputs vs 37)
OBS = rel_obs if os.environ.get("SO101_OBS") == "rel" else place_obs


class _StopScript(Exception):
    """Raised inside the scripted motion to stop it at a chosen moment (PlaceEnv's head start)."""


class PlaceEnv(LiftEnv):
    """Pick up the lying vial and stand it, cap up, in a target slot of the rack. Builds on LiftEnv."""

    def __init__(self, render_mode=None, episode_steps=600, pregrasp=0.0, prescript=0.0):
        super().__init__(render_mode, episode_steps, pregrasp)
        self.prescript = prescript        # fraction of episodes that start partway through the scripted motion
        # tells RL libraries the observation's shape; the action space (6 values in -1..1) comes from the parent env
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (31 if OBS is rel_obs else 37,), np.float32)

    def _obs(self):
        """The observation (OBS: place_obs, or rel_obs with SO101_OBS=rel) from the simulator's true state."""
        data = self.data
        pos, axis = vial_pose(self.model, data)
        top = np.array([*slot_xy(data, self.slot), RACK_TOP])
        # the true simulator state; the real arm only has estimates of pos/axis (see tracked_place.py)
        # qadr / vadr: where the arm's joints sit in qpos (angles) and qvel (angular velocities)
        return OBS(data.qpos[self.qadr], data.qvel[self.vadr], data.site_xpos[self.tip], pos, axis,
                         self.prev_action, top, self.t / self.episode_steps)

    def reset(self, seed=None, options=None):
        """Start an episode: random scene (or one given in options), let it settle, maybe give a head start."""
        gym.Env.reset(self, seed=seed)    # seeds self.np_random: the same seed always gives the same scene
        mujoco.mj_resetData(self.model, self.data)
        scene_config = sample_place(self.np_random, self.lo, self.hi)   # lo / hi: the servo targets' range (rad)
        # options={"scene": {...}} replaces parts of the random scene: vial_pos, vial_quat, rack_pos, rack_yaw, slot.
        # This is how a logged real-world failure gets rebuilt in sim (fail2sim.py)
        scene_config = {**scene_config, **((options or {}).get("scene") or {})}
        self.data.qpos[self.qadr] = scene_config["q_start"]   # arm starts at rest: joint angles = motor targets
        self.data.ctrl[:] = scene_config["q_start"]
        place_rack(self.model, self.data, scene_config["rack_pos"], scene_config.get("rack_yaw", 0.0))
        # freejoint: xyz+quat
        self.data.qpos[self.vial_adr:self.vial_adr + 7] = [*scene_config["vial_pos"], *scene_config["vial_quat"]]
        mujoco.mj_step(self.model, self.data, nstep=SETTLE)     # let the vial and the rack land
        self.z0 = vial_low_end(self.model, self.data)          # resting height: reward's "rise" is from here
        self.slot = scene_config["slot"]
        self.slot0 = slot_xy(self.data, self.slot).copy()      # to detect the rack being shoved (RACK_MOVED)
        roll = self.np_random.random()    # head starts (RL training only) put the agent past the hard early stages
        if roll < self.pregrasp:
            self._start_grasped()
        elif roll < self.pregrasp + self.prescript:
            self._start_on_script()
        self.prev_action = np.zeros(6)
        self.t = 0
        return self._obs(), {}

    def _start_on_script(self):
        """Head start: play the hand-written pick-and-place and stop it at a random moment before it lowers the
        vial: still approaching, gripped, lifting, turning, carrying, lining up, or hovering over the slot. Runs 4
        and 6 almost never got from "holding the lying vial" to "upright over the slot" on their own (0-1 of 30),
        and the two fixed head starts (gripped, or already over the slot) skipped exactly that middle part."""
        model, data = self.model, self.data
        t_stop = data.time + self.np_random.uniform(0.5, SCRIPT_T)   # data.time: simulated seconds

        def stop(sim_data):
            if sim_data.time >= t_stop:
                raise _StopScript

        try:                              # the record hook doubles as an exit: raising unwinds the script mid-motion
            scripted_hover(model, data, self.slot, record=stop)
        except _StopScript:
            pass

    def step(self, action):
        """One policy step (1/60 s): apply the action, run physics, score it. Returns the Gymnasium 5-tuple."""
        action = np.clip(action, -1, 1)
        # the action nudges each joint target by up to MAX_DELTA (not an absolute angle): smooth, bounded motion
        self.data.ctrl[:] = np.clip(self.data.ctrl + MAX_DELTA * action, self.lo, self.hi)
        mujoco.mj_step(self.model, self.data, nstep=SUBSTEPS)   # several physics steps per policy step (60 Hz policy)
        jerk = float(np.sum((action - self.prev_action) ** 2))  # action change, penalised below (SMOOTH)
        self.prev_action = action
        self.t += 1
        model, data = self.model, self.data
        pos, axis = vial_pose(model, data)
        grasped = is_grasped(model, data)          # both jaws touching the vial
        held = grasped and is_airborne(model, data)   # gripped and touching nothing else (off the mat)
        low = vial_low_end(model, data)            # height of the vial's lower end (m)
        slot = slot_xy(data, self.slot)
        speed = float(np.linalg.norm(data.joint("vial0_free").qvel[:3]))
        success = is_placed(model, data, self.slot, self.slot0)
        # sparse success bonus once, else the dense staged shaping; info carries diagnostics, not used for learning
        reward = PLACED if success else place_reward(data.site_xpos[self.tip], pos, axis, low - self.z0, grasped,
                                                     held, slot, RACK_TOP - low, speed)
        info = {"is_success": success, "grasped": grasped,
                "slot_dist": float(np.linalg.norm(vial_bottom(model, data) - [*slot, SLOT_FLOOR])),
                "in_slot": bool(np.linalg.norm(pos[:2] - slot) < SLOT_TOL and low < RACK_TOP)}
        return self._obs(), reward - SMOOTH * jerk, success, self.t >= self.episode_steps, info   # placed: episode ends
