"""Vial grasp-and-lift. Written by notebooks/03_lift.ipynb.

How this fits: the main task, step 2 of the pipeline (scene -> env -> training -> policy). LiftEnv reuses
ReachEnv's setup and action rule but changes the reset (a vial lying on the mat), the observation (where the vial
is) and the reward. It also has a hand-written grasp (inverse kinematics + a fixed script) to prove that a grasp
is physically possible before asking RL to discover one.

Key concepts for this file:
- Reward shaping: a reward of "1 only on success" is too rare for RL to ever stumble on. So the reward has
  stages (get close, then grasp, then lift), each adding a bit, to guide learning step by step.
- Success test: a strict yes/no check (grasped, off the mat, 5 cm up, held still), reported as info["is_success"].
  Training maximizes the reward; we judge the policy by its success rate.
- Contacts: after each physics step, MuJoCo lists every touching pair of geoms in data.contact. We read it to
  decide "grasped" and "airborne". That is sim-only knowledge the real robot doesn't have, so it goes into the
  reward but never the observation.
- Inverse kinematics (IK): finding joint angles that put the tip at a wanted position and orientation.
"""
import gymnasium as gym
import mujoco
import numpy as np

from so101 import sampler, scene
from so101.env import MAX_DELTA, SUBSTEPS, ReachEnv

SPAWN_X, SPAWN_Y = (0.18, 0.30), (-0.16, 0.02)   # right half of the mat
PAN_XY = np.array([0.0388, 0.0])                   # shoulder-pan axis, seen from above
MAX_R = 0.26          # top-down grasps are reachable only within this radius of the pan axis
LIFT_OK = 0.05        # success: the vial's lower end at least 5 cm above where it started
LIFT_STILL = 0.05     # ... and held steady: vial moving slower than 5 cm/s (no flinging)
SMOOTH = 0.1          # cost per step for changing the action: stops full-strength back-and-forth jitter
SETTLE = 60           # physics steps (0.25 s) to let the vial land after reset


def lying_quat(yaw):
    """Quaternion for a vial lying on its side: tip the cylinder 90 deg about y, then turn it by yaw."""
    # Quaternion (w, x, y, z) for turning angle a about a unit axis: (cos(a/2), sin(a/2) * axis).
    tip_over_quat = np.array([np.cos(np.pi / 4), 0, np.sin(np.pi / 4), 0])   # 90 deg (pi/2 rad) about y
    yaw_quat = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])            # yaw rad about z (vertical)
    quat = np.zeros(4)
    mujoco.mju_mulQuat(quat, yaw_quat, tip_over_quat)   # combine the two turns: tip over first, then yaw
    return quat


def vial_pose(model, data):
    """Vial center and its axis direction (unit vector along the cylinder, pointing to the cap)."""
    # xpos / xmat are the body's world position and 3x3 rotation, computed by MuJoCo each step.
    # Column 2 of xmat is the body's own z axis in world coordinates, i.e. the cylinder's long axis.
    body = data.body("vial0")
    return body.xpos.copy(), body.xmat.reshape(3, 3)[:, 2].copy()


def vial_low_end(model, data):
    """Height of the vial's lower end (body bottom or cap top, along its axis). Lifts are measured here:
    standing the vial on end raises its center ~5 cm while its lower end stays on the mat."""
    pos, axis = vial_pose(model, data)
    # Cap end: centre + half the body + the 16.6 mm cap. Other end: centre - half the body. [2] is the z (height).
    return min(pos[2] + axis[2] * (scene.VIAL_L / 2 + 0.0166), pos[2] - axis[2] * scene.VIAL_L / 2)


def ik(model, pos, rotation, start_joint_angles, iters=200):
    """Arm joint angles that put the tip at pos with orientation rotation (damped least squares on the 5 arm joints).

    pos: goal xyz (m). rotation: goal 3x3 rotation matrix (columns = the tip frame's x, y, z axes in the world).
    start_joint_angles: 6 angles (rad) to start the search from. iters: fixed number of refinement steps.
    Returns (joint angles, final position error in m, the scratch MjData posed at the answer).
    Works on its own MjData, so the simulation being controlled is never touched."""
    # Iterative IK: measure the tip's error, use the Jacobian (how the tip moves per small joint change)
    # to compute a joint step that shrinks the error, repeat.
    ik_data = mujoco.MjData(model)   # a private scratch state
    tip = model.site("gripperframe").id
    joint_angles = np.array(start_joint_angles, dtype=float)
    # nv = number of degrees of freedom in the whole scene (arm + every free body), so the Jacobians are wide.
    # Position / rotation Jacobians, one column per DoF.
    jac_pos, jac_rot = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    for _ in range(iters):
        ik_data.qpos[:6] = joint_angles   # the arm's 6 joints come first in qpos
        mujoco.mj_kinematics(model, ik_data)   # joint angles -> body and site poses (no physics, no time passes)
        mujoco.mj_comPos(model, ik_data)       # extra quantities mj_jacSite needs
        pos_error = pos - ik_data.site_xpos[tip]
        current_rotation = ik_data.site_xmat[tip].reshape(3, 3)   # site_xmat is stored flat (9 numbers)
        # rotation error as one 3-vector
        rot_error = 0.5 * sum(np.cross(current_rotation[:, i], rotation[:, i]) for i in range(3))
        mujoco.mj_jacSite(model, ik_data, jac_pos, jac_rot, tip)   # fills jac_pos and jac_rot in place
        # Keep the 5 arm joints; the gripper doesn't move the tip. Result: 6 rows (xyz + rotation) x 5 joints.
        jacobian = np.vstack([jac_pos[:, :5], jac_rot[:, :5]])
        # Damped least squares: the small 1e-4 term keeps the step from blowing up near awkward poses.
        # Rotation error is weighted by 0.5 so position matters more.
        joint_step = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 1e-4 * np.eye(6),
                                                  np.concatenate([pos_error, 0.5 * rot_error]))
        # jnt_range holds each joint's [min, max] in rad; never step outside them.
        joint_angles[:5] = np.clip(joint_angles[:5] + joint_step, model.jnt_range[:5, 0], model.jnt_range[:5, 1])
    return joint_angles, float(np.linalg.norm(pos_error)), ik_data


def vial_contacts(model, data):
    """Ids of the bodies the vial is touching right now."""
    # data.contact lists touching geom pairs (only the first ncon entries are valid); map each geom to its body.
    vial = model.body("vial0").id
    pair_bodies = model.geom_bodyid[data.contact.geom[:data.ncon]]          # (ncon, 2) body ids of each contact pair
    # For each pair: if one side is the vial, keep the other side; otherwise mark -1, then drop the -1s.
    return set(np.where(pair_bodies[:, 0] == vial, pair_bodies[:, 1],
                        np.where(pair_bodies[:, 1] == vial, pair_bodies[:, 0], -1))) - {-1}


def is_grasped(model, data):
    """True when the vial touches both the fixed jaw and the moving jaw (sim-only: used for reward, never observed)."""
    touching = vial_contacts(model, data)
    return model.body("gripper").id in touching and model.body("moving_jaw_so101_v1").id in touching


def is_airborne(model, data):
    """True when the vial touches nothing but the hand (gripper, jaws, camera mount): really off the mat.

    Without this, a vial tipped onto its cap or pivoted on one end would look "lifted" by its center height."""
    gripper = model.body("gripper").id
    # The "hand" = the gripper body plus its children and grandchildren in the body tree.
    hand = {body for body in range(model.nbody) if body == gripper or model.body_parentid[body] == gripper
            or model.body_parentid[model.body_parentid[body]] == gripper}
    return vial_contacts(model, data) <= hand   # set subset: every contact is with the hand


def grasp_pose(model, data):
    """Where the tip goes to grasp the resting vial: goal position, orientation (3x3 rotation), and joint angles.

    Pointing down with the jaws across the vial; of the two wrist orientations (180 deg apart) it picks
    the reachable one, then the one that keeps the wrist camera high."""
    pos, axis = vial_pose(model, data)
    flat_axis = np.array([axis[0], axis[1], 0.0])   # the vial's axis flattened onto the table
    flat_axis /= np.linalg.norm(flat_axis)   # back to unit length
    down = np.array([0.0, 0.0, -1.0])
    goal = pos + [0, 0, -0.005]             # tip slightly below the vial's center
    options = []
    for sign in (1, -1):   # the two wrist orientations, 180 deg apart
        # Columns of rotation are the tip frame's x, y, z axes in world coordinates: x points down, y along the vial.
        # z = x cross y completes a right-handed frame.
        rotation = np.column_stack([down, sign * flat_axis, np.cross(down, sign * flat_axis)])
        joint_angles, ik_error, ik_data = ik(model, goal, rotation, [0, -0.5, 0.5, 1.2, 0, 0])
        # Score: lower is better. IK error first (x100: 1 mm of error outweighs 10 cm of camera height),
        # then camera height.
        options.append((100 * ik_error - ik_data.geom("camera_box2").xpos[2], rotation, joint_angles))
    _, rotation, joint_angles = min(options, key=lambda option: option[0])
    return goal, rotation, joint_angles


def scripted_grasp(model, data, record=None):
    """Hand-written (no RL) grasp of a resting vial: open, approach from above, descend, close, lift 8 cm, hold 2 s.

    Returns the lift height (m) and whether the vial is still grasped at the end.
    record(data) is called every 8 physics steps (e.g. to grab video frames)."""
    # Setting ctrl only sets servo targets; sim() then runs physics so the arm actually gets there.
    def sim(seconds):
        """Run physics for this many simulated seconds, recording every 8th step if asked."""
        for step_index in range(int(seconds * 240)):   # 240 physics steps per simulated second
            mujoco.mj_step(model, data)   # advance physics by one timestep (1/240 s)
            if record and step_index % 8 == 0:
                record(data)
    start_height = vial_pose(model, data)[0][2]   # vial centre's z before the grasp
    goal, rotation, grasp_joint_angles = grasp_pose(model, data)
    # move(height): the 5 arm joint angles that put the tip height metres above the grasp goal (same orientation).
    move = lambda height: ik(model, goal + [0, 0, height], rotation, grasp_joint_angles)[0][:5]
    # ctrl[0:5] = arm servo targets (rad); ctrl[5] = gripper target (rad): bigger = more open.
    data.ctrl[5] = 0.8                       # open the jaw
    sim(0.5)
    data.ctrl[:5] = move(0.06)               # 6 cm above the vial
    sim(1.0)
    for height in np.linspace(0.05, 0, 6):   # straight down
        data.ctrl[:5] = move(height)
        sim(0.15)
    sim(0.3)
    data.ctrl[5] = -0.17                     # close (aim past the vial, so the servo keeps squeezing)
    sim(0.7)
    for height in np.linspace(0.01, 0.08, 8):   # straight up
        data.ctrl[:5] = move(height)
        sim(0.15)
    sim(2.0)                                 # hold
    return vial_pose(model, data)[0][2] - start_height, is_grasped(model, data)


def sample_lift(rng, joint_low, joint_high):
    """Lift scene: a lying vial somewhere a top-down grasp can reach + a start pose near HOME.

    rng is the env's seeded random generator; joint_low / joint_high are the servo-target limits (rad).
    Returns a dict with "vial_pos" (xyz, m), "vial_quat" (w, x, y, z) and "q_start" (6 joint angles, rad)."""
    # Rejection sampling: draw spots in the spawn rectangle until one is within reach of the arm.
    while True:
        vial_xy = rng.uniform([SPAWN_X[0], SPAWN_Y[0]], [SPAWN_X[1], SPAWN_Y[1]])
        if np.linalg.norm(vial_xy - PAN_XY) <= MAX_R:
            break
    q_start = np.clip(sampler.HOME + rng.uniform(-0.1, 0.1, 6), joint_low, joint_high)
    # Spawned 2 cm above the mat with a random yaw; reset() lets it drop and settle.
    return {"vial_pos": np.array([*vial_xy, scene.MAT_TOP + 0.02]),
            "vial_quat": lying_quat(rng.uniform(-np.pi, np.pi)), "q_start": q_start}


def lift_reward(tip, vial_pos, rise, grasped, airborne, vial_speed):
    """Staged: reach the vial (0..1) + grasp it (0/1) + lift it, grasped and off the mat (0..1),
    minus a cost for moving the vial fast (0..1). Success (held steady >= 5 cm up) = 4."""
    # tanh squashes each term into 0..1, so no single term can dominate the others.
    height = max(rise, 0.0)                 # rise: how far the vial's lower end is above its resting height
    held = grasped and airborne
    if held and height >= LIFT_OK and vial_speed < LIFT_STILL:
        return 4.0                          # more than any other state can earn (max 3), so success is the goal
    reach = 1 - np.tanh(10 * np.linalg.norm(tip - vial_pos))   # 1 at the vial, fading to ~0 by ~20 cm away
    lift = np.tanh(height / 0.05) * held    # counts only while really holding it, so pushing or tipping earns nothing
    return float(reach + grasped + lift - np.tanh(vial_speed))   # speed cost: don't knock or fling the vial


def lift_obs(qpos, qvel, tip, vial_pos, vial_axis, prev_action):
    """Pack what the policy sees into one float32 vector (30 numbers). Only things a real camera/encoder could give."""
    # 6 joints + 6 velocities + tip, vial position, vial axis, vial-minus-tip (3 each) + last action (6) = 30.
    return np.concatenate([qpos, qvel, tip, vial_pos, vial_axis, vial_pos - tip, prev_action]).astype(np.float32)


class LiftEnv(ReachEnv):
    """Grasp the lying vial and lift it 5 cm. Reuses ReachEnv's model, joint lookup, render() and close()."""

    def __init__(self, render_mode=None, episode_steps=450, pregrasp=0.0):   # 450 steps = 7.5 s at 60 Hz
        super().__init__(render_mode, episode_steps)
        # A head start: episodes that begin mid-task let the policy see (and learn from) lifting early on,
        # before it can grasp on its own.
        self.pregrasp = pregrasp          # fraction of episodes that start with the vial already grasped
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (30,), np.float32)
        self.vial_adr = self.model.joint("vial0_free").qposadr[0]

    def _obs(self):
        """Current observation: arm state, tip, vial pose, last action."""
        data = self.data
        vial_pos, vial_axis = vial_pose(self.model, data)
        return lift_obs(data.qpos[self.qadr], data.qvel[self.vadr], data.site_xpos[self.tip], vial_pos, vial_axis,
                        self.prev_action)

    def reset(self, seed=None, options=None):
        """New episode: arm near HOME, vial dropped at a random reachable spot (sometimes already grasped)."""
        gym.Env.reset(self, seed=seed)   # seed np_random only; skip ReachEnv.reset, which would pick a reach target
        mujoco.mj_resetData(self.model, self.data)
        scene_config = sample_lift(self.np_random, self.lo, self.hi)
        self.data.qpos[self.qadr] = scene_config["q_start"]
        self.data.ctrl[:] = scene_config["q_start"]
        # The vial's freejoint: 7 qpos slots = xyz + quaternion.
        self.data.qpos[self.vial_adr:self.vial_adr + 7] = [*scene_config["vial_pos"], *scene_config["vial_quat"]]
        mujoco.mj_step(self.model, self.data, nstep=SETTLE)     # let the vial land
        self.z0 = vial_low_end(self.model, self.data)   # resting height: lift is measured from here
        if self.np_random.random() < self.pregrasp:
            self._start_grasped()
        self.prev_action = np.zeros(6)
        self.t = 0
        return self._obs(), {}

    def _start_grasped(self):
        """Put the open jaws around the vial, then close them for 0.7 s: the episode starts holding it."""
        joint_angles = grasp_pose(self.model, self.data)[2]
        # Teleport the arm there and hold it with the servos.
        self.data.qpos[:5] = self.data.ctrl[:5] = joint_angles[:5]
        self.data.qpos[5], self.data.ctrl[5] = 0.8, -0.17     # jaw open, told to close
        self.data.qvel[:] = 0
        mujoco.mj_step(self.model, self.data, nstep=168)   # 168 / 240 = 0.7 s of physics

    def step(self, action):
        """Apply one action, advance 1/60 s, and score it. Returns (obs, reward, terminated, truncated, info)."""
        # Same action rule as ReachEnv: actions nudge the servo targets by at most MAX_DELTA rad.
        action = np.clip(action, -1, 1)
        self.data.ctrl[:] = np.clip(self.data.ctrl + MAX_DELTA * action, self.lo, self.hi)
        mujoco.mj_step(self.model, self.data, nstep=SUBSTEPS)
        jerk = float(np.sum((action - self.prev_action) ** 2))     # how much the action changed since last step
        self.prev_action = action
        self.t += 1
        vial_pos, _ = vial_pose(self.model, self.data)
        grasped = is_grasped(self.model, self.data)
        airborne = is_airborne(self.model, self.data)
        lift = vial_low_end(self.model, self.data) - self.z0   # metres above the resting height
        speed = float(np.linalg.norm(self.data.joint("vial0_free").qvel[:3]))   # first 3 of 6 = linear velocity
        reward = lift_reward(self.data.site_xpos[self.tip], vial_pos, lift, grasped, airborne, speed) - SMOOTH * jerk
        success = grasped and airborne and lift >= LIFT_OK and speed < LIFT_STILL
        # "is_success" is the key name SB3 looks for to log a success rate.
        info = {"is_success": bool(success), "lift": float(lift), "grasped": grasped}
        # terminated is always False: the episode keeps going after success, so the policy learns to keep holding.
        return self._obs(), reward, False, self.t >= self.episode_steps, info
