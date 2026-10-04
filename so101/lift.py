"""Vial grasp-and-lift. Written by notebooks/03_lift.ipynb."""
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
    q_tip = np.array([np.cos(np.pi / 4), 0, np.sin(np.pi / 4), 0])
    q_yaw = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    q = np.zeros(4)
    mujoco.mju_mulQuat(q, q_yaw, q_tip)
    return q


def vial_pose(model, data):
    """Vial center and its axis direction (unit vector along the cylinder, pointing to the cap)."""
    body = data.body("vial0")
    return body.xpos.copy(), body.xmat.reshape(3, 3)[:, 2].copy()


def vial_low_end(model, data):
    """Height of the vial's lower end (body bottom or cap top, along its axis). Lifts are measured here:
    standing the vial on end raises its center ~5 cm while its lower end stays on the mat."""
    pos, axis = vial_pose(model, data)
    return min(pos[2] + axis[2] * (scene.VIAL_L / 2 + 0.0166), pos[2] - axis[2] * scene.VIAL_L / 2)


def ik(model, pos, R, q0, iters=200):
    """Arm joint angles that put the tip at pos with orientation R (damped least squares on the 5 arm joints).

    Works on its own MjData, so the simulation being controlled is never touched."""
    d = mujoco.MjData(model)
    tip = model.site("gripperframe").id
    q = np.array(q0, dtype=float)
    jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    for _ in range(iters):
        d.qpos[:6] = q
        mujoco.mj_kinematics(model, d)
        mujoco.mj_comPos(model, d)
        err_p = pos - d.site_xpos[tip]
        Rc = d.site_xmat[tip].reshape(3, 3)
        err_r = 0.5 * sum(np.cross(Rc[:, i], R[:, i]) for i in range(3))
        mujoco.mj_jacSite(model, d, jp, jr, tip)
        J = np.vstack([jp[:, :5], jr[:, :5]])
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), np.concatenate([err_p, 0.5 * err_r]))
        q[:5] = np.clip(q[:5] + dq, model.jnt_range[:5, 0], model.jnt_range[:5, 1])
    return q, float(np.linalg.norm(err_p)), d


def vial_contacts(model, data):
    """Ids of the bodies the vial is touching right now."""
    vial = model.body("vial0").id
    b = model.geom_bodyid[data.contact.geom[:data.ncon]]          # (ncon, 2) body ids of each contact pair
    return set(np.where(b[:, 0] == vial, b[:, 1], np.where(b[:, 1] == vial, b[:, 0], -1))) - {-1}


def is_grasped(model, data):
    """True when the vial touches both the fixed jaw and the moving jaw (sim-only: used for reward, never observed)."""
    touching = vial_contacts(model, data)
    return model.body("gripper").id in touching and model.body("moving_jaw_so101_v1").id in touching


def is_airborne(model, data):
    """True when the vial touches nothing but the hand (gripper, jaws, camera mount): really off the mat.

    Without this, a vial tipped onto its cap or pivoted on one end would look "lifted" by its center height."""
    gripper = model.body("gripper").id
    hand = {b for b in range(model.nbody) if b == gripper or model.body_parentid[b] == gripper
            or model.body_parentid[model.body_parentid[b]] == gripper}
    return vial_contacts(model, data) <= hand


def grasp_pose(model, data):
    """Where the tip goes to grasp the resting vial: goal position, orientation R, and joint angles q.

    Pointing down with the jaws across the vial; of the two wrist orientations (180 deg apart) it picks
    the reachable one, then the one that keeps the wrist camera high."""
    pos, axis = vial_pose(model, data)
    a = np.array([axis[0], axis[1], 0.0])
    a /= np.linalg.norm(a)
    down = np.array([0.0, 0.0, -1.0])
    goal = pos + [0, 0, -0.005]             # tip slightly below the vial's center
    options = []
    for s in (1, -1):
        R = np.column_stack([down, s * a, np.cross(down, s * a)])
        q, err, d = ik(model, goal, R, [0, -0.5, 0.5, 1.2, 0, 0])
        options.append((100 * err - d.geom("camera_box2").xpos[2], R, q))
    _, R, q = min(options, key=lambda o: o[0])
    return goal, R, q


def scripted_grasp(model, data, record=None):
    """Hand-written (no RL) grasp of a resting vial: open, approach from above, descend, close, lift 8 cm, hold 2 s.

    Returns the lift height (m) and whether the vial is still grasped at the end.
    record(data) is called every 8 physics steps (e.g. to grab video frames)."""
    def sim(seconds):
        for i in range(int(seconds * 240)):
            mujoco.mj_step(model, data)
            if record and i % 8 == 0:
                record(data)
    z0 = vial_pose(model, data)[0][2]
    goal, R, qg = grasp_pose(model, data)
    move = lambda h: ik(model, goal + [0, 0, h], R, qg)[0][:5]
    data.ctrl[5] = 0.8                       # open the jaw
    sim(0.5)
    data.ctrl[:5] = move(0.06)               # 6 cm above the vial
    sim(1.0)
    for h in np.linspace(0.05, 0, 6):        # straight down
        data.ctrl[:5] = move(h)
        sim(0.15)
    sim(0.3)
    data.ctrl[5] = -0.17                     # close
    sim(0.7)
    for h in np.linspace(0.01, 0.08, 8):     # straight up
        data.ctrl[:5] = move(h)
        sim(0.15)
    sim(2.0)                                 # hold
    return vial_pose(model, data)[0][2] - z0, is_grasped(model, data)


def sample_lift(rng, q_low, q_high):
    """Lift scene: a lying vial somewhere a top-down grasp can reach + a start pose near HOME."""
    while True:
        xy = rng.uniform([SPAWN_X[0], SPAWN_Y[0]], [SPAWN_X[1], SPAWN_Y[1]])
        if np.linalg.norm(xy - PAN_XY) <= MAX_R:
            break
    q_start = np.clip(sampler.HOME + rng.uniform(-0.1, 0.1, 6), q_low, q_high)
    return {"vial_pos": np.array([*xy, scene.MAT_TOP + 0.02]),
            "vial_quat": lying_quat(rng.uniform(-np.pi, np.pi)), "q_start": q_start}


def lift_reward(tip, vial_pos, rise, grasped, airborne, vial_speed):
    """Staged: reach the vial (0..1) + grasp it (0/1) + lift it, grasped and off the mat (0..1),
    minus a cost for moving the vial fast (0..1). Success (held steady >= 5 cm up) = 4."""
    height = max(rise, 0.0)                 # rise: how far the vial's lower end is above its resting height
    held = grasped and airborne
    if held and height >= LIFT_OK and vial_speed < LIFT_STILL:
        return 4.0
    reach = 1 - np.tanh(10 * np.linalg.norm(tip - vial_pos))
    lift = np.tanh(height / 0.05) * held
    return float(reach + grasped + lift - np.tanh(vial_speed))


def lift_obs(qpos, qvel, tip, vial_pos, vial_axis, prev_action):
    return np.concatenate([qpos, qvel, tip, vial_pos, vial_axis, vial_pos - tip, prev_action]).astype(np.float32)


class LiftEnv(ReachEnv):
    """Grasp the lying vial and lift it 5 cm. Reuses ReachEnv's model, joint lookup, render() and close()."""

    def __init__(self, render_mode=None, episode_steps=450, pregrasp=0.0):
        super().__init__(render_mode, episode_steps)
        self.pregrasp = pregrasp          # fraction of episodes that start with the vial already grasped
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (30,), np.float32)
        self.vial_adr = self.model.joint("vial0_free").qposadr[0]

    def _obs(self):
        d = self.data
        pos, axis = vial_pose(self.model, d)
        return lift_obs(d.qpos[self.qadr], d.qvel[self.vadr], d.site_xpos[self.tip], pos, axis, self.prev_action)

    def reset(self, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        cfg = sample_lift(self.np_random, self.lo, self.hi)
        self.data.qpos[self.qadr] = cfg["q_start"]
        self.data.ctrl[:] = cfg["q_start"]
        self.data.qpos[self.vial_adr:self.vial_adr + 7] = [*cfg["vial_pos"], *cfg["vial_quat"]]
        mujoco.mj_step(self.model, self.data, nstep=SETTLE)     # let the vial land
        self.z0 = vial_low_end(self.model, self.data)
        if self.np_random.random() < self.pregrasp:
            self._start_grasped()
        self.prev_action = np.zeros(6)
        self.t = 0
        return self._obs(), {}

    def _start_grasped(self):
        """Put the open jaws around the vial, then close them for 0.7 s: the episode starts holding it."""
        q = grasp_pose(self.model, self.data)[2]
        self.data.qpos[:5] = self.data.ctrl[:5] = q[:5]
        self.data.qpos[5], self.data.ctrl[5] = 0.8, -0.17     # jaw open, told to close
        self.data.qvel[:] = 0
        mujoco.mj_step(self.model, self.data, nstep=168)

    def step(self, action):
        action = np.clip(action, -1, 1)
        self.data.ctrl[:] = np.clip(self.data.ctrl + MAX_DELTA * action, self.lo, self.hi)
        mujoco.mj_step(self.model, self.data, nstep=SUBSTEPS)
        jerk = float(np.sum((action - self.prev_action) ** 2))     # how much the action changed since last step
        self.prev_action = action
        self.t += 1
        pos, _ = vial_pose(self.model, self.data)
        grasped = is_grasped(self.model, self.data)
        airborne = is_airborne(self.model, self.data)
        lift = vial_low_end(self.model, self.data) - self.z0
        speed = float(np.linalg.norm(self.data.joint("vial0_free").qvel[:3]))
        reward = lift_reward(self.data.site_xpos[self.tip], pos, lift, grasped, airborne, speed) - SMOOTH * jerk
        success = grasped and airborne and lift >= LIFT_OK and speed < LIFT_STILL
        info = {"is_success": bool(success), "lift": float(lift), "grasped": grasped}
        return self._obs(), reward, False, self.t >= self.episode_steps, info
