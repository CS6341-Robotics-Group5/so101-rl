"""Re-planning place expert: picks the vial and stands it in the slot, deciding every step from the live sim state.

Why (lift_and_place/expert_eval.py, 400 test scenes, 2026-12-06): the hand-written script behind policy-slow places
72 % with the demo noise (74 % without), and a copy can't beat its expert. The script is open-loop: imitate.demo
plays back target knots from a clean run, so nothing it sees during the replay changes what it does. 73 of its 111
failures shove the rack (41 in the first 2.5 s: the start pose holds the tip at rack-top height and the first
joint-space glide sweeps the gripper through the rack), 21 miss the grasp (13 of them after a shove), 10 drop the
vial, 7 miss the slot.

How this one works:
- Lines in space (rise, descend, lift, carry, lower) follow a straight path at a set speed (IK each step,
  warm-started, restarted from the planned grasp when the warm start sticks on a joint limit).
- The empty-handed transfer is a joint-space move from above the start to just above the grip point (6 cm, lower for
  far vials the wrist can't reach jaws-down higher). The move is checked against the rack (robot geoms and the held
  vial vs every rack wall and cell block, mj_geomDistance) and gets a detour over its tightest point when it would
  pass closer than CLEAR. The jaws open only once the tip is up there.
- A grasp that would hit the rack or the arm itself is not tried: the vial is first picked another way (the other
  wrist side, or another point along it), set down 3-13 cm away where the normal grasp works (_spot), and re-planned.
- Targets come from the live state: the grip point follows the vial, the aim over the slot uses where the vial's
  lower end really is (integral: the servos sag), and the jaw axis is turned so the vial (not the jaws) stands upright.
- Missed grasps and drops are retried (MAX_GRASPS); a vial blocked on the rack rim is lifted, re-aimed, lowered again;
  a vial left hanging on the fixed jaw after opening is set on the slot floor and the jaw slid off before going up.
Result (expert_eval.py, demo noise 0.1, 840 steps): 94.0 % of the 400 test scenes it was tuned on (script 72.2 %),
90.0 % of 400 fresh scenes (40000+; script 72.2 %); median 432-441 steps to place (script 631). Left: 17-20 rack
shoves, mostly vials lying against the rack where every grasp touches it, and 2-4 start poses already in the rack.
Interface: PlaceExpert(env).act() -> action in [-1, 1]^6, the same form as imitate.demo's tracker, so demos record
through PlaceEnv.step unchanged. Decisions use what a copy can also see (jaw angle, vial and tip positions) plus the
rack's geometry for clearance; sim contacts are not used.

Deploy mode (PlaceExpert(env, deploy=True, guard=real_place.Guard()); act(obs, last_target)): runs as the policy inside
real_place.run_place and reads only the loop's 37 inputs (the tracker's vial estimate, not the vial), the targets the
loop last sent and the rack's pose at the start. It keeps the loop's rules: one grasp (no retries, no vial moves), no
pose the self-collision guard would hold, let go DEPLOY_RELEASE_UP above the slot floor, then slide the fixed jaw off
the cap's lip before rising (_release_deploy), carry at DEPLOY_V_CARRY (the vial creeps in the jaws while held).
The grasp copes with a tip off by 1-2 cm (what the gripper check leaves: it reads the tip error 8.5+ cm up, and the
error changes with height): it stops DEPLOY_HIGH straight above the grip point (jaws tilted if they can't point down
that high), so the check has a pose to stop at, and descends from there. If the arm then stops DEPLOY_STALL short of
the grip point, a jaw is on the vial (mostly the fixed jaw, which starts 9 mm from the vial's edge): it rises, moves
DEPLOY_UNSTICK_SHIFT sideways and comes down again (_unstick).
Result (lift_and_place/expert_loop_eval.py, 2026-12-06), placed % on the exact arm / with the real arm's tip error /
tip error + gripper check: 200 test scenes 74.0 / 35.5 / 49.0 (policy-slow 65.5 / 15.5 / 17.5); the 85 logged real
scenes 78.8 / 60.0 / 69.4 (policy-slow 81.2 / 16.5 / 41.2).
"""
import mujoco
import numpy as np

from so101 import scene
from so101.env import MAX_DELTA, SUBSTEPS
from so101.lift import MAX_R, PAN_XY, vial_pose
from so101.place import (GRIP_ALONG, GRIP_LOW, GRIP_OPEN, GRIP_SIDE, RACK_TOP, RELEASE_UP, SLOT_FLOOR, SLOT_TOL,
                         UP, rack_frame, slot_xy)

DT = SUBSTEPS / 240              # one policy step (s)
SIDE = -1                        # wrist side, as place.SIDES: the camera holder rides above the grip
JAW_CLOSE = -0.17                # close target past the vial, so the servo keeps squeezing (as the script)
JAW_EMPTY = -0.08                # closed below this: nothing between the jaws
JAW_RELEASE = 0.5                # let go by opening this far, not GRIP_OPEN: a wide swing of the moving jaw hits the rack
CLEAR = 0.012                    # wanted clearance between the robot (and held vial) and the rack walls (m)
Z_CLEAR = RACK_TOP + 0.05        # empty-handed travel height of the tip
BOTTOM_CLEAR = 0.03              # carrying: the vial's lower end this far above the rack top
V_TRAVEL, V_SLOW, V_LIFT, V_CARRY, V_LOWER = 0.20, 0.05, 0.15, 0.15, 0.06   # tip speeds (m/s); the script moves
V_SHIFT = 0.10                   # carrying the lying vial to a better spot (m/s)
                                 # ~0.2 m/s on its approach, 0.1-0.17 carrying, 0.05-0.07 down to grasp / release
TURN_RATE = 2.9                  # fastest joint (the wrist roll) while turning the vial upright (rad/s): the script's
                                 # 1.5 s turn moves the roll ~4.3 rad
Z_TURN_FROM = scene.MAT_TOP + 0.10   # lift the lying vial this high (tip) before turning it: its far end (8.5 cm
                                 # from the grip) then can't reach the mat in any orientation
CROSS_RATE = 1.8                 # joint speed of the empty-handed crossing (rad/s)
AIM_GAIN = 0.15                  # integral gain of the aim over the slot (per step)
APPROACH = 0.06                  # pre-grasp: this far above the grip point (m)
MAX_MOVES = 2                    # times the vial may be moved before the real grasp
MAX_GRASPS = 3
MAX_LOWERS = 3
DEPLOY_RELEASE_UP = 0.012        # deploy: let go with the vial's lower end this high above the slot floor (m)
DEPLOY_SLIDE, DEPLOY_SLIDE_STEPS = 0.010, 12   # deploy release: slide the fixed jaw this far off the vial, in so many steps
DEPLOY_V_CARRY = 0.20            # deploy: carry speed (m/s); the vial creeps in the grip while held (0.07: 49 %, 0.15: 66 %, 0.20: 75.5 %)
DEPLOY_GRIP_SIDE = -0.004        # deploy: aim the tip this far along its z from the vial (place.GRIP_SIDE)
DEPLOY_GRIP_ALONG = 0.035        # deploy: grip this far from the vial's centre toward the cap (place.GRIP_ALONG)
DEPLOY_HIGH_APPROACH = True      # deploy: stop DEPLOY_HIGH straight above the grip point first (room for the gripper check)
DEPLOY_HIGH = 0.09
DEPLOY_STALL = 0.016             # deploy: a jaw is on the vial if the tip stops this much shorter of its target than at
                                 # the start of the descent (free, jaws on the mat: ~10 mm; a jaw on the vial: 19-25 mm)
DEPLOY_UNSTICK_SHIFT, DEPLOY_UNSTICKS = 0.015, 2   # deploy: move the grip point this far sideways, at most this often
# deploy, 2026-12-07 (the real arm pushed into the rack): the real elbow stops at ~81.7 deg (every real log; the model
# and the calibration allow 96.8), so the IK keeps it below this; an IK answer that jumps this far on any joint in one
# step is another branch, not a move (it swept the arm 7 cm sideways), so the arm holds instead; and the aim over the
# slot drifts at most DEPLOY_AIM_MAX from where the align started (it wound up while the arm couldn't follow)
DEPLOY_ELBOW_MAX = np.radians(80.0)
DEPLOY_JUMP = 0.15
DEPLOY_AIM_MAX = 0.025
ROBOT_BODIES = ("lower_arm", "wrist", "gripper", "camera_mount", "moving_jaw_so101_v1")


def _rotation(a, b):
    """Rotation matrix turning unit vector a onto unit vector b (Rodrigues)."""
    v, c = np.cross(a, b), float(np.clip(a @ b, -1, 1))
    s = np.linalg.norm(v)
    if s < 1e-9:
        return np.eye(3)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]) / s
    angle = np.arctan2(s, c)
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def _slerp(r0, r1, f):
    """Rotation a fraction f of the way from r0 to r1."""
    rel = r0.T @ r1
    angle = np.arccos(np.clip((np.trace(rel) - 1) / 2, -1, 1))
    if angle < 1e-6:
        return r1
    axis = np.array([rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1]]) / (2 * np.sin(angle))
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    a = f * angle
    return r0 @ (np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k)


class Kinematics:
    """IK and rack clearance on a private MjData (the live simulation is never touched)."""

    def __init__(self, model):
        self.m, self.d = model, mujoco.MjData(model)
        self.tip = model.site("gripperframe").id
        self.jac_p, self.jac_r = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        self.lo, self.hi = model.jnt_range[:5].T.copy()  # own copies: the expert may narrow them (never the model's)
        robot = model.body("base").id
        bodies = {model.body(name).id for name in ROBOT_BODIES}
        self.robot_geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] in bodies
                            and model.body_rootid[model.geom_bodyid[g]] == robot
                            and (model.geom_contype[g] or model.geom_conaffinity[g])]
        self.vial_geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == model.body("vial0").id]
        rack = model.body("rack").id                     # walls and the cell blocks (the jaws hit both), not the plate
        self.walls = [g for g in range(model.ngeom) if model.geom_bodyid[g] == rack and model.geom(g).name != "rack_plate"]
        hand = {model.body(name).id for name in ("gripper", "camera_mount", "moving_jaw_so101_v1")}
        trunk = {model.body(name).id for name in ("base", "shoulder", "upper_arm")}
        self.hand_geoms = [g for g in self.robot_geoms if model.geom_bodyid[g] in hand]
        self.trunk_geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] in trunk
                            and (model.geom_contype[g] or model.geom_conaffinity[g])]
        self.mat = model.geom("mat").id
        self.vial_adr = model.joint("vial0_free").qposadr[0]
        self.fromto = np.zeros(6)

    def pose(self, q):
        """Tip position and rotation at joint angles q (6)."""
        self.d.qpos[:6] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.tip].copy(), self.d.site_xmat[self.tip].reshape(3, 3).copy()

    def solve(self, pos, q0, rot=None, axis=None, iters=60, rot_weight=0.5):
        """Joint angles putting the tip at pos with orientation rot (3x3) or the jaw y-axis along axis.
        Damped least squares from q0, stopping once within 0.3 mm. rot_weight: how much the orientation counts
        against the position (small: the position first, the orientation as near as the arm allows).
        Returns (q, position error)."""
        q = np.array(q0, dtype=float)
        err_p = np.zeros(3)
        for _ in range(iters):
            self.d.qpos[:6] = q
            mujoco.mj_kinematics(self.m, self.d)
            mujoco.mj_comPos(self.m, self.d)
            current = self.d.site_xmat[self.tip].reshape(3, 3)
            err_p = pos - self.d.site_xpos[self.tip]
            if rot is not None:
                err_r = 0.5 * sum(np.cross(current[:, i], rot[:, i]) for i in range(3))
            else:
                err_r = np.cross(current[:, 1], axis)
            if np.linalg.norm(err_p) < 3e-4 and (np.linalg.norm(err_r) < 3e-3 or rot_weight < 0.5):
                break
            mujoco.mj_jacSite(self.m, self.d, self.jac_p, self.jac_r, self.tip)
            jac = np.vstack([self.jac_p[:, :5], self.jac_r[:, :5]])
            step = jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), np.concatenate([err_p, rot_weight * err_r]))
            q[:5] = np.clip(q[:5] + step, self.lo, self.hi)
        return q, float(np.linalg.norm(err_p))

    def clearance(self, live, q, vial_in_hand=None):
        """Smallest gap (m) between the robot's lower links (and the held vial) and the rack walls, arm at q.
        live: the live MjData (rack pose). vial_in_hand: the vial's pose in the gripper frame (pos, 3x3), or None."""
        self.d.qpos[:] = live.qpos
        self.d.qpos[:6] = q
        mujoco.mj_kinematics(self.m, self.d)
        geoms = list(self.robot_geoms)
        if vial_in_hand is not None:
            g = self.d.body("gripper")
            gmat = g.xmat.reshape(3, 3)
            pos, rot = g.xpos + gmat @ vial_in_hand[0], gmat @ vial_in_hand[1]
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, rot.flatten())
            self.d.qpos[self.vial_adr:self.vial_adr + 7] = [*pos, *quat]
            mujoco.mj_kinematics(self.m, self.d)
            geoms += self.vial_geoms
        gap = 1.0
        for a in geoms:
            for b in self.walls:
                gap = min(gap, mujoco.mj_geomDistance(self.m, self.d, a, b, 0.05, self.fromto))
        return gap

    def body_clearance(self, q):
        """Smallest gap between the hand and the arm's own trunk (base, shoulder, upper arm), and between the hand and
        the mat (+ 4 mm: the jaws may skim it), at joint angles q. A folded grasp near the base pushed the camera
        holder into the shoulder: every servo at its limit, the tip stuck 6 cm short."""
        self.d.qpos[:6] = q
        mujoco.mj_kinematics(self.m, self.d)
        dist = lambda a, b: mujoco.mj_geomDistance(self.m, self.d, a, b, 0.05, self.fromto)
        gap = min(dist(a, b) for a in self.hand_geoms for b in self.trunk_geoms)
        return min(gap, min(dist(a, self.mat) for a in self.hand_geoms) + 0.004)


class PlaceExpert:
    """See the module docstring. act() once per policy step.

    deploy=False: reads the sim's true state (env.data) and may retry and move the vial (the 94 % expert).
    deploy=True: reads only what the arm's control loop gives a policy (real_place.run_place): the observation
    (measured joint angles, the tip from them, the tracker's vial estimate, the slot as detected) and the joint
    targets it last sent; the rack's pose is taken once at the start (the detection). It keeps that loop's rules: one
    grasp (reopening after an empty close ends the run), no setting the vial down before the slot (the first release
    ends the run), no pose the self-collision guard would hold (guard: real_place.Guard), and the vial standing free
    when the run stops AFTER_RELEASE steps after the jaws open."""

    def __init__(self, env, deploy=False, guard=None):
        self.env, self.m, self.d = env, env.model, env.data
        self.deploy, self.guard = deploy, guard
        self.kin = Kinematics(self.m)
        # the scene as at the start: the rack's pose for clearance (deploy: the detection; the true scene in sim)
        self.scene = type("Scene", (), {"qpos": env.data.qpos.copy()})()
        self.q = None                                    # last IK answer: the arm targets this expert wants
        self.phase, self.t_phase, self.n = "rise", 0, 0
        self.grasps = self.lowers = self.moves = 0
        self.unsticks, self.stall_base, self.stalls = 0, None, []
        self.max_unsticks = DEPLOY_UNSTICKS               # 0: the retry is log-only (real_place.py's default)
        self.jumps = 0                                    # deploy: IK branch jumps refused (_line)
        if deploy:
            self.kin.hi[2] = min(self.kin.hi[2], DEPLOY_ELBOW_MAX)
        self.trace = []                                   # deploy: (step, phase, short - base, tip z) on the way down
        self.max_grasps, self.max_moves = (1, 0) if deploy else (MAX_GRASPS, MAX_MOVES)
        self.plan = None
        self.axis_cmd = SIDE * UP
        self.log = []                                    # (step, phase) at each phase change: for debugging
        self.fixed_tips = [self.m.geom(f"fixed_jaw_sph_tip{i}").id for i in (1, 2, 3)]   # the fixed jaw's tip
        self.jaw_seen = []                               # deploy: recent measured jaw angles (for its speed)

    def _start(self, ctrl):
        self.q = np.array(ctrl[:6], dtype=float)
        self.jaw = float(ctrl[5])
        self.p_cmd, self.r_cmd = self.kin.pose(self.q)   # the commanded tip (moves along the planned lines)

    # ---- what the expert reads (deploy: the observation, as real_place.run_place builds it) ----
    def _q_seen(self):
        return np.array(self.obs[:6], dtype=float) if self.deploy else self.d.qpos[self.env.qadr].copy()

    def _jaw_angle(self):
        return float(self._q_seen()[5])

    def _jaw_speed(self):
        if self.deploy:   # the loop's speeds are differences of 12-bit readings: use 5 steps
            return abs(self.jaw_seen[-1] - self.jaw_seen[0]) / (DT * max(len(self.jaw_seen) - 1, 1))
        return abs(self.d.qvel[self.env.vadr[5]])

    def _slot(self):
        return np.array(self.obs[30:32], dtype=float) if self.deploy else slot_xy(self.d, self.env.slot)

    def _live(self):
        """Where the rack is, for clearance."""
        return self.scene if self.deploy else self.d

    def _hand(self):
        """(gripper body position, rotation, tip rotation, fixed-jaw tip points) at the measured joint angles."""
        if self.deploy:
            self.kin.pose(self._q_seen())
            k = self.kin.d
        else:
            k = self.d
        g = k.body("gripper")
        return (g.xpos.copy(), g.xmat.reshape(3, 3).copy(), k.site_xmat[self.kin.tip].reshape(3, 3).copy(),
                k.geom_xpos[self.fixed_tips].copy())

    def _self_ok(self, q):
        """The control loop's self-collision guard would let the arm go to q."""
        return self.guard is None or not self.guard(np.asarray(q[:6], dtype=float))

    def _vial(self):
        if self.deploy:
            axis = np.array(self.obs[18:21], dtype=float)
            return np.array(self.obs[15:18], dtype=float), axis / max(np.linalg.norm(axis), 1e-9)
        return vial_pose(self.m, self.d)

    def _bottom(self):
        """The vial's lower end (3D) and the tip-to-lower-end height."""
        pos, axis = self._vial()
        ends = [pos + axis * (scene.VIAL_L / 2 + 0.0166), pos - axis * scene.VIAL_L / 2]
        return min(ends, key=lambda e: e[2])

    def _tip(self):
        return np.array(self.obs[12:15], dtype=float) if self.deploy else self.d.site_xpos[self.env.tip].copy()

    def _holding(self):
        """Jaw stopped on something, and the vial is between the jaws (the tip within 3 cm of its axis)."""
        pos, axis = self._vial()
        tip = self._tip()
        along = np.clip((tip - pos) @ axis, -scene.VIAL_L / 2, scene.VIAL_L / 2 + 0.0166)
        return self._jaw_angle() > JAW_EMPTY and np.linalg.norm(pos + along * axis - tip) < 0.03

    def _vial_in_hand(self):
        gpos, gmat, _, _ = self._hand()
        pos, axis = self._vial()
        vmat = _rotation(np.array([0.0, 0, 1]), axis) if self.deploy else self.d.body("vial0").xmat.reshape(3, 3)
        return gmat.T @ (pos - gpos), gmat.T @ vmat

    # ---- moves ----
    def _go(self, phase):
        self.phase, self.t_phase = phase, 0
        self.log.append((self.n, phase))

    def _line(self, goal, speed, rot=None, axis=None, start_rot=None, start=None, home=None):
        """Move the commanded tip toward goal along a straight line at speed; orientation rot (slerped from start_rot
        over the line from start) or jaw axis. Returns True once the commanded tip is there. home: a known good
        answer near the goal, to restart the IK from when the warm start gets stuck (at far reach it pinned the
        elbow and wrist on their limits and pressed the jaws into the mat 3-5 cm off the vial)."""
        delta = goal - self.p_cmd
        dist = np.linalg.norm(delta)
        step = speed * DT
        p_before = self.p_cmd
        self.p_cmd = goal.copy() if dist <= step else self.p_cmd + delta / dist * step
        if rot is not None and start_rot is not None:
            total = max(np.linalg.norm(goal - start), 1e-6)
            rot = _slerp(start_rot, rot, float(np.clip(1 - np.linalg.norm(goal - self.p_cmd) / total, 0, 1)))
        q, err = self.kin.solve(self.p_cmd, self.q, rot=rot, axis=axis)
        if err > 0.002 and home is not None:
            q2, err2 = self.kin.solve(self.p_cmd, home, rot=rot, axis=axis, iters=200)
            if err2 < err:
                q = q2
        if self.deploy and np.abs(q[:5] - self.q[:5]).max() > DEPLOY_JUMP:
            self.jumps += 1                               # another IK branch: hold the arm where it was sent
            self.p_cmd = p_before
            return False
        self.q = q
        if rot is not None:
            self.r_cmd = rot
        return dist <= step

    def _joints(self, goal, rate):
        """Move the arm targets toward goal in joint space, all joints arriving together, none faster than rate
        (the wrist roll, which sweeps little, up to TURN_RATE). True when there."""
        delta = goal[:5] - self.q[:5]
        limit = np.array([rate] * 4 + [max(rate, TURN_RATE)]) * DT
        scale = np.abs(delta / limit).max()
        self.q[:5] = goal[:5] if scale <= 1 else self.q[:5] + delta / scale
        self.p_cmd, self.r_cmd = self.kin.pose(self.q)
        return scale <= 1

    def _crossing(self, start, end, z, rot0, rot1, vial_in_hand=None, jaw=None):
        """Lowest height >= z at which the straight crossing start -> end (both lifted to it) clears the rack."""
        for lift in (0.0, 0.03, 0.06, 0.09):
            height = z + lift
            q = self.q.copy()
            ok = True
            for f in np.linspace(0, 1, 9):
                point = np.array([*(start[:2] + f * (end[:2] - start[:2])), height])
                if rot0 is not None:
                    q, _ = self.kin.solve(point, q, rot=_slerp(rot0, rot1, f))
                else:
                    q, _ = self.kin.solve(point, q, axis=rot1)
                if jaw is not None:
                    q[5] = jaw
                if self.kin.clearance(self._live(), q, vial_in_hand) < CLEAR:
                    ok = False
                    break
            if ok:
                return height
        return z + 0.09

    def _segment_gap(self, q_a, q_b, vial_in_hand=None):
        """Smallest rack clearance along the straight joint-space move q_a -> q_b (a sample every ~0.04 rad), and the
        fraction where it is smallest."""
        n = int(np.clip(np.abs(q_b[:5] - q_a[:5]).max() / 0.04, 4, 40)) + 1
        gaps = [self.kin.clearance(self._live(), q_a + f * (q_b - q_a), vial_in_hand)
                if self._self_ok(q_a + f * (q_b - q_a)) else -1.0 for f in np.linspace(0, 1, n)]
        i = int(np.argmin(gaps))
        return gaps[i], i / (n - 1)

    def _path(self, q_a, q_b, depth=2, vial_in_hand=None, need=CLEAR):
        """Joint-space waypoints from q_a to q_b (q_b last) clearing the rack by need: the straight move if it does,
        else a detour over the tightest point (its tip raised 3-10 cm, same orientation), each half planned the same
        way. None if no detour within depth clears."""
        gap, f = self._segment_gap(q_a, q_b, vial_in_hand)
        if gap >= need:
            return [q_b]
        if depth == 0:
            return None
        q_w = q_a + f * (q_b - q_a)
        p_w, r_w = self.kin.pose(q_w)
        for dz in (0.03, 0.06, 0.10):
            q_up, err = self.kin.solve(p_w + [0, 0, dz], q_w, rot=r_w, iters=200)
            if err > 0.003:
                q_up, err = self.kin.solve(p_w + [0, 0, dz], q_w, axis=r_w[:, 1], iters=200)
            if err > 0.003:
                continue
            q_up[5] = q_w[5]
            if self.kin.clearance(self._live(), q_up, vial_in_hand) < need:
                continue
            left = self._path(q_a, q_up, depth - 1, vial_in_hand, need)
            right = left and self._path(q_up, q_b, depth - 1, vial_in_hand, need)
            if right:
                return left + right
        return None

    def _joint_crossing(self, jaw):
        """Plan the empty-handed crossing from here to above the grip point: (q_from, waypoints, height to rise to
        first). The last waypoint is a full IK answer started from the grasp's own (so the wrist is on the grasp's
        branch). Tries the lowest pre-grasp first (6 cm above the grip point, as the script), then higher starts and
        ends, then lower ends: far vials can't be reached jaws-down much higher (the wrist flex is on its limit), so
        a pre-grasp a few mm off its line is taken when no exact one exists, and failing all, the grasp itself. Each
        joint-space move must clear the rack with the jaws at jaw, by a detour over the tightest point if needed
        (_path). If none does, the straight move with the most clearance."""
        goal, rot = self.plan["goal"], self.plan["rot"]
        candidates = []
        starts = ((0.0, 0.06), (0.03, 0.06), (0.0, 0.09), (0.05, 0.09), (0.05, 0.12), (0.09, 0.12),
                  (0.0, 0.045), (0.03, 0.045), (0.0, 0.03), (0.05, 0.03), (0.0, 0.0), (0.05, 0.0))
        if self.deploy and DEPLOY_HIGH_APPROACH:
            # the gripper check (real_place.hover_poses) stops on the way down >= 4.5 cm above the grasp and >= 8.5 cm
            # up, within 2.5 cm of it sideways: from a 3-6 cm pre-grasp it found no stop in 24 of the 85 logged real
            # scenes (2 of them placed). Far vials can't be held jaws-down that high, so this stop, straight above the
            # grip point, tilts the jaws as far as needed (the descent turns them down on the way, _descend).
            starts = ((0.0, "high"), (0.05, "high")) + starts
        for rise, above in starts:
            height = max(Z_CLEAR, self.p_cmd[2]) + rise
            q_from, _ = self.kin.solve(np.array([*self.p_cmd[:2], height]), self.q, rot=self.r_cmd, iters=200)
            if above == "high":    # several starts: from the grasp's angles alone the elbow can pin on its limit
                pan, roll = self.plan["q"][0], self.plan["q"][4]
                q_to, err = min((self.kin.solve(goal + [0, 0, DEPLOY_HIGH], guess, rot=rot, iters=300, rot_weight=0.05)
                                 for guess in (self.plan["q"], [pan, 0.0, 0.0, 1.2, roll, 0], [pan, -0.5, 0.5, 1.2, roll, 0],
                                               [pan, 0.3, -0.3, 1.0, roll, 0])), key=lambda answer: answer[1])
                err = err if err < 0.001 else 1.0
            elif above:
                q_to, err = self.kin.solve(goal + [0, 0, above], self.plan["q"], rot=rot, iters=200)
            else:
                q_to, err = self.plan["q"].copy(), self.plan["err"]
            q_from[5] = q_to[5] = jaw
            if above == "high" and not self._self_ok(q_to):
                continue
            exact = err <= self.plan["err"] + 0.003
            room = self.kin.clearance(self._live(), q_to)
            if err > 0.012 or room < 0.003:
                continue
            # tight ends (the grasp itself 3-12 mm from the rack) last, planned to the clearance they have
            candidates.append((room < CLEAR, not exact, len(candidates), q_from, q_to, height,
                               min(CLEAR, room - 0.001)))
        best = None
        for *_, q_from, q_to, height, need in sorted(candidates, key=lambda c: c[:3]):
            path = self._path(q_from, q_to, need=need)
            if path:
                return q_from, path, height
            gap = self._segment_gap(q_from, q_to)[0]
            if best is None or gap > best[0]:
                best = (gap, q_from, [q_to], height)
        if best is None:                 # nothing usable: straight to the grasp itself
            q_from, _ = self.kin.solve(np.array([*self.p_cmd[:2], max(Z_CLEAR, self.p_cmd[2])]), self.q,
                                       rot=self.r_cmd, iters=200)
            q_to = self.plan["q"].copy()
            q_from[5] = q_to[5] = jaw
            best = (0.0, q_from, [q_to], max(Z_CLEAR, self.p_cmd[2]))
        return best[1:]

    # ---- planning ----
    def _grasp(self, pos, flat, side, along):
        """One jaws-down grasp of a vial lying at pos along flat: side = which way the jaw's y-axis points along the
        vial (SIDE for the place: the camera holder above the grip once upright), along = grip point from the centre
        toward the cap (m). The SO-101 has 5 joints, so a jaws-down approach must lie in the vertical plane through
        the pan axis: turning the grasp about the vial (tried, 15-45 deg) is out of reach (IK error 4-21 cm).
        Returns the plan and whether it is usable (reachable, jaws open clear of the rack, hand clear of the arm)."""
        down = np.array([0.0, 0.0, -1.0])
        rot = np.column_stack([down, side * flat, np.cross(down, side * flat)])
        goal = pos + along * flat + (DEPLOY_GRIP_SIDE if self.deploy else GRIP_SIDE) * rot[:, 2] + [0, 0, -GRIP_LOW]
        q, err = min((self.kin.solve(goal, guess, rot=rot, iters=300)
                      for guess in ([0, -0.5, 0.5, 1.2, 0, 0], self.q, [0, 0, 0, 1.2, 0, 0], [0, -1, 1, 1.2, 0, 0])),
                     key=lambda answer: answer[1])
        above, _ = self.kin.solve(goal + [0, 0, APPROACH], q, rot=rot)
        q[5] = above[5] = GRIP_OPEN
        gap = min(self.kin.clearance(self._live(), q), self.kin.clearance(self._live(), above))
        body = min(self.kin.body_clearance(q), self.kin.body_clearance(above))
        plan = {"goal": goal, "rot": rot, "q": q, "err": err, "jaw": GRIP_OPEN, "vial": pos.copy(), "gap": gap,
                "body": body, "side": side, "along": along, "spot": None}
        return plan, bool(err < 0.002 and gap >= CLEAR and body >= 0.005 and self._self_ok(q) and self._self_ok(above))

    def _plan_grasp(self):
        """The grasp for the vial where it lies now: the script's (jaws down, side SIDE, GRIP_ALONG toward the cap,
        scripted_hover) when it is clear and reachable. Otherwise (the jaws or camera holder would hit the rack, the
        hand would hit the shoulder, or it is out of reach) the vial is first moved: a grasp that is usable there
        (the other wrist side, or another point along the vial), a short carry to a spot where the script's grasp
        works (_spot), set down, and the plan is made again. Narrowing the jaws instead (tried: 0.45 rad) closes on
        top of the vial."""
        pos, axis = self._vial()
        flat = np.array([axis[0], axis[1], 0.0])
        flat /= np.linalg.norm(flat)
        plan, ok = self._grasp(pos, flat, SIDE, DEPLOY_GRIP_ALONG if self.deploy else GRIP_ALONG)
        hits = plan["gap"] < 0.003 or plan["err"] > 0.006 or plan["body"] < 0.003
        if self.deploy and not ok:      # no vial moves: grip it another way, the camera holder up first
            for side, along in ((SIDE, 0.02), (SIDE, 0.0), (SIDE, -0.02), (SIDE, -GRIP_ALONG), (-SIDE, GRIP_ALONG),
                                (-SIDE, 0.02), (-SIDE, 0.0), (-SIDE, -0.02), (-SIDE, -GRIP_ALONG)):
                other, ok = self._grasp(pos, flat, side, along)
                if ok:
                    plan = other
                    break
        if hits and self.moves < self.max_moves:   # a move costs ~4 s: only when the grasp would really hit or miss
            spot = self._spot(pos, flat)
            if spot is not None:
                for side, along in ((SIDE, 0.02), (SIDE, 0.0), (SIDE, -0.02), (-SIDE, GRIP_ALONG), (-SIDE, 0.02),
                                    (-SIDE, 0.0), (-SIDE, -0.02), (SIDE, -GRIP_ALONG), (-SIDE, -GRIP_ALONG)):
                    other, ok = self._grasp(pos, flat, side, along)
                    if ok:
                        plan = other
                        plan["spot"] = spot
                        break
        self.plan = plan

    def _spot(self, pos, flat):
        """Where to set the vial down so the script's grasp works there: the nearest of shifts 3-13 cm in 12
        directions (at equal distance, the one pointing most away from the rack), on the mat, within reach, 3 cm
        clear of the rack. None if none works. (Five directions up to 10 cm found no spot for 11 of the 18 scenes
        where the grasp hit the rack and another grasp could have moved the vial.)"""
        rack = self.d.body("rack")      # (not used in deploy: no vial moves)
        corner, yaw = rack.xpos[:2].copy(), np.arctan2(rack.xmat[3], rack.xmat[0])
        centre = corner + np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]) @ [0.06, 0.06]
        away = np.arctan2(*(pos[:2] - centre)[::-1])
        mat_low = np.array(scene.MAT_CENTER) - scene.MAT_HALF + 0.02
        mat_high = np.array(scene.MAT_CENTER) + scene.MAT_HALF - 0.02
        ends = np.outer([-0.067, 0.067], flat[:2])
        turns = sorted(np.radians(np.arange(0, 360, 30)), key=lambda a: abs(np.angle(np.exp(1j * a))))
        for distance in (0.03, 0.05, 0.07, 0.09, 0.11, 0.13):
            for turn in turns:
                xy = pos[:2] + distance * np.array([np.cos(away + turn), np.sin(away + turn)])
                if np.any(xy + ends < mat_low) or np.any(xy + ends > mat_high):
                    continue
                if not 0.12 <= np.linalg.norm(xy - PAN_XY) <= MAX_R - 0.01:
                    continue
                points = rack_frame(xy + np.outer(np.linspace(-0.067, 0.067, 5), flat[:2]), corner, yaw)
                gap = np.maximum(np.maximum(-points, points - 0.12), 0)
                if np.linalg.norm(gap, axis=1).min() < 0.03:
                    continue
                new = np.array([*xy, pos[2]])
                if self._grasp(new, flat, SIDE, GRIP_ALONG)[1]:
                    return new
        return None

    def _plan_turn(self):
        """Upright pose at the current xy, the vial's lower end BOTTOM_CLEAR + 1 cm above the rack top."""
        tip = self._tip()
        hang_up = scene.VIAL_L / 2 + self.plan["along"]       # tip above the lower end once upright
        z = max(RACK_TOP + BOTTOM_CLEAR + 0.01 + hang_up, tip[2])
        best = None
        for guess in (self.q, np.zeros(6), [0, -1, 1, 0, 1.5, 0]):
            q, err = self.kin.solve(np.array([*tip[:2], z]), guess, axis=self.plan["side"] * UP, iters=300)
            q[5] = self.jaw
            score = err + (0 if self._self_ok(q) else 1.0)     # an answer the guard would hold comes last
            if best is None or score < best[1]:
                best = (q, score)
        self.axis_cmd = self.plan["side"] * UP
        return best[0]

    # ---- the state machine ----
    def act(self, obs=None, target=None):
        """The next action (6, in [-1, 1]). deploy: obs is the policy's observation (so101.place.OBS) and target the
        joint targets the loop last sent; otherwise both come from env.data."""
        ctrl = np.asarray(target if target is not None else self.d.ctrl[:6], dtype=float)
        self.obs = obs
        if self.deploy:
            self.jaw_seen = (self.jaw_seen + [float(obs[5])])[-6:]
        if self.q is None:
            self._start(ctrl)
        self.n += 1
        self.t_phase += 1
        getattr(self, "_" + self.phase)()
        want = np.r_[self.q[:5], self.jaw]
        return np.clip((want - ctrl) / MAX_DELTA, -1, 1)

    def _rise(self):
        """Straight up to the travel height, keeping the orientation (the start pose has the tip at rack-top height)."""
        goal = np.array([*self.p_cmd[:2], max(Z_CLEAR, self.p_cmd[2])])
        if self._line(goal, V_SLOW if self.t_phase < 20 else V_TRAVEL, rot=self.r_cmd):
            self._plan_grasp()
            self.cross = self._joint_crossing(self.plan["jaw"])
            self._go("cross")

    def _cross(self):
        """Up to the cleared height, then across in joint space to above the grip point; jaws open up there."""
        q_from, path, height = self.cross
        if self.t_phase == 1:
            self.risen = self.p_cmd[2] >= height - 1e-4
            self.waypoint = 0
        if not self.risen:                                    # first straight up to the crossing height
            self.risen = self._line(np.array([*self.p_cmd[:2], height]), V_TRAVEL, rot=self.r_cmd)
            return
        self.jaw = self.plan["jaw"]
        if self._joints(path[self.waypoint], CROSS_RATE):
            self.waypoint += 1
            if self.waypoint == len(path):
                self.r_cmd = self.plan["rot"]
                self._go("descend")

    def _descend(self):
        """Straight down onto the grip point, following the vial if it moved a little; re-plan if it moved a lot."""
        pos, _ = self._vial()
        shift = pos - self.plan["vial"]
        if np.linalg.norm(shift[:2]) > 0.01:
            self._go("rise")
            return
        goal = self.plan["goal"] + [shift[0], shift[1], 0]
        if self.t_phase == 1:
            self.desc_from = self.kin.pose(self.q)        # where the crossing left the tip (maybe tilted, deploy)
            # deploy: the servos' own sag, the arm at rest up there and nothing touched yet (3 cm above the grip point
            # the jaws were already on the vial in some runs: the real tip is up to ~2 cm lower than believed)
            self.stall_base = self._short() if self.deploy else None
        self._trace()
        if self._line(goal, V_SLOW if np.linalg.norm(self.p_cmd - goal) < 0.02 else V_TRAVEL / 2, rot=self.plan["rot"],
                      start_rot=self.desc_from[1] if self.deploy else None, start=self.desc_from[0], home=self.plan["q"]):
            self._go("settle")

    def _short(self):
        """deploy: how far the tip (from the joint readings) stays above where it was sent (m)."""
        return float(self.kin.pose(self._q_seen())[0][2] - self.p_cmd[2])

    def _trace(self):
        """deploy: the stall signal each step of a descent and settle (to set the real arm's own threshold)."""
        if self.deploy and self.stall_base is not None:
            self.trace.append((self.n, self.phase, self._short() - self.stall_base, float(self._tip()[2])))

    def _settle(self):
        self._trace()
        if self.t_phase >= 6:                                 # let the arm catch up with its target
            self.stalls.append(self._short() - self.stall_base if self.deploy and self.stall_base is not None else None)
            if (self.deploy and self.unsticks < self.max_unsticks and self.stall_base is not None
                    and self.stalls[-1] > DEPLOY_STALL):
                self.unsticks += 1
                self._go("unstick")
                return
            self.jaw = JAW_CLOSE
            self._go("close")

    def _unstick(self):
        """deploy: the arm stopped DEPLOY_STALL short of the grip point, so a jaw is on the vial: the tip is off
        sideways by more than the gripper check corrected (it reads the tip error 8.5+ cm up; the error changes with
        height). Mostly the fixed jaw: it starts 9 mm from the vial's edge, the open moving jaw 33 mm. Up 3 cm,
        DEPLOY_UNSTICK_SHIFT toward the moving jaw's side (the second time back past the start, to the other side),
        down again."""
        if self._line(self.plan["goal"] + [0, 0, 0.03], V_SLOW, rot=self.plan["rot"]):
            sign = -1.0 if self.unsticks == 1 else 2.0
            self.plan["goal"] = self.plan["goal"] + sign * DEPLOY_UNSTICK_SHIFT * self.plan["rot"][:, 2]
            self._go("descend")

    def _close(self):
        jaw_speed = self._jaw_speed()
        if self.t_phase >= 42 or (self.t_phase >= 15 and jaw_speed < 0.05):
            self.grasps += 1
            self.lift_from = self._vial()[0][2]
            self._go("lift")

    def _lift(self):
        """Straight up; after 2.5 cm check the vial came along, else open and try again. A vial picked only to be
        moved (plan["spot"]) goes up 3 cm, across and down again instead."""
        if self.t_phase == 25 and not self._holding():
            self._regrasp()
            return
        if self.plan["spot"] is not None:
            if self._line(self.plan["goal"] + [0, 0, 0.03], V_SLOW, rot=self.plan["rot"]) and self.t_phase > 25:
                self._go("shift")
            return
        if self.t_phase == 1:
            self.turn_z = self.kin.pose(self._plan_turn())[0][2]
            self.turn_early = True
        goal = np.array([*self.plan["goal"][:2], self.turn_z])
        there = self._line(goal, V_SLOW if self.t_phase < 25 else V_LIFT, rot=self.plan["rot"])
        if self.turn_early and self.t_phase > 25 and self.p_cmd[2] >= Z_TURN_FROM:
            # turn on the way up, as the script does, if the swing to the upright pose clears the rack
            self.turn_early = False
            q_turn, hand = self._plan_turn(), self._vial_in_hand()
            if all(self.kin.clearance(self._live(), self.q + f * (q_turn - self.q), hand) >= CLEAR
                   and self._self_ok(self.q + f * (q_turn - self.q)) for f in np.linspace(0, 1, 9)):
                self.q_turn = q_turn
                self._go("turn")
                return
        if there:
            if not self._holding():
                self._regrasp()
                return
            self.q_turn = self._plan_turn()
            self._go("turn")

    def _shift(self):
        """Carry the vial (3 cm up) to the planned spot, put it down, let go, and plan again from there."""
        if not self._holding():
            self._dropped()
            return
        to = self.plan["goal"] + (self.plan["spot"] - self.plan["vial"])
        if self._line(to + [0, 0, 0.03], V_SHIFT, rot=self.plan["rot"]):
            self._go("put")

    def _put(self):
        to = self.plan["goal"] + (self.plan["spot"] - self.plan["vial"])
        if self._line(to + [0, 0, 0.004], V_SLOW / 2, rot=self.plan["rot"]):
            if self.jaw != GRIP_OPEN:
                self.jaw, self.t_open = GRIP_OPEN, self.t_phase
            if self.t_phase - self.t_open > 15:      # jaws open, vial resting
                self.moves += 1
                self._go("rise")

    def _regrasp(self):
        if self.grasps >= self.max_grasps:      # deploy: reopening after an empty close ends the run anyway
            self._go("done")
            return
        self.jaw = GRIP_OPEN if self.kin.clearance(self._live(), np.r_[self.q[:5], GRIP_OPEN]) > CLEAR else JAW_RELEASE
        self._go("rise")

    def _turn(self):
        """Turn the vial upright in place, in joint space (as the script)."""
        if not self._holding():
            self._dropped()
            return
        if self._joints(self.q_turn, TURN_RATE):
            if self.t_phase > 8:
                self._go("carry")

    def _upright_axis(self):
        """Jaw axis that stands the vial (not the jaws) upright: the jaw axis turned by the vial's tilt."""
        _, axis = self._vial()
        jaw_y = self._hand()[2][:, 1]
        wanted = _rotation(axis, UP) @ jaw_y
        self.axis_cmd = self.axis_cmd + 0.1 * (wanted - self.axis_cmd)   # smoothed: the measurement jitters
        self.axis_cmd /= np.linalg.norm(self.axis_cmd)
        return self.axis_cmd

    def _aim(self):
        """Where the tip should be (xy) so the vial's lower end sits over the slot."""
        slot = self._slot()
        return slot + (self._tip()[:2] - self._bottom()[:2]), slot

    def _aim_step(self):
        """Nudge the commanded tip's xy by the lower end's remaining miss (integral: the servos sag, so the tip
        settles off its target and a one-shot aim keeps that offset). At most 1.5 mm per step."""
        slot = self._slot()
        miss = slot - self._bottom()[:2]
        self.aim_xy = self.aim_xy + np.clip(AIM_GAIN * miss, -0.0015, 0.0015)
        if self.deploy:
            drift = self.aim_xy - self.aim_from
            self.aim_xy = self.aim_from + drift * min(1.0, DEPLOY_AIM_MAX / max(np.linalg.norm(drift), 1e-9))
        return float(np.linalg.norm(miss))

    def _carry(self):
        if not self._holding():
            self._dropped()
            return
        aim, _ = self._aim()
        hang = self._tip()[2] - self._bottom()[2]
        z = RACK_TOP + BOTTOM_CLEAR + hang
        if self.t_phase == 1:
            self.carry_z = self._crossing(self.p_cmd, np.array([*aim, z]), max(z, self.p_cmd[2] - 0.02), None,
                                          self.plan["side"] * UP, self._vial_in_hand())
        if self._line(np.array([*aim, self.carry_z]), DEPLOY_V_CARRY if self.deploy else V_CARRY,
                      axis=self._upright_axis()):
            self._go("align")

    def _align(self):
        """Come down to just above the rack and hover until the vial's lower end is over the slot (or 1.5 s)."""
        if not self._holding():
            self._dropped()
            return
        if self.t_phase == 1:
            self.aim_xy = self.p_cmd[:2].copy()
            if not hasattr(self, "aim_from"):
                self.aim_from = self.aim_xy.copy()            # deploy: the drift cap's centre (the first align's)
        off = self._aim_step()
        hang = self._tip()[2] - self._bottom()[2]
        z = RACK_TOP + 0.012 + hang
        there = self._line(np.array([*self.aim_xy, z]), V_SLOW, axis=self._upright_axis())
        if (self.t_phase > 12 and off < 0.004 and there) or self.t_phase > 90:
            self.blocked = 0
            self._go("lower")

    def _lower(self):
        """Down into the hole, aim corrected every step; if the vial stops on the rim, back up and try again."""
        if not self._holding():
            bottom = self._bottom()
            if np.linalg.norm(bottom[:2] - self._slot()) < SLOT_TOL and bottom[2] < RACK_TOP:
                self.jaw = JAW_RELEASE
                self._go("release")
            else:
                self._dropped()
            return
        self._aim_step()
        hang = self._tip()[2] - self._bottom()[2]
        goal = np.array([*self.aim_xy, SLOT_FLOOR + (DEPLOY_RELEASE_UP if self.deploy else RELEASE_UP) + hang])
        done = self._line(goal, V_LOWER, axis=self._upright_axis())
        stuck = self.p_cmd[2] < self._tip()[2] - 0.015 and self._bottom()[2] > RACK_TOP - 0.01
        self.blocked = self.blocked + 1 if stuck else 0
        if self.blocked >= 5:                                  # resting on the rim: back up, re-aim, try again
            self.lowers += 1
            if self.lowers >= MAX_LOWERS:
                self.jaw = JAW_RELEASE
                self._go("release")
            else:
                self.p_cmd[2] = self._tip()[2] + 0.02
                self._go("align")
        elif done:
            self.t_done = getattr(self, "t_done", 0) + 1
            if self.t_done >= 8:                               # let the arm catch up with the last target
                self.jaw = JAW_RELEASE
                self._go("release")

    def _release(self):
        if self.deploy:
            self._release_deploy()
            return
        self._release_sim()

    def _release_deploy(self):
        """Open, slide the hand DEPLOY_SLIDE across the jaws toward the fixed jaw's side (tip frame -z: the fixed jaw
        sits ~13 mm from the vial's axis on that side, the open moving jaw ~40 mm on the other), so the fixed jaw leaves
        the cap's lip, then straight up. All inside the AFTER_RELEASE (60) steps the control loop runs after the jaw
        target passes 0.3 (~10 steps in). Lifting at once left the fixed jaw under the cap's lip and pulled the vial
        back up (2026-12-06, 73 of 200 runs in the loop); backing out along the fingers knocked it over. The vial is let
        go DEPLOY_RELEASE_UP above the slot floor; the tracker can't see it after the release."""
        if self.t_phase == 12:
            across = self._hand()[2][:, 2]
            away = -np.array([across[0], across[1], 0.0])
            self.slide_to = self.p_cmd + DEPLOY_SLIDE * away / max(np.linalg.norm(away), 1e-6)
        if 12 <= self.t_phase < 12 + DEPLOY_SLIDE_STEPS:
            self._line(self.slide_to, DEPLOY_SLIDE / (DEPLOY_SLIDE_STEPS * DT), axis=self.axis_cmd)
        elif self.t_phase >= 12 + DEPLOY_SLIDE_STEPS:
            self.slide_to = self.slide_to + [0, 0, V_SLOW * DT]
            self._line(self.slide_to, V_SLOW, axis=self.axis_cmd)

    def _release_sim(self):
        """Open; if the vial still hangs on the fixed jaw (its cap's lip on the jaw tip: without the demo noise 28 of
        400 were pulled back out by the retreat), lower the hand until it stands on the slot floor, slide the fixed
        jaw 5 mm off it, then go up."""
        if self.t_phase == 1:
            self.down_to = self.slide_to = None
        if self.t_phase == 16:
            hanging = self._bottom()[2] - SLOT_FLOOR
            self.down_to = self.p_cmd - [0, 0, float(np.clip(hanging + 0.002, 0, 0.03))] if hanging > 0.006 else None
        if self.t_phase > 16 and self.down_to is not None and self.slide_to is None:
            if self._line(self.down_to, V_SLOW, axis=self.axis_cmd) or self._bottom()[2] < SLOT_FLOOR + 0.002:
                pos, axis = self._vial()
                jaw = self._hand()[3].mean(0)
                off = jaw - (pos + ((jaw - pos) @ axis) * axis)
                off[2] = 0
                self.slide_to = self.p_cmd + 0.005 * off / max(np.linalg.norm(off), 1e-6)
                self.t_slide = self.t_phase
            return
        if self.slide_to is not None and self.t_phase - self.t_slide < 12:
            self._line(self.slide_to, V_SLOW / 2, axis=self.axis_cmd)
            return
        if self.t_phase >= 24:
            self.retreat_z = self.p_cmd[2] + 0.07
            self._go("retreat")

    def _retreat(self):
        """Straight up, out of the way (a joint-space back-away swung the wrist into the rack)."""
        if self._line(np.array([*self.p_cmd[:2], self.retreat_z]), V_SLOW, axis=self.axis_cmd):
            self._go("done")

    def _dropped(self):
        """Lost the vial before the slot: grasp it again if it lies on the mat clear of the rack, else stop."""
        pos, axis = self._vial()
        lying = abs(axis[2]) < 0.4 and pos[2] < scene.MAT_TOP + 0.03
        if lying and self.grasps < self.max_grasps:
            self.jaw = JAW_RELEASE
            self.p_cmd = self._tip()
            self._go("rise")
        else:
            self._go("done")

    def _done(self):
        pass
