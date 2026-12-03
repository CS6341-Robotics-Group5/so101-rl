"""Tower of Hanoi kit in sim: base with 3 pegs + 3 rings (hardware/print_kit). Step 1 of the Hanoi pipeline
(scene -> scripted move -> demos -> BC copy, the same path as place.py -> policy-slow).

Grip: top-down, jaws across the ring's outer diameter (all three rings fit the jaw). The side grip fails (the wrist
lands on a neighbouring peg). Top-down needs the peg to stay out of the palm and the carry over the peg tips to stay
low enough for the hand to point down, so the pegs are shorter than printed (tip 58 mm, not 84).
Script success, 128 random moves / 48 full 7-move solves (2026-12-02): short pegs 125/128 and 37/48; as printed
65/128; 24 mm spacers under the rings (LIFT) 106/128 (single moves measured before the grip-offset fix).
"""
import json
import os

import mujoco
import numpy as np

from so101 import scene
from so101.lift import PAN_XY
from so101.place import _driver

# Kit (make_print_kit.py), metres. Heights are from the base's underside.
BASE_R, BASE_T = 0.080, 0.008
PEG_R, PEG_ANGLES = 0.047, np.radians([90, 210, 330])
PEG_SHAFT_R, PEG_SHAFT_TOP, PEG_TIP_R, PEG_TIP = 0.008, 0.050, 0.004, 0.058   # printed: 0.070, 0.003, 0.084
RING_OD = (0.034, 0.044, 0.054)   # ring 0 small (blue), 1 medium (red), 2 large (grey)
RING_HOLE, RING_H = 0.022, 0.020
RING_MASS = (0.012, 0.020, 0.030)  # TODO: weigh the printed rings (30 % gyroid)
RING_RGBA = ([0.1, 0.3, 0.9, 1], [0.85, 0.1, 0.1, 1], [0.55, 0.55, 0.55, 1])
KIT_FRICTION = [0.4, 5e-3, 1e-4]   # PLA on PLA  # TODO: measure
KIT_SOLREF = [0.01, 1]             # stiffer than the 0.02 default (as the jaws): light rings sank into the base and jittered
LIFT = 0.0                         # rings rest this far above the base top (a spacer sleeve on each peg); 0: on the base
COLLAR_R = 0.015                   # under the smallest ring (17 mm), over the 8 mm shaft
SEGMENTS = 16                      # boxes per ring
CYL, BOX, MESH = scene.CYL, scene.BOX, mujoco.mjtGeom.mjGEOM_MESH


def add_hanoi(spec):
    """Base + pegs (one freejoint body, like the rack) and 3 rings (freejoint each), parked off the mat."""
    # one convex mesh per peg: shaft + cone (MuJoCo collides meshes as their convex hull, exact for this shape)
    a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    ring_pts = lambda r, z: np.column_stack([r * np.cos(a), r * np.sin(a), np.full_like(a, z)])
    peg = np.vstack([ring_pts(PEG_SHAFT_R, BASE_T), ring_pts(PEG_SHAFT_R, PEG_SHAFT_TOP), ring_pts(PEG_TIP_R, PEG_TIP)])
    spec.add_mesh(name="hanoi_peg", uservert=peg.flatten())
    kit = spec.worldbody.add_body(name="hanoi", pos=[scene.PARK_X, -0.35, 0.001])
    kit.add_freejoint(name="hanoi_free")
    # Collision bits (a pair collides when one's contype shares a bit with the other's conaffinity). Two contact
    # problems found by dropping and stacking rings (2026-11-30):
    # - box-on-cylinder: a ring dropped flat on the disc rocked up to 16 deg on its own and fell off. So rings never
    #   touch the disc (contype 4: only the mat and the arm, bit 1, hit it) and land on an invisible square instead.
    # - ring-on-ring as boxes: 16 x 16 segment pairs, ~220 contacts per stacked pair; the solver left them unresolved
    #   and kicked rings off at up to 5 m/s (stacks held 10-21 of 24). So ring boxes (contype 2, conaffinity 1) don't
    #   touch each other; a ring rests on the one below on 4 feet (contype 16, conaffinity 2).
    # Ring boxes still hit the mat, pegs and jaws (bit 1). The square (contype 8, conaffinity 16) takes only the feet:
    # 16 boxes resting on it hopped and launched a lone ring off a short peg (2026-12-02).
    kit.add_geom(name="hanoi_base", type=CYL, size=[BASE_R, BASE_T / 2, 0], pos=[0, 0, BASE_T / 2], mass=0.1,
                 contype=4, conaffinity=1, friction=KIT_FRICTION, solref=KIT_SOLREF, rgba=[0.75, 0.75, 0.78, 1])
    # ponytail: corners reach 106 mm vs the disc's 80; a ring knocked off at 45 deg could rest on one. Ring footprints
    # reach 47 + 27 = 74 mm, so 75 is the smallest square that holds them
    kit.add_geom(name="hanoi_ring_floor", type=BOX, size=[0.075, 0.075, BASE_T / 2], pos=[0, 0, BASE_T / 2 + LIFT], mass=0,
                 contype=8, conaffinity=16, group=3, friction=KIT_FRICTION, solref=KIT_SOLREF, rgba=[0, 0, 0, 0])
    for i, (x, y) in enumerate(peg_offsets()):
        # the mesh is recentred on its own centroid when compiled; pos/refpos=0 keeps it where we put the vertices
        if LIFT:   # visible collar; rings rest on the raised invisible square (contype 4: only the arm hits it)
            kit.add_geom(name=f"hanoi_collar{i}", type=CYL, size=[COLLAR_R, LIFT / 2, 0], pos=[x, y, BASE_T + LIFT / 2],
                         mass=0.003, contype=4, conaffinity=1, friction=KIT_FRICTION, solref=KIT_SOLREF,
                         rgba=[1, 0.55, 0.1, 1])
        kit.add_geom(name=f"hanoi_peg{i}", type=MESH, meshname="hanoi_peg", pos=[x, y, 0], mass=0.007,
                     friction=KIT_FRICTION, solref=KIT_SOLREF, rgba=[0.75, 0.75, 0.78, 1])
    for k, od in enumerate(RING_OD):
        # ponytail: hole chamfers left out, the peg cone does the centring; add them if rings catch on the tip
        ring = spec.worldbody.add_body(name=f"ring{k}", pos=[scene.PARK_X - 0.1, -0.35 + 0.07 * k, 0.02])
        ring.add_freejoint(name=f"ring{k}_free")
        r_in, r_out = RING_HOLE / 2, od / 2
        for s in range(SEGMENTS):     # a hollow cylinder from boxes (origin = ring centre, mid-height)
            yaw = 2 * np.pi * s / SEGMENTS
            r_mid = (r_in + r_out) / 2
            ring.add_geom(name=f"ring{k}_s{s}", type=BOX, size=[(r_out - r_in) / 2, r_out * np.tan(np.pi / SEGMENTS),
                          RING_H / 2], pos=[r_mid * np.cos(yaw), r_mid * np.sin(yaw), 0],
                          quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)], mass=RING_MASS[k] / SEGMENTS, contype=2,
                          conaffinity=1, friction=KIT_FRICTION, solref=KIT_SOLREF, rgba=RING_RGBA[k])
        # ponytail: feet only on the bottom, so a ring swung sideways into another passes through it; the carry
        # height (above the peg tips) keeps rings apart unless something already went wrong
        for f in range(4):            # 13.5 mm out: on the top face (11-17 mm) of any ring, even the small one
            yaw = np.pi / 4 + np.pi / 2 * f
            ring.add_geom(name=f"ring{k}_foot{f}", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.002, 0, 0], mass=0,
                          pos=[0.0135 * np.cos(yaw), 0.0135 * np.sin(yaw), -RING_H / 2 + 0.002], contype=16,
                          conaffinity=2, friction=KIT_FRICTION, solref=KIT_SOLREF, rgba=RING_RGBA[k])


def peg_offsets():
    """Peg (x, y) in the kit's frame."""
    return PEG_R * np.column_stack([np.cos(PEG_ANGLES), np.sin(PEG_ANGLES)])


def build_model():
    """The lightbox scene (scene.build_scene) plus the kit, compiled in memory (scene_lightbox.xml is untouched)."""
    spec = scene.build_scene()
    for wall in ("wall_back", "wall_left", "wall_right"):   # the Hanoi bench is an open table (wall camera, 2026-11-30)
        spec.delete(spec.geom(wall))
    add_hanoi(spec)
    add_wall_camera(spec)
    return spec.compile()


def add_wall_camera(spec, path=os.path.join(os.path.dirname(__file__), "..", "lift", "camera.json")):
    """Sim camera "wall" at the lab wall camera's calibrated pose (lift/camera.json, robot frame), so sim renders
    line up with the real frames. OpenCV's camera looks along +z with y down; MuJoCo's along -z with y up."""
    cam = json.load(open(path))
    world_to_cam = np.array(cam["R"])
    K, (width, height) = np.array(cam["K"]), cam["size"]
    spec.worldbody.add_camera(name="wall", pos=-world_to_cam.T @ cam["t"],
                              xyaxes=[*world_to_cam[0], *-world_to_cam[1]],
                              fovy=np.degrees(2 * np.arctan(height / 2 / K[1, 1])))


def peg_xy(data, peg):
    """World (x, y) of peg 0-2; follows the base if it gets pushed."""
    kit = data.body("hanoi")
    return (kit.xpos + kit.xmat.reshape(3, 3) @ [*peg_offsets()[peg], 0])[:2]


def place_kit(model, data, center, yaw, stacks):
    """Base on the mat at center (x, y) turned yaw; stacks = 3 lists of ring ids, bottom first, e.g. [[2, 1, 0], [], []]."""
    scene.place_free_body(model, data, "hanoi", [*center, scene.MAT_TOP], [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    mujoco.mj_kinematics(model, data)
    for peg, stack in enumerate(stacks):
        for level, k in enumerate(stack):
            scene.place_free_body(model, data, f"ring{k}",
                                  [*peg_xy(data, peg), ring_z(level)])


def ring_pos(data, k):
    return data.body(f"ring{k}").xpos.copy()


def on_peg(data, k, peg, level, tol=0.004):
    """Ring k sits on peg at stack level (0 = on the base): centred within tol and at that height (3 mm)."""
    pos = ring_pos(data, k)
    return bool(np.linalg.norm(pos[:2] - peg_xy(data, peg)) < tol
                and abs(pos[2] - ring_z(level)) < 0.003)


# ---- scripted move (the "expert" the BC copy will learn from, like place.scripted_place) ----
# Top-down grip (fingers straight down, jaws closing across the ring's outer diameter). The side grip (fingers level)
# failed 360/360 in sim: the wrist trails at ring height and lands on the near peg. Top-down only needs the peg to stay
# out of the palm: the peg may reach ~58 mm above the fingertips (jaw probe, 2026-12-02), so LIFT raises the rings.
DEPTH = 0.002        # ring centre this far above the fingertips: tips 6 mm above its bottom, clear of the wider ring below
FIXED_JAW_Z = -0.019  # the fixed jaw's inner face, along the tip's z (the moving jaw is on +z)
JAW_CLEAR = 0.003    # ring edge this far off the fixed jaw
JAW_OPEN = (0.5, 0.6, 0.8)          # per ring, small to large: moving jaw 7-11 mm off the ring's edge. Wider, closing swept
                                    # the jaw down through ~7 cm out and into the next stack (fully open it swings up)
JAW_CLOSE = -0.17                   # target past the ring, so the jaw squeezes it (as the vial)
JAW_SIDE = 1                        # 1: fixed jaw on the kit's outside, moving jaw opens toward the centre; -1: flipped
CARRY_CLEAR = 0.015  # carried ring's bottom this far above the peg tips
DROP = 0.004         # let go with the ring's bottom this far above where it will rest
UP = np.array([0.0, 0.0, 1.0])


def grip_rotation(jaw):
    """Goal tip frame (columns x, y, z): fingers straight down, jaws closing along horizontal unit jaw (z)."""
    return np.column_stack([-UP, np.cross(jaw, -UP), jaw])


def inward(data, peg):
    """Horizontal unit vector from peg toward the kit centre. With the jaw z along it, the fixed jaw (on -z) sits on
    the outside of the kit and the moving jaw opens into the gap between the other two pegs. Closing sideways to the
    arm instead put the fixed jaw's wide paddle against a neighbouring peg (64 scenes, 2026-12-02)."""
    v = np.array([*(data.body("hanoi").xpos[:2] - peg_xy(data, peg)), 0.0])
    return v / np.linalg.norm(v)


def tip_for(center, k, rotation, grip=None):
    """Tip position holding ring k (centre at center) in tip frame rotation. grip: the ring centre in the tip frame
    as measured once held (None: where the grasp aims it)."""
    if grip is not None:
        return center - rotation @ grip
    return center + DEPTH * rotation[:, 0] - (RING_OD[k] / 2 + FIXED_JAW_Z + JAW_CLEAR) * rotation[:, 2]


def ring_ik(model, center, k, jaw, start, grip=None, iters=300):
    """Joint angles holding ring k at center, and the position error (m). Position comes first; the hand gets as
    near grip_rotation as the arm allows (straight down only reaches ~6 cm above the mat, IK sweep 2026-12-02, so it
    tilts higher up). jaw: the horizontal direction the jaws close along. The ring offset is taken in the frame actually reached, so the grip holds while tilted.
    """
    scratch, tip = mujoco.MjData(model), model.site("gripperframe").id
    goal, joints = grip_rotation(jaw), np.array(start, dtype=float)
    jac_pos, jac_rot = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    for i in range(iters):
        scratch.qpos[:6] = joints
        mujoco.mj_kinematics(model, scratch)
        mujoco.mj_comPos(model, scratch)
        rotation = scratch.site_xmat[tip].reshape(3, 3)
        err_p = tip_for(center, k, rotation, grip) - scratch.site_xpos[tip]
        err_r = 0.5 * sum(np.cross(rotation[:, i], goal[:, i]) for i in range(3))
        mujoco.mj_jacSite(model, scratch, jac_pos, jac_rot, tip)
        jacobian = np.vstack([jac_pos[:, :5], jac_rot[:, :5]])
        # as lift.ik (rotation weighted 0.5) for the first half, to find the hand angle; then 0.02 so an unreachable hand angle can't pull the tip off
        # (at 0.1 the tip ended ~6 mm off and the carry never left the src peg; projecting the rotation into the
        # position's null space ignored the joint limits and diverged)
        step = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 1e-4 * np.eye(6), np.concatenate([err_p, (0.5 if i < iters // 2 else 0.02) * err_r]))
        joints[:5] = np.clip(joints[:5] + step, model.jnt_range[:5, 0], model.jnt_range[:5, 1])
    return joints, float(np.linalg.norm(err_p))


def ring_z(level):
    """Height of a ring's centre sitting at stack level (0 = lowest)."""
    return scene.MAT_TOP + BASE_T + LIFT + RING_H * (level + 0.5)


CARRY_Z = scene.MAT_TOP + PEG_TIP + CARRY_CLEAR + RING_H / 2       # ring centre height while carried


def scripted_move(model, data, k, src, dst, level, record=None):
    """Hand-written (no RL): take ring k off the top of peg src and put it on peg dst at stack level.
    Open -> above the ring -> straight down around it -> close -> straight up until it clears the peg tips -> carry
    along a straight line -> aim by where the ring really is -> lower until just above where it will rest -> let go
    -> back up. record(data) is called every 8 physics steps, as in scripted_place."""
    sim, glide = _driver(model, data, record)
    center, grip = ring_pos(data, k), None
    guesses = (data.qpos[:6].copy(), [0, -1, 1, 1.5, 0, 0], [0, -0.5, 0.5, 1.5, 1.5, 0], [0, -0.5, 0.5, 1.5, -1.5, 0])
    jaw, jaw_dst = JAW_SIDE * inward(data, src), JAW_SIDE * inward(data, dst)
    joints, _ = min((ring_ik(model, np.array([*center[:2], CARRY_Z]), k, jaw, g) for g in guesses), key=lambda r: r[1])
    data.ctrl[5] = JAW_OPEN[k]
    sim(0.5)
    high, _ = ring_ik(model, np.array([*center[:2], CARRY_Z + 0.04]), k, jaw, joints, grip)
    glide(high, 1.5)                    # well above the ring first: a joint-space swing dips, and the open jaw caught peg tips
    glide(joints, 0.5)                  # above the ring, jaw open
    for z in np.linspace(CARRY_Z, center[2], max(int((CARRY_Z - center[2]) / 0.01), 1) + 1)[1:]:
        joints, _ = ring_ik(model, np.array([*center[:2], z]), k, jaw, joints, grip)   # straight down, 1 cm steps
        data.ctrl[:5] = joints[:5]
        sim(0.15)
    sim(0.3)
    data.ctrl[5] = JAW_CLOSE
    sim(0.7)
    tip = model.site("gripperframe").id
    # closing pushes the ring ~3 mm toward the fixed jaw: hold it where it really is, or every later waypoint drags
    # the ring (and through its peg, the base) by that much. Base slid ~1 cm a move before this (2026-12-02)
    grip = data.site_xmat[tip].reshape(3, 3).T @ (ring_pos(data, k) - data.site_xpos[tip])
    here = ring_pos(data, k)[:2]
    for z in np.linspace(center[2], CARRY_Z, max(int((CARRY_Z - center[2]) / 0.01), 1) + 1)[1:]:
        joints, _ = ring_ik(model, np.array([*here, z]), k, jaw, joints, grip)   # straight up, 1 cm steps: one joint-space
        glide(joints, 0.15)                                                 # glide arced the ring into the next stack
    target = peg_xy(data, dst)
    jaw_src = jaw
    for fraction in np.linspace(0, 1, 11)[1:]:   # a straight line in space, 10 IK waypoints (as scripted_hover)
        jaw = (1 - fraction) * jaw_src + fraction * jaw_dst   # turning the held ring to face dst's centre
        jaw /= np.linalg.norm(jaw)
        joints, _ = ring_ik(model, np.array([*(here + fraction * (target - here)), CARRY_Z]), k, jaw, joints, grip)
        glide(joints, 0.15)
    sim(0.5)
    aim = target.copy()
    for _ in range(3):                  # the ring sits a few mm off where the tip thinks: aim by the real ring
        aim += np.clip(target - ring_pos(data, k)[:2], -0.02, 0.02)   # clipped: a dropped ring can't drag it off
        joints, _ = ring_ik(model, np.array([*aim, CARRY_Z]), k, jaw, joints, grip)
        glide(joints, 0.3)
        sim(0.3)
    for z in np.linspace(CARRY_Z, ring_z(level) + DROP, 6)[1:]:
        joints, _ = ring_ik(model, np.array([*aim, z]), k, jaw, joints, grip)   # down over the peg
        glide(joints, 0.25)
    sim(0.3)
    data.ctrl[5] = JAW_OPEN[k]             # let go
    sim(0.7)
    joints, _ = ring_ik(model, np.array([*aim, CARRY_Z + 0.02]), k, jaw, joints, grip)
    glide(joints, 1.0)                  # back up
    sim(1.0)


# ---- scenes and success ----
BASE_REACH = (0.11, 0.21)   # every peg this far from the pan axis. Top-down needs the hand straight down at the ring,
                            # which the arm only reaches close in (src pegs past 21 cm: 24/45 vs 68/83, 2026-12-02)
YAW_JITTER = np.radians(10)  # the kit is set down at one yaw (peg 1 toward the robot) give or take this


def legal_moves(stacks):
    """(ring, src, dst) for every legal move: a top ring onto an empty peg or a larger ring."""
    return [(stacks[src][-1], src, dst) for src in range(3) if stacks[src] for dst in range(3)
            if dst != src and (not stacks[dst] or stacks[dst][-1] > stacks[src][-1])]


def sample_hanoi(rng, yaw=None):
    """A move scene: base on the mat with every peg in BASE_REACH, peg 1 pointing at the robot (yaw None: +- YAW_JITTER;
    else turned yaw from there), a random legal
    arrangement (each ring on a random peg; size order is forced, so all 27 are legal), and a random legal move."""
    mat_low = np.array(scene.MAT_CENTER) - scene.MAT_HALF + BASE_R
    mat_high = np.array(scene.MAT_CENTER) + scene.MAT_HALF - BASE_R
    while True:
        center = rng.uniform(mat_low, mat_high)
        # peg 1 sits at 210 deg in the kit frame: turn it to face the pan axis
        toward = np.arctan2(*(PAN_XY - center)[::-1]) - PEG_ANGLES[1]
        base_yaw = toward + (rng.uniform(-YAW_JITTER, YAW_JITTER) if yaw is None else yaw)
        rot = np.array([[np.cos(base_yaw), -np.sin(base_yaw)], [np.sin(base_yaw), np.cos(base_yaw)]])
        reach = np.linalg.norm(center + peg_offsets() @ rot.T - PAN_XY, axis=1)
        if BASE_REACH[0] <= reach.min() and reach.max() <= BASE_REACH[1]:
            break
    pegs = rng.integers(3, size=3)
    stacks = [[k for k in (2, 1, 0) if pegs[k] == p] for p in range(3)]
    moves = legal_moves(stacks)
    k, src, dst = moves[rng.integers(len(moves))]
    return {"center": center, "yaw": base_yaw, "stacks": stacks, "ring": k, "src": src, "dst": dst}


def after_move(stacks, k, src, dst):
    new = [list(s) for s in stacks]
    new[dst].append(new[src].pop())
    return new


def move_done(model, data, stacks, base0):
    """Success: every ring where stacks says (centred within 4 mm, right height), none touching the robot, and the
    base moved less than 1 cm from base0 (its xy at the start)."""
    robot = model.body("base").id
    pairs = model.geom_bodyid[data.contact.geom[:data.ncon]]
    rings = {model.body(f"ring{k}").id for k in range(3)}
    held = any(model.body_rootid[a] == robot and b in rings or model.body_rootid[b] == robot and a in rings
               for a, b in pairs)
    return bool(not held and np.linalg.norm(data.body("hanoi").xpos[:2] - base0) < 0.01
                and all(on_peg(data, k, p, level) for p, stack in enumerate(stacks) for level, k in enumerate(stack)))


def run_scene(seed, yaw=None):
    """Play the script on scene seed; returns the scene and whether the move succeeded."""
    from so101 import sampler
    model = build_model()
    data = mujoco.MjData(model)
    rng = np.random.default_rng(seed)
    sc = sample_hanoi(rng, yaw)
    data.qpos[:6] = data.ctrl[:6] = sampler.HOME + rng.uniform(-0.1, 0.1, 6)
    place_kit(model, data, sc["center"], sc["yaw"], sc["stacks"])
    mujoco.mj_step(model, data, nstep=120)
    base0 = data.body("hanoi").xpos[:2].copy()
    scripted_move(model, data, sc["ring"], sc["src"], sc["dst"], len(sc["stacks"][sc["dst"]]))
    return {**sc, "seed": seed, "ok": move_done(model, data, after_move(sc["stacks"], sc["ring"], sc["src"], sc["dst"]), base0)}


if __name__ == "__main__":
    # self-check, arm at HOME: full stacks settle on every peg at 8 base turns; each ring dropped onto the larger ones
    # from up to 7 mm off centre slides down the cone and lands flat. (Before the contact fixes in add_hanoi: 10/24, 15/18.)
    from so101 import sampler
    model = build_model()
    data = mujoco.MjData(model)

    def reset(stacks, yaw=0.3):
        mujoco.mj_resetData(model, data)
        data.qpos[:6] = data.ctrl[:6] = sampler.HOME
        place_kit(model, data, (0.27, 0.0), yaw, stacks)
        mujoco.mj_kinematics(model, data)

    for yaw in np.linspace(0, 2, 8):
        for peg in range(3):
            reset([[2, 1, 0] if p == peg else [] for p in range(3)], yaw)
            mujoco.mj_step(model, data, nstep=480)
            assert all(on_peg(data, k, peg, level) for level, k in enumerate([2, 1, 0])), (yaw, peg)
    for k in range(3):
        below = [r for r in (2, 1) if r > k]
        for off, bottom in ((0, 0.09), (0.004, 0.08), (0.006, 0.08), (0.007, 0.08), (0, 0.04), (0.003, 0.03)):
            reset([[], below, []])
            bottom = max(bottom, BASE_T + LIFT + RING_H * len(below) + 0.005)
            scene.place_free_body(model, data, f"ring{k}", [*(peg_xy(data, 1) + [off, 0]), scene.MAT_TOP + bottom + RING_H / 2])
            mujoco.mj_step(model, data, nstep=480)
            assert on_peg(data, k, 1, len(below)), (k, off, bottom, ring_pos(data, k))
    print("24/24 stacks settled, 18/18 drops landed")
    renderer = mujoco.Renderer(model, 480, 640)
    reset([[2, 1], [], [0]], 0.3)
    mujoco.mj_step(model, data, nstep=240)
    renderer.update_scene(data, camera="c920")
    import cv2
    cv2.imwrite("hanoi_check.png", renderer.render()[:, :, ::-1])   # RGB -> OpenCV's BGR
    print("wrote hanoi_check.png")
