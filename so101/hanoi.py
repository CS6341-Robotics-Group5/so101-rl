"""Tower of Hanoi kit in sim: base with 3 pegs + 3 rings (hardware/print_kit). Step 1 of the Hanoi pipeline
(scene -> scripted move -> demos -> BC copy, the same path as place.py -> policy-slow).

Grip (checked against the model's jaw collision geoms, 2026-11-30): across the ring's outer diameter, fingers
horizontal, ring axis along the jaws' y (the same tip orientation as the upright vial carry, so place.ik_axis with
axis UP applies). All three rings fit: the ring centre 20-30 mm back from the tips needs the jaw open to
q = 0.36 (34 mm), 0.51 (44 mm), 0.74-0.97 (54 mm) of its 1.75 range. The palm is ~60 mm behind the tips, so the open
jaws can come down over a peg with the peg between the fingers. Top-down (fingers pointing down) can't work:
the peg sticks up 64+ mm above a low ring, into the palm.
"""
import json
import os

import mujoco
import numpy as np

from so101 import scene
from so101.lift import PAN_XY
from so101.place import _driver, ik_axis

# Kit (make_print_kit.py), metres. Heights are from the base's underside.
BASE_R, BASE_T = 0.080, 0.008
PEG_R, PEG_ANGLES = 0.047, np.radians([90, 210, 330])
PEG_SHAFT_R, PEG_SHAFT_TOP, PEG_TIP_R, PEG_TIP = 0.008, 0.070, 0.003, 0.084
RING_OD = (0.034, 0.044, 0.054)   # ring 0 small (blue), 1 medium (red), 2 large (grey)
RING_HOLE, RING_H = 0.022, 0.020
RING_MASS = (0.012, 0.020, 0.030)  # TODO: weigh the printed rings (30 % gyroid)
RING_RGBA = ([0.1, 0.3, 0.9, 1], [0.85, 0.1, 0.1, 1], [0.55, 0.55, 0.55, 1])
KIT_FRICTION = [0.4, 5e-3, 1e-4]   # PLA on PLA  # TODO: measure
KIT_SOLREF = [0.01, 1]             # stiffer than the 0.02 default (as the jaws): light rings sank into the base and jittered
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
    # Ring boxes still hit the mat, pegs and jaws (bit 1) and the square (contype 8, conaffinity 2).
    kit.add_geom(name="hanoi_base", type=CYL, size=[BASE_R, BASE_T / 2, 0], pos=[0, 0, BASE_T / 2], mass=0.1,
                 contype=4, conaffinity=1, friction=KIT_FRICTION, solref=KIT_SOLREF, rgba=[0.75, 0.75, 0.78, 1])
    # ponytail: corners reach 106 mm vs the disc's 80; a ring knocked off at 45 deg could rest on one. Ring footprints
    # reach 47 + 27 = 74 mm, so 75 is the smallest square that holds them
    kit.add_geom(name="hanoi_ring_floor", type=BOX, size=[0.075, 0.075, BASE_T / 2], pos=[0, 0, BASE_T / 2], mass=0,
                 contype=8, conaffinity=2, group=3, friction=KIT_FRICTION, solref=KIT_SOLREF, rgba=[0, 0, 0, 0])
    for i, (x, y) in enumerate(peg_offsets()):
        # the mesh is recentred on its own centroid when compiled; pos/refpos=0 keeps it where we put the vertices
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
                                  [*peg_xy(data, peg), scene.MAT_TOP + BASE_T + RING_H * (level + 0.5)])


def ring_pos(data, k):
    return data.body(f"ring{k}").xpos.copy()


def on_peg(data, k, peg, level, tol=0.004):
    """Ring k sits on peg at stack level (0 = on the base): centred within tol and at that height (3 mm)."""
    pos = ring_pos(data, k)
    return bool(np.linalg.norm(pos[:2] - peg_xy(data, peg)) < tol
                and abs(pos[2] - (scene.MAT_TOP + BASE_T + RING_H * (level + 0.5))) < 0.003)


# ---- scripted move (the "expert" the BC copy will learn from, like place.scripted_place) ----
DEPTH = 0.025        # ring centre this far behind the fingertips (along the tip's x): the jaws wrap past its middle
FIXED_JAW_Z = -0.019  # the fixed jaw's inner face, along the tip's z (probe: same at every opening; the moving jaw is +z)
JAW_CLEAR = 0.006    # aim the ring's edge this far off the fixed jaw; the moving jaw side keeps 15+ mm at JAW_OPEN
GRIP_UP = 0.003      # grip 3 mm above the ring's middle: the fingers' lower edge stays off the wider ring below
JAW_OPEN, JAW_CLOSE = 1.3, -0.17   # close: target past the ring, so the jaw squeezes it (as the vial)
CARRY_CLEAR = 0.015  # carried ring's bottom this far above the peg tips
RELEASE_UP = 0.078   # let go with the ring's bottom here (above the base's underside): around the cone (70-84 mm),
                     # where a ring up to ~6 mm off centre still finds the shaft; it then slides down
UP = np.array([0.0, 0.0, 1.0])


def tip_rotation(center):
    """Starting guess for the tip frame (columns x, y, z in world) holding a ring at center: fingers level, pointing
    straight away from the pan axis; jaw y down, so the wrist-camera holder (along the jaw's -y) rides above the grip,
    as place.SIDES. The 5-joint arm can't hold this frame exactly (asking for it left 12.7 mm of position error);
    ring_ik only asks for jaw y down and recomputes the ring offset in the frame the arm actually reaches."""
    x = np.array([*(center[:2] - PAN_XY), 0.0])
    x /= np.linalg.norm(x)
    return np.column_stack([x, -UP, np.cross(x, -UP)])


def tip_for(center, k, rotation):
    """Tip position that holds ring k (centre at center) as the jaw probe found best, in tip frame rotation."""
    return center + DEPTH * rotation[:, 0] - (FIXED_JAW_Z + RING_OD[k] / 2 + JAW_CLEAR) * rotation[:, 2] + GRIP_UP * UP


def ring_ik(model, center, k, start, rounds=3):
    """Joint angles holding ring k at center with the jaw's y straight down (place.ik_axis), and the IK error (m).
    Each round re-aims the tip using the frame the previous answer really reached."""
    scratch, tip = mujoco.MjData(model), model.site("gripperframe").id
    rotation, joints = tip_rotation(center), np.array(start, dtype=float)
    for _ in range(rounds):
        joints, err = ik_axis(model, tip_for(center, k, rotation), -UP, joints)
        scratch.qpos[:6] = joints
        mujoco.mj_kinematics(model, scratch)
        rotation = scratch.site_xmat[tip].reshape(3, 3)
    return joints, err


def ring_z(level):
    """Height of a ring's centre sitting at stack level (0 = on the base)."""
    return scene.MAT_TOP + BASE_T + RING_H * (level + 0.5)


CARRY_Z = scene.MAT_TOP + PEG_TIP + CARRY_CLEAR + RING_H / 2       # ring centre height while carried
RELEASE_Z = scene.MAT_TOP + RELEASE_UP + RING_H / 2


def scripted_move(model, data, k, dst, record=None):
    """Hand-written (no RL): take ring k off the top of its stack and put it on peg dst.
    Open -> above the ring -> straight down around it (the peg between the fingers) -> close -> straight up until it
    clears the peg tips -> carry along a straight line -> aim by where the ring really is -> lower around dst's cone
    -> let go (it slides down) -> back up. record(data) is called every 8 physics steps, as in scripted_place."""
    sim, glide = _driver(model, data, record)
    center = ring_pos(data, k)
    guesses = (data.qpos[:6].copy(), [0, -1, 1, 0, 1.5, 0], [0, -1, 1, 0, -1.5, 0], [0, -0.5, 0.5, 1.2, 0, 0])
    joints, _ = min((ring_ik(model, np.array([*center[:2], CARRY_Z]), k, g) for g in guesses), key=lambda r: r[1])
    data.ctrl[5] = JAW_OPEN
    sim(0.5)
    glide(joints, 1.5)                  # above the ring, jaw open
    for z in np.linspace(CARRY_Z, center[2], max(int((CARRY_Z - center[2]) / 0.01), 1) + 1)[1:]:
        joints, _ = ring_ik(model, np.array([*center[:2], z]), k, joints)   # straight down, 1 cm steps
        data.ctrl[:5] = joints[:5]
        sim(0.15)
    sim(0.3)
    data.ctrl[5] = JAW_CLOSE
    sim(0.7)
    here = ring_pos(data, k)[:2]
    joints, _ = ring_ik(model, np.array([*here, CARRY_Z]), k, joints)
    glide(joints, 1.5)                  # straight up off the peg
    target = peg_xy(data, dst)
    for fraction in np.linspace(0, 1, 11)[1:]:   # a straight line in space, 10 IK waypoints (as scripted_hover)
        joints, _ = ring_ik(model, np.array([*(here + fraction * (target - here)), CARRY_Z]), k, joints)
        glide(joints, 0.15)
    sim(0.5)
    aim = target.copy()
    for _ in range(3):                  # the ring sits a few mm off where the tip thinks: aim by the real ring
        aim += np.clip(target - ring_pos(data, k)[:2], -0.02, 0.02)   # clipped: a dropped ring can't drag it off
        joints, _ = ring_ik(model, np.array([*aim, CARRY_Z]), k, joints)
        glide(joints, 0.3)
        sim(0.3)
    joints, _ = ring_ik(model, np.array([*aim, RELEASE_Z]), k, joints)
    glide(joints, 1.0)                  # down around the cone
    sim(0.3)
    data.ctrl[5] = JAW_OPEN             # let go
    sim(0.7)
    joints, _ = ring_ik(model, np.array([*aim, CARRY_Z + 0.02]), k, joints)
    glide(joints, 0.7)                  # back up
    sim(1.0)


# ---- scenes and success ----
BASE_REACH = (0.24, 0.33)   # every peg this far from the pan axis: where the level grip is reachable (IK within 1 cm)


def legal_moves(stacks):
    """(ring, src, dst) for every legal move: a top ring onto an empty peg or a larger ring."""
    return [(stacks[src][-1], src, dst) for src in range(3) if stacks[src] for dst in range(3)
            if dst != src and (not stacks[dst] or stacks[dst][-1] > stacks[src][-1])]


def sample_hanoi(rng, yaw=None):
    """A move scene: base on the mat with every peg in BASE_REACH, turned yaw (random if None), a random legal
    arrangement (each ring on a random peg; size order is forced, so all 27 are legal), and a random legal move."""
    mat_low = np.array(scene.MAT_CENTER) - scene.MAT_HALF + BASE_R
    mat_high = np.array(scene.MAT_CENTER) + scene.MAT_HALF - BASE_R
    while True:
        center = rng.uniform(mat_low, mat_high)
        base_yaw = rng.uniform(-np.pi, np.pi) if yaw is None else yaw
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
    scripted_move(model, data, sc["ring"], sc["dst"])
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
            bottom = max(bottom, BASE_T + RING_H * len(below) + 0.005)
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
