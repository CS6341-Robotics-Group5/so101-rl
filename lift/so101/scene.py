"""Builds our lightbox workspace around the Menagerie SO-101. Written by notebooks/01_scene.ipynb.

How this fits: this is step 1 of the pipeline (scene -> env -> training -> policy). It takes the robot model
from MuJoCo Menagerie (a library of ready-made robot models) and adds the table, lightbox, mat, camera, vials
and rack, then saves everything as one XML file that env.py loads.

Key concepts for this file:
- MjSpec: an editable, in-Python description of a scene. You add things to it, then compile() it into an
  MjModel (the fixed, read-only physics model) that simulation uses.
- body / geom / site / joint: a body is a rigid part with a pose; geoms are its collision and visual shapes;
  a site is a marked point on a body (e.g. the gripper tip); a joint says how a body may move.
- freejoint: a joint with all 6 degrees of freedom (3 position, 3 rotation), so an object can slide, tumble and
  be picked up. In qpos (the joint-position array) it takes 7 numbers: xyz + a quaternion.
- timestep: how many seconds one physics step simulates. Smaller is more accurate but slower.
"""
import os

import mujoco
import numpy as np

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "so101")
ROBOT_XML = os.path.join(ASSETS, "so101.xml")
SCENE_XML = os.path.join(ASSETS, "scene_lightbox.xml")  # generated: edit the notebook, not this file

# Geom shape types. MuJoCo sizes are half-sizes: a BOX's size is its half-widths; a CYL's is (radius, half-length).
BOX, CYL, PLANE = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_PLANE

# Frame: origin at the robot base, x forward, y left, z up, meters.
BOARD = 0.005                 # lightbox floor board  # TODO: measure
MAT_T = 0.006                 # EVA mat thickness
MAT_TOP = BOARD + MAT_T
MAT_CENTER = (0.27, 0.0)
MAT_HALF = (0.1525, 0.2285)   # 12" x 18", long side left-right


def add_workspace(spec):
    """Table, lightbox (floor + 3 walls), black mat, one overhead light."""
    # worldbody is the fixed root of the scene: geoms added straight to it never move.
    w = spec.worldbody
    w.add_light(pos=[0.25, 0, 0.5], dir=[0, 0, -1], diffuse=[0.8, 0.8, 0.8])
    w.add_geom(name="table", type=PLANE, size=[1, 1, 0.01], rgba=[0.6, 0.5, 0.4, 1])
    w.add_geom(name="lightbox_floor", type=BOX, size=[0.254, 0.381, BOARD / 2],
               pos=[0.204, 0, BOARD / 2], rgba=[1, 1, 1, 1])
    w.add_geom(name="mat", type=BOX, size=[*MAT_HALF, MAT_T / 2],
               pos=[*MAT_CENTER, BOARD + MAT_T / 2], rgba=[0.05, 0.05, 0.05, 1])
    for name, size, pos in [
        ("wall_back", [0.0025, 0.381, 0.2525], [0.455, 0, 0.2525]),
        ("wall_left", [0.254, 0.0025, 0.2525], [0.204, 0.381, 0.2525]),
        ("wall_right", [0.254, 0.0025, 0.2525], [0.204, -0.381, 0.2525]),
    ]:
        w.add_geom(name=name, type=BOX, size=size, pos=pos, rgba=[1, 1, 1, 1])


def add_camera(spec):
    """External camera, aimed at the middle of the mat."""
    w = spec.worldbody
    # An empty body used only as an aim point for the camera (it has no geoms, so nothing collides with it).
    w.add_body(name="workspace_center", pos=[*MAT_CENTER, MAT_TOP])
    # Position from NVIDIA's lightbox mount; fovy 52 = C920's 78 deg diagonal at 4:3.  # TODO: confirm with a photo
    # TARGETBODY mode: the camera stays put but always turns to look at the target body.
    w.add_camera(name="c920", pos=[0.235, 0.336, 0.49], fovy=52,
                 mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY, targetbody="workspace_center")


VIAL_R, VIAL_L = 0.015, 0.100   # body radius, body length (cap adds 16.6 mm)
N_VIALS = 4
PARK_X = -0.25                  # behind the robot, on the table
GRIP_FORCE = 1.47                # N m: half the STS3215's 2.94, LeRobot's gripper torque limit
RACK_H, RACK_FLOOR = 0.079, 0.004   # the real rack: 7.9 cm tall, 4 mm floor (7.5 cm deep holes)
RACK_POS = (0.23, 0.08)         # rack corner when placed on the mat
VIAL_FRICTION = [1, 5e-3, 1e-3]  # sliding, torsional, rolling  # TODO: measure (Spec 3 randomizes around these)


def add_objects(spec):
    """4 vials and the rack, all starting parked off the mat (the task sampler places them)."""
    # The model's layout is fixed once compiled, so every object must exist up front. Unused ones wait out of
    # the way, and each episode's reset teleports the ones it needs onto the mat.
    w = spec.worldbody
    for i in range(N_VIALS):
        b = w.add_body(name=f"vial{i}", pos=[PARK_X, -0.15 + 0.1 * i, 0.06])
        b.add_freejoint(name=f"vial{i}_free")   # lets the vial move freely: fall, roll, be carried
        # condim 6 adds rolling friction: without it a lying vial spins up on its own (a contact artifact).
        b.add_geom(name=f"vial{i}_body", type=CYL, size=[VIAL_R, VIAL_L / 2, 0], condim=6,
                   friction=VIAL_FRICTION, mass=0.016, rgba=[0.85, 0.9, 1, 1])
        b.add_geom(name=f"vial{i}_cap", type=CYL, size=[0.017, 0.0083, 0], condim=6,
                   friction=VIAL_FRICTION, pos=[0, 0, VIAL_L / 2 + 0.0083], mass=0.004, rgba=[0.2, 0.4, 0.9, 1])
    rack = w.add_body(name="rack", pos=[PARK_X, 0.3, 0.001])
    rack.add_freejoint(name="rack_free")
    # The real rack (printables 1675961, measured 2026-10-15): 12 x 12 x 7.9 cm, a 2x2 grid of round 45 mm holes
    # 6 cm apart, centres 3 cm from the edges, 4 mm floor. Built from boxes because MuJoCo collides simple shapes
    # fast: a base plate, 3 walls each way (leaving 45 mm square holes), and a 45-degree block in each hole's corners
    # (the holes become octagons with 45 mm between opposite flats, close to the round holes).
    H = (RACK_H - RACK_FLOOR) / 2
    geoms = [("plate", [0.06, 0.06, RACK_FLOOR / 2], [0.06, 0.06, RACK_FLOOR / 2], None)]
    for k, (c, t) in enumerate([(0.00375, 0.00375), (0.06, 0.0075), (0.11625, 0.00375)]):
        geoms.append((f"wx{k}", [0.06, t, H], [0.06, c, RACK_FLOOR + H], None))
        geoms.append((f"wy{k}", [t, 0.06, H], [c, 0.06, RACK_FLOOR + H], None))
    r, h = 0.0225, 0.005                    # flat-to-centre distance; the corner block's half depth along the diagonal
    for i, (cx, cy) in enumerate([(0.03, 0.03), (0.09, 0.03), (0.03, 0.09), (0.09, 0.09)]):
        for j, (sx, sy) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]):
            d = (r + h) / np.sqrt(2)
            yaw = np.arctan2(sy, sx)
            geoms.append((f"c{i}{j}", [h, 0.012, H], [cx + sx * d, cy + sy * d, RACK_FLOOR + H],
                          [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]))
    for n, size, pos, quat in geoms:
        rack.add_geom(name=f"rack_{n}", type=BOX, size=size, pos=pos, **({"quat": quat} if quat else {}),
                      mass=0.2 / len(geoms), rgba=[1, 0.85, 0.1, 1])


def build_scene():
    spec = mujoco.MjSpec.from_file(ROBOT_XML)
    # The policy acts at 60 Hz, but physics runs 4x finer (240 Hz) so contacts stay stable between actions.
    spec.option.timestep = 1 / 240   # 4 substeps = one 60 Hz policy step
    # LeRobot caps the real gripper servo at 50 % torque. That cap is also why the real jaw closes at half the
    # model's speed (sim at 1.47 N m: 0.039 rad/step, real: 0.04), so it is set here for both.
    spec.actuator("gripper").forcerange = [-GRIP_FORCE, GRIP_FORCE]
    add_workspace(spec)
    add_camera(spec)
    add_objects(spec)
    return spec


def save_scene():
    spec = build_scene()
    spec.compile()   # turns the editable spec into a model; also catches errors before we write the file
    with open(SCENE_XML, "w") as f:
        f.write(spec.to_xml())
    return SCENE_XML


def place_free_body(model, data, name, pos, quat=(1, 0, 0, 0)):
    """Teleport a freejoint body (vial / rack) to a pose."""
    # model holds fixed facts (e.g. where each joint's numbers live in qpos); data holds the changing state.
    # A freejoint's 7 qpos slots are xyz then a unit quaternion (w, x, y, z); (1, 0, 0, 0) means no rotation.
    adr = model.joint(f"{name}_free").qposadr[0]
    data.qpos[adr:adr + 7] = [*pos, *quat]
