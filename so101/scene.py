"""Builds our lightbox workspace around the Menagerie SO-101. Written by notebooks/01_scene.ipynb."""
import os

import mujoco

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "so101")
ROBOT_XML = os.path.join(ASSETS, "so101.xml")
SCENE_XML = os.path.join(ASSETS, "scene_lightbox.xml")  # generated: edit the notebook, not this file

BOX, CYL, PLANE = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_PLANE

# Frame: origin at the robot base, x forward, y left, z up, meters.
BOARD = 0.005                 # lightbox floor board  # TODO: measure
MAT_T = 0.006                 # EVA mat thickness
MAT_TOP = BOARD + MAT_T
MAT_CENTER = (0.27, 0.0)
MAT_HALF = (0.1525, 0.2285)   # 12" x 18", long side left-right


def add_workspace(spec):
    """Table, lightbox (floor + 3 walls), black mat, one overhead light."""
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
    w.add_body(name="workspace_center", pos=[*MAT_CENTER, MAT_TOP])
    # Position from NVIDIA's lightbox mount; fovy 52 = C920's 78 deg diagonal at 4:3.  # TODO: confirm with a photo
    w.add_camera(name="c920", pos=[0.235, 0.336, 0.49], fovy=52,
                 mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY, targetbody="workspace_center")


VIAL_R, VIAL_L = 0.015, 0.100   # body radius, body length (cap adds 16.6 mm)
N_VIALS = 4
PARK_X = -0.25                  # behind the robot, on the table
RACK_POS = (0.23, 0.08)         # rack corner when placed on the mat


def add_objects(spec):
    """4 vials and the rack, all starting parked off the mat (the task sampler places them)."""
    w = spec.worldbody
    for i in range(N_VIALS):
        b = w.add_body(name=f"vial{i}", pos=[PARK_X, -0.15 + 0.1 * i, 0.06])
        b.add_freejoint(name=f"vial{i}_free")
        b.add_geom(name=f"vial{i}_body", type=CYL, size=[VIAL_R, VIAL_L / 2, 0],
                   mass=0.016, rgba=[0.85, 0.9, 1, 1])
        b.add_geom(name=f"vial{i}_cap", type=CYL, size=[0.017, 0.0083, 0],
                   pos=[0, 0, VIAL_L / 2 + 0.0083], mass=0.004, rgba=[0.2, 0.4, 0.9, 1])
    rack = w.add_body(name="rack", pos=[PARK_X, 0.3, 0.001])
    rack.add_freejoint(name="rack_free")
    # 12 x 12 x 7.3 cm block with a 2x2 grid of 38 mm holes: a base plate + 3 walls each way.
    H = (0.073 - 0.006) / 2
    geoms = [("plate", [0.06, 0.06, 0.003], [0.06, 0.06, 0.003])]
    for k, (c, t) in enumerate([(0.0055, 0.0055), (0.06, 0.011), (0.1145, 0.0055)]):
        geoms.append((f"wx{k}", [0.06, t, H], [0.06, c, 0.006 + H]))
        geoms.append((f"wy{k}", [t, 0.06, H], [c, 0.06, 0.006 + H]))
    for n, size, pos in geoms:
        rack.add_geom(name=f"rack_{n}", type=BOX, size=size, pos=pos,
                      mass=0.2 / len(geoms), rgba=[1, 0.85, 0.1, 1])


def build_scene():
    spec = mujoco.MjSpec.from_file(ROBOT_XML)
    spec.option.timestep = 1 / 240   # 4 substeps = one 60 Hz policy step
    add_workspace(spec)
    add_camera(spec)
    add_objects(spec)
    return spec


def save_scene():
    spec = build_scene()
    spec.compile()
    with open(SCENE_XML, "w") as f:
        f.write(spec.to_xml())
    return SCENE_XML


def place_free_body(model, data, name, pos, quat=(1, 0, 0, 0)):
    """Teleport a freejoint body (vial / rack) to a pose."""
    adr = model.joint(f"{name}_free").qposadr[0]
    data.qpos[adr:adr + 7] = [*pos, *quat]


VIAL_R, VIAL_L = 0.015, 0.100   # body radius, body length (cap adds 16.6 mm)
N_VIALS = 4
PARK_X = -0.25                  # behind the robot, on the table
RACK_POS = (0.23, 0.08)         # rack corner when placed on the mat


def add_objects(spec):
    """4 vials and the rack, all starting parked off the mat (the task sampler places them)."""
    w = spec.worldbody
    for i in range(N_VIALS):
        b = w.add_body(name=f"vial{i}", pos=[PARK_X, -0.15 + 0.1 * i, 0.06])
        b.add_freejoint(name=f"vial{i}_free")
        b.add_geom(name=f"vial{i}_body", type=CYL, size=[VIAL_R, VIAL_L / 2, 0],
                   mass=0.016, rgba=[0.85, 0.9, 1, 1])
        b.add_geom(name=f"vial{i}_cap", type=CYL, size=[0.017, 0.0083, 0],
                   pos=[0, 0, VIAL_L / 2 + 0.0083], mass=0.004, rgba=[0.2, 0.4, 0.9, 1])
    rack = w.add_body(name="rack", pos=[PARK_X, 0.3, 0.001])
    rack.add_freejoint(name="rack_free")
    # 12 x 12 x 7.3 cm block with a 2x2 grid of 38 mm holes: a base plate + 3 walls each way.
    H = (0.073 - 0.006) / 2
    geoms = [("plate", [0.06, 0.06, 0.003], [0.06, 0.06, 0.003])]
    for k, (c, t) in enumerate([(0.0055, 0.0055), (0.06, 0.011), (0.1145, 0.0055)]):
        geoms.append((f"wx{k}", [0.06, t, H], [0.06, c, 0.006 + H]))
        geoms.append((f"wy{k}", [t, 0.06, H], [c, 0.06, 0.006 + H]))
    for n, size, pos in geoms:
        rack.add_geom(name=f"rack_{n}", type=BOX, size=size, pos=pos,
                      mass=0.2 / len(geoms), rgba=[1, 0.85, 0.1, 1])


def build_scene():
    spec = mujoco.MjSpec.from_file(ROBOT_XML)
    spec.option.timestep = 1 / 240   # 4 substeps = one 60 Hz policy step
    add_workspace(spec)
    add_camera(spec)
    add_objects(spec)
    return spec


def save_scene():
    spec = build_scene()
    spec.compile()
    with open(SCENE_XML, "w") as f:
        f.write(spec.to_xml())
    return SCENE_XML


def place_free_body(model, data, name, pos, quat=(1, 0, 0, 0)):
    """Teleport a freejoint body (vial / rack) to a pose."""
    adr = model.joint(f"{name}_free").qposadr[0]
    data.qpos[adr:adr + 7] = [*pos, *quat]
