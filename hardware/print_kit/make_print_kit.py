"""Print kit: Tower of Hanoi (3 rings, 3 tapered pegs, base) + robot base-board backing plate, as STL; markers as PNG.
Usage: cadenv/bin/python make_print_kit.py OUT_DIR   (needs trimesh + manifold3d; ArUco PNGs via the repo venv's cv2)."""
import math
import sys

import numpy as np
import trimesh
from trimesh.creation import cylinder, box

OUT = sys.argv[1]
SEG = 128                                   # facets around a circle


def revolve(profile):
    """Solid of revolution from an (r, z) outline, counter-clockwise, closed."""
    p = list(profile)
    if p[0][0] > 0:                         # hollow (ring): close the outline
        p.append(p[0])
    return trimesh.creation.revolve(np.array(p, float), sections=SEG)


def save(mesh, name):
    assert mesh.is_watertight, name
    mesh.export(f"{OUT}/{name}.stl")
    print(f"{name}.stl  {mesh.bounds[1] - mesh.bounds[0]} mm, {mesh.volume / 1000:.1f} cm3")


# ---- rings: OD 34 / 44 / 54, hole 22, 20 tall, 3 mm chamfer on both hole edges (they go on either side up) ----
HOLE, H, CH = 22.0, 20.0, 3.0
for name, od in (("hanoi_ring_small", 34), ("hanoi_ring_medium", 44), ("hanoi_ring_large", 54)):
    ri, ro = HOLE / 2, od / 2
    save(revolve([(ri + CH, 0), (ro - 1, 0), (ro, 1), (ro, H - 1), (ro - 1, H), (ri + CH, H), (ri, H - CH), (ri, CH)]), name)

# ---- base with pegs, one piece: 160 mm disc, 8 mm thick; pegs on a 47 mm radius (triangle side 81 mm: the largest
# ring is 54 mm, leaving ~27 mm for the jaws between neighbours). Peg: 16 mm shaft to z=50, then an 8 mm cone to an 8 mm
# tip at z=58 (was 70/84). Short pegs let the gripper come straight down over them and carry rings low enough for a
# top-down grip; matches PEG_SHAFT_TOP / PEG_TIP in so101/hanoi.py (sim: 98% single moves vs 51% with the 84 mm pegs).
R_PEG, ANGLES = 47.0, (90, 210, 330)
base = cylinder(radius=80, height=8, sections=SEG)
base.apply_translation([0, 0, 4])
for a in ANGLES:
    peg = revolve([(0, 7), (8, 7), (8, 50), (4, 58), (0, 58)])     # starts 1 mm inside the disc so they fuse
    peg.apply_translation([R_PEG * math.cos(math.radians(a)), R_PEG * math.sin(math.radians(a)), 0])
    base = base.union(peg)
pad = box([34, 34, 1.2])                                          # 0.6 mm deep pocket for the paper marker (id 6)
pad.apply_translation([60 * math.cos(math.radians(30)), 60 * math.sin(math.radians(30)), 8])
base = base.difference(pad)
notch = box([6, 6, 20])                                           # orientation notch on the rim, opposite the marker
notch.apply_translation([-80 * math.cos(math.radians(30)), -80 * math.sin(math.radians(30)), 4])
base = base.difference(notch)
save(base, "hanoi_base_with_pegs")

# ---- backing plate for the robot base board: 100 x 100 x 2.4, 0.6 mm pocket 94 x 94 for the paper board ----
plate = box([100, 100, 2.4])
plate.apply_translation([0, 0, 1.2])
pocket = box([94, 94, 1.2])
pocket.apply_translation([0, 0, 2.4])
save(plate.difference(pocket), "robot_board_plate")
