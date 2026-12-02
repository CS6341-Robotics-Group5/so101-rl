"""Seeded scene lists for the real arm: the same scenes for every policy, set up the same way every time.

    cd lift_and_place
    uv run python failure_loop/scene_list.py make collect --n 25 --seed 1          # failure collection (cycle data)
    uv run python failure_loop/scene_list.py make eval --n 12 --seed 2 \
        --policies policy-slow runs/robustbc_A runs/robustbc_B runs/robustbc_C     # held-out evaluation, paired
    uv run python failure_loop/scene_list.py show scenes/eval_s2.csv eval-03 --camera 1   # live overlay to set it up
    uv run python failure_loop/scene_list.py sheet scenes/eval_s2.csv                     # one PNG of every scene

Why: the operator choosing where to put the vial biases which scenes get tried (and which fail), and the paired
evaluation needs every policy on the same scenes. A list fixes both. Two kinds, from separate seeds:
  collect   scenes for failure collection: their failures feed the next round (loop.py, condition C)
  eval      held-out scenes (the proposal: "held-out start and goal configurations that never enter the failure
            log"); fail2sim.read_trials skips rows whose scene_id starts with "eval". With --policies, each scene
            gets every policy in its own shuffled order (randomized interleaved blocks: method is not confounded
            with arm wear or the time of day)
Scenes: the vial centre in --vial-box (cm forward / left of the shoulder-pan axis), its cap at --cap degrees (0 =
pointing away from the robot, + = toward the robot's left), the rack's corner in --rack-box with the target slot
22-31 cm from the pan axis (place.SLOT_REACH, what the policy was trained on) and the vial at least 2 cm clear of the
rack. Defaults: what worked on the arm (lift_and_place/placement_zones.png, ledger session 18: cap 0 to -30 deg).
Run each attempt with `real_place.py ... --scene-id <id>` (and `--policy <folder>` in the listed order); the id is
logged in trials.csv. show draws the listed vial (magenta) and rack (yellow, target slot green) on the live wall
frame, through the table board's pose when it is seen (else camera.json): move the real ones onto the outlines.
"""
import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                                         # lift_and_place/
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "..", "lift"))
from so101 import scene                                              # noqa: E402
from so101.lift import MAX_R, PAN_XY                                 # noqa: E402
from so101.place import SLOT_REACH, SLOTS, VIAL_GAP                  # noqa: E402

RACK_SIDE = 0.12                       # the rack's footprint (m): slot centres 3 and 9 cm from its corner (place.SLOTS)
VIAL_SPAN = scene.VIAL_L + 0.0166      # body + cap (m)
FIELDS = ["scene_id", "vial_fwd_cm", "vial_left_cm", "cap_deg", "rack_fwd_cm", "rack_left_cm", "rack_deg", "slot",
          "slot_from_pan_cm", "order"]


def rack_corners(corner, yaw):
    """The rack's 4 footprint corners (m, 2D), from its reference corner, turned yaw (rad)."""
    rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    return np.array(corner) + np.array([[0, 0], [RACK_SIDE, 0], [RACK_SIDE, RACK_SIDE], [0, RACK_SIDE]]) @ rot.T


def vial_ends(centre, cap):
    """(cap end, base end) of the lying vial (m, 2D); cap in rad."""
    axis = np.array([np.cos(cap), np.sin(cap)])
    return np.array(centre) + axis * (scene.VIAL_L / 2 + 0.0166), np.array(centre) - axis * scene.VIAL_L / 2


def clearance(centre, cap, corner, yaw):
    """Smallest distance (m) from the vial's axis segment, less its radius, to the rack's footprint."""
    a, b = vial_ends(centre, cap)
    box = rack_corners(corner, yaw)
    origin, u, v = box[0], (box[1] - box[0]) / RACK_SIDE, (box[3] - box[0]) / RACK_SIDE
    best = np.inf
    for t in np.linspace(0, 1, 41):                      # points along the axis vs the (rotated) square
        p = a + t * (b - a) - origin
        local = np.array([p @ u, p @ v])
        outside = np.maximum(np.maximum(-local, local - RACK_SIDE), 0)
        best = min(best, float(np.linalg.norm(outside)))
    return best - scene.VIAL_R


def on_mat(points, margin=0.01):
    centre, half = np.array(scene.MAT_CENTER), np.array(scene.MAT_HALF) - margin
    return bool(np.all(np.abs(np.asarray(points) - centre) <= half))


def sample(rng, args):
    """One valid scene (dict), by rejection within the boxes."""
    for _ in range(10_000):
        vial = PAN_XY + np.r_[rng.uniform(*args.vial_box[:2]), rng.uniform(*args.vial_box[2:])] / 100
        cap = np.radians(rng.uniform(*args.cap))
        corner = PAN_XY + np.r_[rng.uniform(*args.rack_box[:2]), rng.uniform(*args.rack_box[2:])] / 100
        yaw = np.radians(rng.uniform(*args.rack_deg))
        rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        slot_xy = corner + rot @ SLOTS[args.slot]
        reach = np.linalg.norm(slot_xy - PAN_XY)
        if not SLOT_REACH[0] <= reach <= SLOT_REACH[1] or np.linalg.norm(vial - PAN_XY) > MAX_R:
            continue
        if not on_mat([*vial_ends(vial, cap), *rack_corners(corner, yaw)]) or clearance(vial, cap, corner, yaw) < VIAL_GAP:
            continue
        fwd, left = 100 * (vial - PAN_XY)
        rack_fwd, rack_left = 100 * (corner - PAN_XY)
        return {"vial_fwd_cm": round(fwd, 1), "vial_left_cm": round(left, 1), "cap_deg": round(np.degrees(cap)),
                "rack_fwd_cm": round(rack_fwd, 1), "rack_left_cm": round(rack_left, 1), "rack_deg": round(np.degrees(yaw)),
                "slot": args.slot, "slot_from_pan_cm": round(100 * reach, 1)}
    sys.exit("no valid scene in these boxes: widen --vial-box / --rack-box")


def cmd_make(args):
    rng = np.random.default_rng(args.seed)
    rows = []
    for k in range(args.n):
        row = {"scene_id": f"{args.kind}-{k + 1:02d}", **sample(rng, args)}
        row["order"] = " ".join(rng.permutation(args.policies)) if args.policies else ""
        rows.append(row)
    out = args.out or os.path.join(ROOT, "scenes", f"{args.kind}_s{args.seed}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.exists(out) and not args.force:
        sys.exit(f"{out} exists (a list in use must not change): --force to overwrite, or another --seed")
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} {args.kind} scenes -> {out}")
    for row in rows:
        print(f"  {row['scene_id']}: vial {row['vial_fwd_cm']:5.1f} fwd {row['vial_left_cm']:+6.1f} left, cap "
              f"{row['cap_deg']:+4d} deg | rack corner {row['rack_fwd_cm']:5.1f} fwd {row['rack_left_cm']:+6.1f} left, "
              f"{row['rack_deg']:+d} deg, slot {row['slot']} at {row['slot_from_pan_cm']} cm"
              + (f" | order: {row['order']}" if row["order"] else ""))
    if args.policies:
        print(f"{len(rows) * len(args.policies)} attempts: run each scene's policies in its order, "
              "with --scene-id and --policy")


def load(path, scene_id=None):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if scene_id is None:
        return rows
    found = [r for r in rows if r["scene_id"] == scene_id]
    if not found:
        sys.exit(f"{scene_id} not in {path}")
    return found[0]


def geometry(row):
    """(vial centre, cap rad, rack corner, yaw rad) in the sim frame (m) from a list row."""
    vial = PAN_XY + np.array([float(row["vial_fwd_cm"]), float(row["vial_left_cm"])]) / 100
    corner = PAN_XY + np.array([float(row["rack_fwd_cm"]), float(row["rack_left_cm"])]) / 100
    return vial, np.radians(float(row["cap_deg"])), corner, np.radians(float(row["rack_deg"]))


def cmd_show(args):
    import cv2
    import vision
    row = load(args.list, args.scene_id)
    vial, cap, corner, yaw = geometry(row)
    rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    slot = corner + rot @ SLOTS[int(row["slot"])]
    cam0 = vision.load_camera()
    cap_dev = vision.open_camera(args.camera)
    z_mat, z_top = scene.MAT_TOP, scene.MAT_TOP + scene.RACK_H
    print(f"{args.scene_id}: move the vial onto the magenta outline (cap end marked), the rack onto the yellow one "
          "(target slot green). q quits.")
    # the camera's pose once, not per frame (a per-frame table-board solve made the outlines jitter, 2026-12-02): the
    # median over 20 frames where the board is seen, else camera.json
    poses = [p for p in (vision.table_pose(vision.grab(cap_dev), cam0) for _ in range(20)) if p is not None]
    cam = cam0
    if poses:
        cam = {**cam0, "R": np.median([p["R"] for p in poses], axis=0), "t": np.median([np.ravel(p["t"]) for p in poses], axis=0)}
        u, _, vt = np.linalg.svd(cam["R"])               # the median of rotations: back to the nearest rotation
        cam["R"] = u @ vt
    source = f"table board ({len(poses)}/20 frames)" if poses else "camera.json (table board not seen)"
    print(f"camera pose: {source}")
    while True:
        img = vision.grab(cap_dev)
        a, b = vial_ends(vial, cap)
        side = np.array([-np.sin(cap), np.cos(cap)]) * scene.VIAL_R
        outline = [[*(a + side), vision.LYING_Z], [*(b + side), vision.LYING_Z], [*(b - side), vision.LYING_Z],
                   [*(a - side), vision.LYING_Z]]
        cv2.polylines(img, [vision.project(cam, outline).astype(np.int32)], True, (255, 0, 255), 2)
        cv2.circle(img, tuple(vision.project(cam, [[*a, vision.LYING_Z]])[0].astype(int)), 6, (255, 0, 255), -1)
        for z, colour in ((z_mat, (0, 200, 255)), (z_top, (0, 255, 255))):
            box = [[*p, z] for p in rack_corners(corner, yaw)]
            cv2.polylines(img, [vision.project(cam, box).astype(np.int32)], True, colour, 2)
        ring = [[*(slot + 0.02 * np.array([np.cos(t), np.sin(t)])), z_top] for t in np.linspace(0, 2 * np.pi, 24)]
        cv2.polylines(img, [vision.project(cam, ring).astype(np.int32)], True, (0, 255, 0), 2)
        cv2.putText(img, f"{args.scene_id}  pose: {source}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        if vision.show(f"scene_list show {args.scene_id} (q quits)", img) in (None, "q"):
            break
    cap_dev.release()
    vision.close_windows()


def cmd_sheet(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Rectangle
    rows = load(args.list)
    cols = 4
    fig, axes = plt.subplots(int(np.ceil(len(rows) / cols)), cols, figsize=(4 * cols, 3.2 * np.ceil(len(rows) / cols)),
                             squeeze=False)
    centre, half = np.array(scene.MAT_CENTER), np.array(scene.MAT_HALF)
    for ax, row in zip(axes.ravel(), rows):
        vial, cap, corner, yaw = geometry(row)
        # drawn as seen from above with forward up and the robot's left on the left: plot (-left, fwd)
        flip = lambda p: np.c_[-(np.atleast_2d(p)[:, 1] - PAN_XY[1]), np.atleast_2d(p)[:, 0] - PAN_XY[0]] * 100
        mat = flip(centre + np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * half)
        ax.add_patch(Polygon(mat, closed=True, color="0.15"))
        ax.add_patch(Polygon(flip(rack_corners(corner, yaw)), closed=True, color="#e8c400"))
        rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        slot = flip(corner + rot @ SLOTS[int(row["slot"])])[0]
        ax.add_patch(plt.Circle(slot, 2.0, color="#2a9d3a"))
        a, b = flip(np.array(vial_ends(vial, cap)))
        ax.plot([a[0], b[0]], [a[1], b[1]], color="#d0d0ff", lw=7, solid_capstyle="butt")
        ax.plot(*a, "o", color="#2b59ff", ms=8)
        ax.plot(0, 0, "k^", ms=8)
        ax.set_title(f"{row['scene_id']}: vial {row['vial_fwd_cm']} fwd {row['vial_left_cm']} left, cap {row['cap_deg']}",
                     fontsize=8)
        ax.set_xlim(-25, 25)
        ax.set_ylim(-3, 45)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes.ravel()[len(rows):]:
        ax.axis("off")
    fig.suptitle("Seen from above: robot at the triangle, forward up, robot's left on the left; blue dot = cap end",
                 fontsize=9)
    out = os.path.splitext(args.list)[0] + ".png"
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print(f"-> {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    make = sub.add_parser("make")
    make.add_argument("kind", choices=("collect", "eval"))
    make.add_argument("--n", type=int, default=20)
    make.add_argument("--seed", type=int, required=True, help="collect and eval lists must use different seeds")
    make.add_argument("--policies", nargs="+", help="eval: each scene's policies in a shuffled order")
    make.add_argument("--vial-box", type=float, nargs=4, default=[17, 23, -10, 0], metavar=("FWD0", "FWD1", "LEFT0", "LEFT1"))
    make.add_argument("--cap", type=float, nargs=2, default=[-30, 0], metavar=("DEG0", "DEG1"))
    make.add_argument("--rack-box", type=float, nargs=4, default=[17, 22, 4, 10], metavar=("FWD0", "FWD1", "LEFT0", "LEFT1"))
    make.add_argument("--rack-deg", type=float, nargs=2, default=[0, 0], metavar=("DEG0", "DEG1"))
    make.add_argument("--slot", type=int, default=0, choices=range(4))
    make.add_argument("--out")
    make.add_argument("--force", action="store_true")
    show = sub.add_parser("show")
    show.add_argument("list")
    show.add_argument("scene_id")
    show.add_argument("--camera", type=int, default=0)
    sheet = sub.add_parser("sheet")
    sheet.add_argument("list")
    args = parser.parse_args()
    {"make": cmd_make, "show": cmd_show, "sheet": cmd_sheet}[args.cmd](args)


if __name__ == "__main__":
    main()
