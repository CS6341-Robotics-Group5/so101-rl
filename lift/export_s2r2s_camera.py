"""Our wall camera -> Hammad's Push-T camera files (Sim2Real2Sim/s2r2s/calibration/c920_*.json), so his pipeline
skips its ChArUco board and mat markers. Lens: wall_720.json. Pose: the table board, solved from one live frame.

    cd lift
    uv run --no-sync python export_s2r2s_camera.py --camera 0 --out ~/Desktop/Projects/so101/Sim2Real2Sim/s2r2s/calibration

Frames: both use the robot base origin (same Menagerie model, x forward, y left); his z = 0 is the mat top, which
his model puts mat_height (9.8 mm in tee_flat_v1) above the base. So p_his = p_ours - (0, 0, h), t_his = t + R[:, 2] h.
"""
import argparse
import json
import os

import numpy as np

import vision
import fidex_so101 as fidex

p = argparse.ArgumentParser()
p.add_argument("--camera", type=int, default=0)
p.add_argument("--out", required=True)
p.add_argument("--mat-height", type=float, default=0.0098, help="his scene.mat_height (m), the checkpoint's")
args = p.parse_args()

cap = vision.open_camera(args.camera, 1280, 720)
ok, img = cap.read()
cap.release()
cam = fidex.wall_camera((1280, 720), "wall_720.json", img)
if "table" not in cam:
    raise SystemExit("table board not seen (need >= 2 of its markers): clear the view and retry")
out = os.path.expanduser(args.out)
t = np.asarray(cam["t"]) + np.asarray(cam["R"])[:, 2] * args.mat_height
files = {
    "c920_intrinsics.json": {"K": cam["K"].tolist(), "dist": np.asarray(cam["dist"]).tolist(), "width": 1280, "height": 720},
    "c920_extrinsics.json": {"R": np.asarray(cam["R"]).tolist(), "t": t.tolist(), "image_size": [1280, 720]},
    # macOS: no v4l2; the driver's automatics as in our vial runs (None = leave as the driver has it)
    "c920_settings.json": {"index": args.camera, "backend": "any", "width": 1280, "height": 720, "autofocus": True,
                           "focus": None, "auto_exposure": True, "exposure": None, "gain": None,
                           "auto_white_balance": True, "white_balance": None},
}
for name, data in files.items():
    with open(os.path.join(out, name), "w") as f:
        json.dump(data, f, indent=1)
print(f"table board: {cam['table']}; camera at {np.round(-np.asarray(cam['R']).T @ t, 3)} m (his frame); wrote "
      + ", ".join(files))
