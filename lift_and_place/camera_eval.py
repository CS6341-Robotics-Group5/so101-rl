"""How well does the wall camera find the rack and the vial? Runs on the saved frames of real runs (epNNN_scene.jpg),
after the fact: nothing on the arm changes. Plain script.

    cd lift_and_place
    uv run --no-sync python camera_eval.py real_runs/20261203-*        # one line per episode + epNNN_camera_eval.jpg

Rack: the slot from the yellow outline (what the policy gets) vs the rack's ArUco marker centre (the slot under it).
Both go through the same pixel -> rack-top mapping, so the difference is the yellow detector's own error (mm).
Vial: the colour detector (what the policy gets) vs the YOLO keypoints (yolo_vial.py). Neither is the truth: a big gap
flags a frame to look at in the saved overlay (green = colour, magenta = YOLO; dot = centre, line = toward the cap).
"""
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "..", "lift"))
import vision  # noqa: E402
import real_place as rp  # noqa: E402
import yolo_vial  # noqa: E402
from so101 import scene  # noqa: E402

cv2 = vision.cv2
RACK_TOP_Z = scene.MAT_TOP + vision.RACK_H


def evaluate(path, cam):
    img = cv2.imread(path)
    row, out = {}, img.copy()
    rack, corners = vision.detect_rack(img, cam), rp.find_rack_marker(img)
    if rack is not None and corners is not None:
        marker = yolo_vial.on_plane(cam, [np.mean(corners, axis=0)], RACK_TOP_Z)[0][:2]
        # the slot under the marker (real_place says slot 3; on the 12-01 frames it sits over another one, 6 cm over)
        under = min((vision.rack_slot(rack[0], rack[1], k) for k in range(4)), key=lambda s: np.linalg.norm(s - marker))
        row["slot - marker (mm)"] = 1000 * (under - marker)
    colour, yolo = vision.detect_vial(img, cam), yolo_vial.detect(img, cam)
    for found, colour_bgr in ((colour, (0, 200, 0)), (yolo, (255, 0, 255))):
        if found is not None:
            a, b = vision.project(cam, [found[0], found[0] + 0.05 * found[1]])
            cv2.circle(out, tuple(int(v) for v in a), 4, colour_bgr, -1)
            cv2.line(out, tuple(int(v) for v in a), tuple(int(v) for v in b), colour_bgr, 2)
    if colour is not None and yolo is not None:
        row["vial colour - yolo (mm)"] = 1000 * (colour[0] - yolo[0])[:2]
        row["axis gap (deg)"] = np.degrees(np.arccos(np.clip(colour[1][:2] @ yolo[1][:2] /
                                                              np.linalg.norm(colour[1][:2]) /
                                                              np.linalg.norm(yolo[1][:2]), -1, 1)))
    row["found"] = f"rack {'y' if rack is not None else 'n'}, marker {'y' if corners is not None else 'n'}, " \
                   f"colour vial {'y' if colour is not None else 'n'}, yolo vial {'y' if yolo is not None else 'n'}"
    cv2.imwrite(path.replace("_scene.jpg", "_camera_eval.jpg"), out)
    return row


if __name__ == "__main__":
    cam = vision.load_camera()
    for run in sys.argv[1:]:
        for path in sorted(glob.glob(os.path.join(run, "ep*_scene.jpg"))):
            row = evaluate(path, cam)
            text = "; ".join(f"{k} {np.round(v, 0) if not isinstance(v, str) else v}" for k, v in row.items())
            print(f"{os.path.relpath(path, HERE)}: {text}")
