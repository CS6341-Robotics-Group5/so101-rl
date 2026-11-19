"""Hand-posed captures for the wrist camera: joint readings + a wrist and a front image per Enter.

    uv run python wrist_capture.py --port /dev/tty.usbmodem5A7A0563651     # limp arm; Enter saves, q + Enter quits

Saves to wrist_captures/<time>/NN.json (raw LeRobot degrees, sim angles, a note) + NN_wrist.jpg + NN_front.jpg.
Used to calibrate where the wrist camera sits on the jaws (views of a rack marker) and to test the wrist-image vial
detector (views of the vial from known offsets). Wrist camera: index 1 (as recorded in the demos), 1280x720.
"""
import argparse
import json
import os
import time

import cv2

import real
import vision

HERE = os.path.dirname(os.path.abspath(__file__))

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--port", required=True)
parser.add_argument("--id", default="lab_follower")
parser.add_argument("--wrist", type=int, default=1)
parser.add_argument("--front", type=int, default=0)
args = parser.parse_args()

out = os.path.join(HERE, "wrist_captures", time.strftime("%Y%m%d-%H%M%S"))
os.makedirs(out)
arm = real.RealArm(args.port, args.id, limp=True)
wrist, front = vision.open_camera(args.wrist, 1280, 720), vision.open_camera(args.front)
print(f"saving to {out}. The arm is limp: pose it, hold still, type a short note (optional) and Enter; q + Enter quits.")
try:
    for n in range(1000):
        note = input(f"  capture {n:02d}: ")
        if note.strip() == "q":
            break
        raw = arm.raw()
        cv2.imwrite(os.path.join(out, f"{n:02d}_wrist.jpg"), vision.grab(wrist))
        cv2.imwrite(os.path.join(out, f"{n:02d}_front.jpg"), vision.grab(front))
        with open(os.path.join(out, f"{n:02d}.json"), "w") as f:
            json.dump({"raw": [float(v) for v in raw], "q": [float(v) for v in real.to_sim(raw, arm.cal)],
                       "note": note.strip()}, f, indent=1)
finally:
    arm.close()
