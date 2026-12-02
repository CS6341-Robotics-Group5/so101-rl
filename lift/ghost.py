"""Put the camera back where it was: the live view blended over a saved reference frame.
  uv run python ghost.py save --camera 0        # before moving the camera: saves ghost_ref.png
  uv run python ghost.py --camera 0             # after: nudge the camera until the edges stop doubling
The number on screen is the mean pixel shift between the two views (ORB matches); aim for < 2 px. q quits."""
import argparse

import cv2
import numpy as np

import vision

REF = "ghost_ref.png"

ap = argparse.ArgumentParser()
ap.add_argument("mode", nargs="?", default="align", choices=["save", "align"])
ap.add_argument("--camera", type=int, default=0)
a = ap.parse_args()
cap = cv2.VideoCapture(a.camera)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
for _ in range(10):                      # let exposure settle
    ok, frame = cap.read()
if a.mode == "save":
    cv2.imwrite(REF, frame)
    print(f"saved {REF} {frame.shape[1]}x{frame.shape[0]}")
    raise SystemExit
ref = cv2.imread(REF)
orb, bf = cv2.ORB_create(1000), cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
kr, dr = orb.detectAndCompute(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), None)
while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.resize(frame, (ref.shape[1], ref.shape[0]))
    kf, df = orb.detectAndCompute(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None)
    shift = np.nan
    if df is not None:
        m = sorted(bf.match(dr, df), key=lambda x: x.distance)[:200]
        if m:
            d = np.array([np.subtract(kf[x.trainIdx].pt, kr[x.queryIdx].pt) for x in m])
            shift = np.median(np.linalg.norm(d, axis=1))   # ponytail: median shift, not a full homography
    view = cv2.addWeighted(ref, 0.5, frame, 0.5, 0)
    cv2.putText(view, f"shift {shift:.1f} px", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0, 255, 0) if shift < 2 else (0, 0, 255), 2)
    if vision.show("ghost (q quits)", view) in (None, "q"):   # cv2 window, or matplotlib where OpenCV has none
        break
vision.close_windows()
