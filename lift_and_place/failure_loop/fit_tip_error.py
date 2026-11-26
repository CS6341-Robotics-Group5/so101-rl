"""Fit how far the real arm's jaw tip is from where its servos say, by height, so the sim arm can carry the same error.

    cd lift_and_place
    uv run python failure_loop/fit_tip_error.py            # fit, print, write tip_error.json
    uv run python failure_loop/fit_tip_error.py --dry      # fit and print only

Why (2026-11-25): with the limp arm's closed jaw tip held on spots the wall camera knows (lift/touch_cam.py), the
servos + forward kinematics put the tip within ~1 cm on the rack's top (9 cm high), but 2-4 cm off near the mat,
where the vial is grasped (further forward than it really is, and to its right). A joint-offset fit (real.py's
fit_offsets) did not remove it (2.8 -> 2.4 cm rms), so it is modelled where it shows: the tip error as a straight
line in the tip's height. The live sim preview and the replays (failure_loop/replay.py) did not have it, which is
why 25 of the 40 logged real failures replay as "sim places it" (sim-to-real gap).

The model, per axis (fwd, left, up), with z the tip's true height above the floor (m):
    believed tip - true tip = a + b * clip(z, z_range)
(held constant outside the measured heights, z_range: a straight line run out to 26 cm gave -7 cm). PlaceSimArm(tip_error=...) (real_place.py) reports joint angles whose forward-kinematics tip is the true tip plus
this error, as the real servos do, and drives its joints so that the reported angles follow the commands.

Input: lift/touch_cam/readings.json (spot, joint readings in sim rad, the camera's truth). Output: tip_error.json.
Refit after a calibration change (real_cal.json, camera.json) or new readings.
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # lift_and_place/
LIFT = os.path.join(os.path.dirname(ROOT), "lift")
sys.path.insert(0, LIFT)
import real  # noqa: E402

READINGS = os.path.join(LIFT, "touch_cam", "readings.json")
OUT = os.path.join(ROOT, "tip_error.json")
AXES = ("fwd", "left", "up")


def fit(readings):
    """(a (3,), b (3,), errors (n, 3), heights (n,)) in metres: believed - true = a + b * true height."""
    kin = real.Kin()
    errors = np.array([kin(np.array(r["q"]))[0] - np.array(r["target"]) for r in readings])
    heights = np.array([r["target"][2] for r in readings])
    design = np.column_stack([np.ones_like(heights), heights])
    coef, *_ = np.linalg.lstsq(design, errors, rcond=None)                    # (2, 3): rows a, b
    return coef[0], coef[1], errors, heights


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry", action="store_true", help="print only, don't write tip_error.json")
    args = parser.parse_args()
    readings = json.load(open(READINGS))
    a, b, errors, heights = fit(readings)
    model = a + np.outer(heights, b)
    for r, e, m, z in zip(readings, errors, model, heights):
        print(f"  {r['spot']:15s} z {100 * z:4.1f} cm  measured {100 * e.round(3)} cm  model {100 * m.round(3)} cm")
    rms_before = 100 * np.sqrt((errors ** 2).sum(1).mean())
    rms_after = 100 * np.sqrt(((errors - model) ** 2).sum(1).mean())
    for k, axis in enumerate(AXES):
        print(f"{axis:4s}: {100 * a[k]:+.2f} cm at the floor, {b[k]:+.3f} cm per cm of height "
              f"(at 1 cm: {100 * (a[k] + 0.01 * b[k]):+.1f}, at 9 cm: {100 * (a[k] + 0.09 * b[k]):+.1f})")
    print(f"{len(readings)} readings; error {rms_before:.1f} cm rms, {rms_after:.1f} cm left after the model")
    if args.dry:
        return
    json.dump({"a": a.tolist(), "b": b.tolist(), "z_range": [float(heights.min()), float(heights.max())],
               "axes": list(AXES), "readings": len(readings),
               "source": os.path.relpath(READINGS, os.path.dirname(ROOT)).replace("\\", "/"),
               "rms_cm": [round(rms_before, 2), round(rms_after, 2)]}, open(OUT, "w"), indent=1)
    print(f"written {OUT}")


if __name__ == "__main__":
    main()
