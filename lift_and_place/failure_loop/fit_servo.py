"""Fit how the real arm's joints follow their commands, from the logged real runs, so the sim can do the same.

    cd lift_and_place
    uv run python failure_loop/fit_servo.py 'real_runs/2026111*'          # fit, print, write servo_fit.json
    uv run python failure_loop/fit_servo.py 'real_runs/2026111*' --dry    # fit and print only

Why (2026-11-21): in the sim (PlaceSimArm, MuJoCo's stiff position servos) a joint reaches its new target within one
policy step. The real joints don't: in the 2026-11-12..19 logs they close about 16 % of the gap per step, so they
trail a moving target by up to 15-18 deg (shoulder lift, elbow), and settle 1-1.5 deg off the target (gravity sag).
The policy then sees a slower arm than it was trained on, and in the replays the real tip was ~1 cm short of the
sim's when the jaw started closing. The sim cannot reproduce real failures it doesn't model.

The model, per arm joint j (not the jaw), one policy step at a time:
    reached[k+1] = reached[k] + lag_j * (target[k] + bias_j - reached[k])
lag_j: share of the remaining gap closed in one step; bias_j: where the joint settles relative to its target (rad).
Fitted by running the model open-loop from each logged run's own targets and matching the logged angles (least
squares over every step). PlaceSimArm (real_place.py) given servo=tracked_place.load_servo_fit() feeds the sim
servos `reached` instead of the target. Refit after every real session: this is the real-to-sim half of the loop,
and the fitted numbers are a result in themselves.

Reads each run folder's ep*.npz and ep*_partial.npz (not the sim replays or previews). The fit is per policy step as
the real loop ran it (~20 ms: the bus round trips make it slower than the 16.7 ms asked for), close to the 20.8 ms
PlaceSimArm advances at real.SPEED 0.8. It holds for the servo settings those runs used (real_place.py's --p-gain 16
and torque cap): refit after changing them.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # lift_and_place/
sys.path.insert(0, ROOT)
from tracked_place import SERVO_FIT                                   # noqa: E402  lift_and_place/servo_fit.json
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
LAGS = np.linspace(0.02, 1.0, 99)                 # candidate share of the gap closed per step
BIASES = np.radians(np.linspace(-4, 4, 33))       # candidate settling offset (rad), 0.25 deg apart


def real_logs(runs):
    """(name, log) for every real step log in these run folders: epNNN.npz and epNNN_partial.npz, not replays."""
    out = []
    for run in runs:
        for path in sorted(glob.glob(os.path.join(run, "ep[0-9][0-9][0-9].npz"))
                           + glob.glob(os.path.join(run, "ep[0-9][0-9][0-9]_partial.npz"))):
            log = dict(np.load(path))
            if len(log.get("q", [])) >= 10:
                try:
                    name = os.path.relpath(path, ROOT)
                except ValueError:                        # Windows: a folder on another drive has no relative path
                    name = os.path.abspath(path)
                out.append((name, log))
    return out


def rollout(log, joint, lags, biases):
    """The model's angle for every step of one log, for every (lag, bias) pair at once: shape (steps, len(lags))."""
    q, target = log["q"][:, joint], log["target"][:, joint]
    reached = np.full(len(lags), q[0])
    out = np.empty((len(q), len(lags)))
    out[0] = reached
    for k in range(len(q) - 1):
        reached = reached + lags * (target[k] + biases - reached)
        out[k + 1] = reached
    return out


def fit(logs):
    """Per joint: the (lag, bias) with the smallest RMS error over every logged step, the RMS error it leaves, and
    the RMS error of an ideal servo (reaching each target in one step, as the sim's do)."""
    lags, biases = (grid.ravel() for grid in np.meshgrid(LAGS, BIASES))
    result = []
    for joint, name in enumerate(JOINTS):
        squared, ideal, steps = np.zeros(len(lags)), 0.0, 0
        for _, log in logs:
            q = log["q"][:, joint]
            squared += ((rollout(log, joint, lags, biases) - q[:, None]) ** 2).sum(axis=0)
            ideal += ((np.r_[q[0], log["target"][:-1, joint]] - q) ** 2).sum()
            steps += len(q)
        best = int(np.argmin(squared))
        result.append({"joint": name, "lag": round(float(lags[best]), 3), "bias_deg": round(float(np.degrees(biases[best])), 2),
                       "rms_deg": round(float(np.degrees(np.sqrt(squared[best] / steps))), 2),
                       "ideal_rms_deg": round(float(np.degrees(np.sqrt(ideal / steps))), 2)})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="real run folders (globs are fine)")
    parser.add_argument("--dry", action="store_true", help="print the fit, don't write servo_fit.json")
    args = parser.parse_args()
    runs = sorted({path for pattern in args.runs for path in glob.glob(pattern) if os.path.isdir(path)})
    logs = real_logs(runs)
    if not logs:
        sys.exit("no real step logs (epNNN.npz) in those folders")
    steps = sum(len(log["q"]) for _, log in logs)
    print(f"{len(logs)} real logs, {steps} steps, from {len(runs)} run folders")
    joints = fit(logs)
    for j in joints:
        print(f"  {j['joint']:13s} closes {100 * j['lag']:4.0f} % of the gap per step (catches up in ~{1 / j['lag']:.0f} steps), "
              f"settles {j['bias_deg']:+.2f} deg off; model error {j['rms_deg']:.2f} deg rms (an ideal servo: {j['ideal_rms_deg']:.2f})")
    if not args.dry:
        with open(SERVO_FIT, "w") as f:
            json.dump({"fitted": time.strftime("%Y-%m-%d %H:%M"), "logs": [name for name, _ in logs], "steps": steps,
                       "model": "reached[k+1] = reached[k] + lag * (target[k] + bias - reached[k]), per policy step",
                       "joints": joints}, f, indent=1)
        print(f"wrote {os.path.relpath(SERVO_FIT, ROOT)}")


if __name__ == "__main__":
    main()
