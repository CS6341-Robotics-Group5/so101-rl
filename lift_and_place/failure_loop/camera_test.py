"""Replay the real attempts with the wall camera's error at the vial: do the real missed grasps miss in sim then?

    cd lift_and_place
    uv run python failure_loop/camera_test.py

What the grasp depends on is the arm's error relative to the camera at the vial: the policy drives the tip the arm
believes in onto the vial the camera reports, so it misses by (camera error - arm error). The touch reading on the
vial (lift/touch_cam/readings.json "vial_top", truth = the camera's vial) measures exactly that: believed tip -
camera vial. The sim arm with the tip error (tip_error.json) has an arm error and a perfect camera; the difference
between the measured relative error and the model's arm error at the vial is the camera error the replay lacks.
Here it is given to the sim as an error in the policy's vial estimate (replay.replay_one's shift: the true vial stays
where the camera said, the estimate moves), on the sim arm with the tip error and the ideal servos (the preview's):
  measured     the residual from the vial touch reading (one reading, 2026-11-25)
  sweep        constant estimate errors on a grid (fwd -2..2 cm, left -3..3 cm), to see how the outcomes move
Scored against the 49 completed real attempts: balanced (placed and failed scenes counted equally), the same label,
and the real missed grasps that also miss in sim. Nothing written into trials_v2.csv; results:
runs/camera_test_<time>.json.
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import replay                                                         # noqa: E402  (puts lift_and_place/ on the path)
import real_place as rp                                               # noqa: E402
from servo_test import completed_rows                                 # noqa: E402

READINGS = os.path.join(ROOT, "..", "lift", "touch_cam", "readings.json")


def measured_camera_error(tip):
    """Estimate error (fwd, left, m) at the vial: model arm error - measured (believed tip - camera vial)."""
    reading = next(r for r in json.load(open(READINGS)) if r["spot"] == "vial_top")
    target = np.array(reading["target"])
    relative = rp.real.Kin()(np.array(reading["q"]))[0] - target
    a, b, z_range = tip
    model = a + b * np.clip(target[2], *z_range)
    return (model - relative)[:2], relative[:2], model[:2]


def score(rows, out):
    real_placed = np.array([r["label"] == "placed" for r in rows])
    sim_placed = np.array([p and not flags for p, _, flags, _ in out])
    labels = ["placed" if p else what for p, (_, what, _, _) in zip(sim_placed, out)]
    missed = [r["label"] == "missed grasp" for r in rows]
    return {"balanced": round(50 * (np.mean(sim_placed[real_placed]) + np.mean(~sim_placed[~real_placed])), 1),
            "placed_ok": int(sim_placed[real_placed].sum()), "failed_ok": int((~sim_placed[~real_placed]).sum()),
            "label_agrees": sum(a == r["label"] for a, r in zip(labels, rows)),
            "missed_in_sim": sum(m and a == "missed grasp" for m, a in zip(missed, labels)),
            "sim_label": labels}


def main():
    rows = completed_rows()
    tip = rp.load_tip_error()
    cam, relative, model = measured_camera_error(tip)
    print(f"{len(rows)} real attempts ({sum(r['label'] == 'placed' for r in rows)} placed, "
          f"{sum(r['label'] == 'missed grasp' for r in rows)} missed grasps)")
    print(f"at the vial: measured believed tip - camera vial {100 * relative[0]:+.1f} fwd {100 * relative[1]:+.1f} left (cm); "
          f"tip-error model {100 * model[0]:+.1f} {100 * model[1]:+.1f} -> camera error {100 * cam[0]:+.1f} {100 * cam[1]:+.1f}",
          flush=True)
    folder = os.path.join(ROOT, "policy-slow")
    cases = {"no camera error": (0.0, 0.0), "measured": tuple(cam)}
    for fwd in (-0.02, -0.01, 0.0, 0.01, 0.02):
        for left in (-0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03):
            if fwd or left:
                cases[f"sweep {100 * fwd:+.0f} {100 * left:+.0f}"] = (fwd, left)
    jobs = [(r, folder, (dx, dy, 0.0), None, tip) for dx, dy in cases.values() for r in rows]
    print(f"{len(cases)} cases, {len(jobs)} sim episodes ...", flush=True)
    with Pool(os.cpu_count()) as pool:
        out = pool.map(replay.replay_one, jobs, chunksize=2)
    report = {"camera_error_m": list(cam), "relative_m": list(relative), "model_m": list(model),
              "rows": [f"{r['run']} ep {r['episode']}" for r in rows], "real_label": [r["label"] for r in rows],
              "cases": {}}
    print(f"\n{'estimate error (cm fwd left)':30s} balanced  placed ok  failed ok  label  missed grasps in sim")
    for k, (name, shift) in enumerate(cases.items()):
        s = score(rows, out[k * len(rows):(k + 1) * len(rows)])
        report["cases"][name] = {"shift_m": list(shift), **s}
        print(f"{name:22s} {100 * shift[0]:+4.1f} {100 * shift[1]:+4.1f}  {s['balanced']:6.1f} %  {s['placed_ok']:4d}/9"
              f"    {s['failed_ok']:4d}/40  {s['label_agrees']:4d}   {s['missed_in_sim']:3d}/25")
    path = os.path.join(ROOT, "runs", f"camera_test_{time.strftime('%Y%m%d-%H%M%S')}.json")
    json.dump(report, open(path, "w"), indent=1)
    print(f"-> {path}")


if __name__ == "__main__":
    main()
