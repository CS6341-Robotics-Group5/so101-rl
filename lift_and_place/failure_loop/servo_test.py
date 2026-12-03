"""Does a sim servo model with the real arm's dead time make the sim replays predict the real outcomes better?

    cd lift_and_place
    uv run python failure_loop/servo_test.py

Every completed real attempt (trials_v2.csv) is replayed exactly in sim (replay.replay_one: the logged scene, PARK ->
HOME, policy-slow) under each servo model, with and without the measured tip error (tip_error.json):
  ideal        MuJoCo's servos: each target reached within a step (the preview default)
  fitted       servo_fit.json (fit_servo.py, 2026-11-12..19 runs): lag + sag, no dead time
  refit        lag + sag fitted now on every real run with step logs, dead time fixed at 0
  refit+dead   lag + sag + dead time (whole steps), fitted the same way (failure_loop/timing.py's model)
Scored against the real outcome: placed vs not (sim "placed" = placed with no audit flag, as replay.py's
sim_preview), and the same failure label (missed grasp, not in slot, ...). Nothing is written into trials_v2.csv;
results go to runs/servo_test_<time>.json (with the refitted models).
"""
import csv
import glob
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
import timing                                                         # noqa: E402
from fit_servo import real_logs                                       # noqa: E402
import real_place                                                     # noqa: E402
from tracked_place import load_servo_fit                              # noqa: E402


def completed_rows():
    rows = []
    for path in sorted(glob.glob(os.path.join(ROOT, "real_runs", "*", "trials_v2.csv"))):
        if os.path.basename(os.path.dirname(path)).endswith("simfail"):
            continue
        for row in csv.DictReader(open(path)):
            if row.get("run_type") == "attempt" and row.get("ended") == "completed":
                rows.append({**row, **{k: float(row[k]) for k in ("vial_fwd_cm", "vial_left_cm", "cap_deg",
                                                                  "rack_fwd_cm", "rack_left_cm", "rack_deg")},
                             "run": os.path.basename(os.path.dirname(path))})
    return rows


def refit(delays):
    timing.DELAYS = delays
    runs = [p for p in glob.glob(os.path.join(ROOT, "real_runs", "*")) if os.path.isdir(p)
            and len(os.path.basename(p)) == 15 and os.path.basename(p)[:8].isdigit()]
    logs = [("", name, log, None) for name, log in real_logs(runs)]
    joints = timing.servo_fit(logs)
    model = (np.array([j["lag"] for j in joints]), np.radians([j["bias_deg"] for j in joints]),
             np.array([j["dead_steps"] for j in joints]))
    return model, joints, len(logs)


def main():
    rows = completed_rows()
    real_placed = np.array([r["label"] == "placed" for r in rows])
    print(f"{len(rows)} completed real attempts ({real_placed.sum()} placed)", flush=True)
    no_dead, no_dead_joints, n = refit(range(0, 1))
    dead, dead_joints, _ = refit(range(0, 5))
    print(f"refitted on {n} real step logs")
    for a, b in zip(no_dead_joints, dead_joints):
        print(f"  {a['joint']:13s} no dead time: {100 * a['lag']:3.0f} %/step, fit {a['rms_deg']:.2f} deg | "
              f"dead {b['dead_steps']}: {100 * b['lag']:3.0f} %/step, fit {b['rms_deg']:.2f} deg", flush=True)
    models = {"ideal": None, "fitted": load_servo_fit(), "refit": no_dead[:2], "refit+dead": dead}
    tip = real_place.load_tip_error()
    folder = os.path.join(ROOT, "policy-slow")

    results, report = {}, {"rows": [f"{r['run']} ep {r['episode']}" for r in rows],
                           "real_label": [r["label"] for r in rows],
                           "models": {"refit": no_dead_joints, "refit+dead": dead_joints}, "runs": {}}
    with Pool(os.cpu_count()) as pool:
        for tip_name, tip_error in (("exact arm", None), ("tip error", tip)):
            for name, servo in models.items():
                out = pool.map(replay.replay_one, [(r, folder, None, servo, tip_error) for r in rows], chunksize=1)
                sim_placed = np.array([placed and not flags for placed, _, flags, _ in out])
                labels = [("placed" if p else what) for p, (_, what, _, _) in zip(sim_placed, out)]
                key = f"{name}, {tip_name}"
                results[key] = (sim_placed, labels)
                report["runs"][key] = {"sim_placed": sim_placed.tolist(), "sim_label": labels}
                print(f"  {key} done", flush=True)

    print(f"\n{'sim model':28s} outcome agrees  label agrees  sim placed  (real: {real_placed.sum()} placed of {len(rows)})")
    for key, (sim_placed, labels) in results.items():
        agree = int((sim_placed == real_placed).sum())
        same = sum(a == r["label"] for a, r in zip(labels, rows))
        report["runs"][key].update(outcome_agrees=agree, label_agrees=same)
        print(f"{key:28s} {agree:6d}/{len(rows)}      {same:6d}/{len(rows)}     {int(sim_placed.sum()):5d}")
    out = os.path.join(ROOT, "runs", f"servo_test_{time.strftime('%Y%m%d-%H%M%S')}.json")
    json.dump(report, open(out, "w"), indent=1)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
