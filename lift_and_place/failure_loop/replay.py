"""Replay logged real attempts in sim, the way real_place.py's preview does, and write the result into trials_v2.csv.

    cd lift_and_place
    uv run python failure_loop/replay.py 'real_runs/2026111*'            # replay + write sim_preview into trials_v2.csv
    uv run python failure_loop/replay.py 'real_runs/2026111*' --near 0   # exact replay only (faster)

Why: runs before 2026-11-21 didn't log their sim preview, so fail2sim.triage() calls their failures "unknown". This
rebuilds each completed attempt's scene in sim (the vial and rack as the camera logged them, the arm starting at PARK
and swinging to HOME, as the live preview does), runs the policy through the same run_place() loop, and records:
- sim_preview: "placed" or "fails" (fails also when the audit flags a command, as in real_place.py)
- preview_label, preview_flags: label() of the sim run, and the audit checks it broke
- preview_source: "replay <date> <policy>, servo <fitted|ideal>"; " (run used another policy)" for runs older than
  --policy-since (e.g. the 600-step policies of 2026-11-12, before the current policy-slow was installed)
--servo fitted (default) makes the sim servos lag and sag like the real ones (servo_fit.json, fit_servo.py).
- sim_near: placed out of --near extra runs whose vial estimate carries a camera-sized error (DETECT_POS / DETECT_YAW,
  5 mm and 3 deg, as tracked_place.py assumes): how close to the edge the scene is for the policy. fail2sim.triage()
  uses it when present (0-2 of 10 policy weakness, 8-10 sim gap, 3-7 borderline) instead of the single replay
Each exact replay's step log is saved as epNNN_replay.npz beside the real one.

A replay is not the live preview: the arm starts at PARK instead of wherever it really was, and a replay with a newer
policy says what that policy does there, not why the logged run failed. Run it once per folder; rerunning replaces
the replay columns.
"""
import argparse
import csv
import glob
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # lift_and_place/
sys.path.insert(0, ROOT)
import real_place                                                     # noqa: E402  (also puts lift/ on the path)
from real_place import PlaceSimArm, real, run_place, vision           # noqa: E402
from so101 import scene                                               # noqa: E402
from so101.lift import lying_quat                                     # noqa: E402
from so101.place import RACK_TOP, is_placed                           # noqa: E402
from tracked_place import DETECT_POS, DETECT_YAW, label, load_policy, load_servo_fit  # noqa: E402

REPLAY_COLUMNS = ["sim_preview", "preview_label", "preview_flags", "preview_source", "sim_near"]
_POLICY = {}                           # per worker process: the loaded policy


def scene_of(row):
    """The logged scene: true vial (pos, axis) and rack corner / yaw, in the sim frame (as real_place.py's preview)."""
    vial_pos = np.array([row["vial_fwd_cm"] / 100 + real.PAN_XY[0], row["vial_left_cm"] / 100 + real.PAN_XY[1],
                         vision.LYING_Z])
    cap = np.radians(row["cap_deg"])
    corner = np.array([row["rack_fwd_cm"] / 100 + real.PAN_XY[0], row["rack_left_cm"] / 100 + real.PAN_XY[1]])
    return vial_pos, np.array([np.cos(cap), np.sin(cap), 0.0]), corner, np.radians(row["rack_deg"])


def replay_one(job):
    """One sim episode: (placed, label, audit flags, step log). job = (row, policy folder, estimate shift (dx, dy,
    dyaw) or None for the exact replay, servo model or None). The true scene is always the logged one; only the policy's
    vial estimate moves."""
    row, folder, shift, servo, tip_error = job
    if folder not in _POLICY:
        _POLICY[folder] = load_policy(folder)
    vial_pos, axis, corner, yaw = scene_of(row)
    slot = int(row["slot"])
    sim = PlaceSimArm(20_000 + int(row["episode"]), {
        "vial_pos": np.array([*vial_pos[:2], scene.MAT_TOP + 0.02]), "vial_quat": lying_quat(np.arctan2(axis[1], axis[0])),
        "rack_pos": corner, "rack_yaw": yaw, "slot": slot}, servo=servo, tip_error=tip_error)
    real.start_at(sim, np.r_[real.PARK[:5], 0.0])        # the live preview starts where the real arm is: parked
    arm = real.Audit(sim, "lab_follower")
    real.swing(arm, [*real.HOME[:5], 0.0])
    estimate = (vial_pos, axis)
    if shift is not None:                                 # a camera-sized error in what the policy is told
        turn = np.arctan2(axis[1], axis[0]) + shift[2]
        estimate = (vial_pos + [shift[0], shift[1], 0.0], np.array([np.cos(turn), np.sin(turn), 0.0]))
    top = np.array([*vision.rack_slot(corner, yaw, slot), RACK_TOP])
    log = run_place(arm, _POLICY[folder], estimate, top, real.MAX_DELTA, False)
    flags = [k for k, v in arm.bad.items() if v and k != "servo range"]
    placed = is_placed(sim.m, sim.d, slot, sim.env.slot0)
    return placed, label(log, placed), flags, log


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="run folders (globs are fine); each needs trials_v2.csv (relabel.py)")
    parser.add_argument("--policy", default="policy-slow", help="policy folder in lift_and_place/")
    parser.add_argument("--steps", type=int, default=real_place.STEPS, help="episode length the policy was trained with")
    parser.add_argument("--near", type=int, default=10, help="extra runs per scene with a camera-sized estimate error")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--servo", choices=("fitted", "ideal"), default="fitted",
                        help="fitted: sim servos as slow as the real ones (servo_fit.json, failure_loop/fit_servo.py); "
                             "ideal: MuJoCo's servos (the replays before 2026-11-21 22:00)")
    parser.add_argument("--tip-error", action="store_true",
                        help="the sim arm carries the real arm's measured tip error (tip_error.json, "
                             "failure_loop/fit_tip_error.py). Written to the *_tip columns (sim_preview_tip, "
                             "preview_label_tip, preview_flags_tip, preview_source_tip, sim_near_tip) and "
                             "epNNN_replay_tip.npz, beside the plain replay's")
    parser.add_argument("--policy-since", default="20261116-082103",
                        help="runs in folders older than this (YYYYMMDD-HHMMSS) used another policy; default: the "
                             "commit that installed the current policy-slow (615d243, 2026-11-16 08:21)")
    args = parser.parse_args()
    real_place.STEPS = args.steps
    folder = os.path.join(ROOT, args.policy)
    servo = load_servo_fit() if args.servo == "fitted" else None
    if args.servo == "fitted" and servo is None:
        sys.exit("no servo_fit.json: run failure_loop/fit_servo.py first, or use --servo ideal")
    tip_error = real_place.load_tip_error() if args.tip_error else None
    if args.tip_error and tip_error is None:
        sys.exit("no tip_error.json: run failure_loop/fit_tip_error.py first")
    suffix = "_tip" if args.tip_error else ""             # the plain replay's columns stay as they are
    columns = [c + suffix for c in REPLAY_COLUMNS]
    source = (f"replay {time.strftime('%Y-%m-%d')} {args.policy}, servo {args.servo}"
              + (", tip error (tip_error.json)" if args.tip_error else ""))
    rng = np.random.default_rng(args.seed)

    todo = []                                             # (csv path, row index, parsed row)
    tables = {}
    for run in sorted({p for pattern in args.runs for p in glob.glob(pattern) if os.path.isdir(p)}):
        path = os.path.join(run, "trials_v2.csv")
        if not os.path.exists(path):
            with open(os.path.join(run, "trials.csv")) as f:
                logged = sum(1 for _ in f) > 1        # header only = nothing logged (relabel.py writes no v2 there)
            if logged:
                print(f"  {os.path.basename(run)}: no trials_v2.csv (run relabel.py --write first); skipped")
            continue
        with open(path) as f:
            reader = csv.DictReader(f)
            fields, rows = reader.fieldnames, list(reader)
        tables[path] = (fields + [c for c in columns if c not in fields], rows)
        for i, row in enumerate(rows):
            if row.get("run_type") != "attempt" or row.get("ended") != "completed":
                continue
            parsed = {**row, **{k: float(row[k]) for k in ("vial_fwd_cm", "vial_left_cm", "cap_deg", "rack_fwd_cm",
                                                            "rack_left_cm", "rack_deg")}}
            todo.append((path, i, parsed))
    jobs = []
    for path, i, row in todo:
        jobs.append((row, folder, None, servo, tip_error))
        for _ in range(args.near):
            jobs.append((row, folder, (*rng.normal(0, DETECT_POS, 2), rng.normal(0, DETECT_YAW)), servo, tip_error))
    print(f"{len(todo)} attempts, {len(jobs)} sim episodes on {args.workers} workers ...", flush=True)
    with Pool(args.workers) as pool:
        results = pool.map(replay_one, jobs, chunksize=1)

    per = 1 + args.near
    for k, (path, i, row) in enumerate(todo):
        exact, near = results[k * per], results[k * per + 1:(k + 1) * per]
        placed, what, flags, log = exact
        run = os.path.dirname(path)
        np.savez(os.path.join(run, f"ep{int(row['episode']):03d}_replay{suffix}.npz"), **log)
        other = os.path.basename(run)[:15] < args.policy_since   # run folders are named YYYYMMDD-HHMMSS
        out = tables[path][1][i]
        result = dict(sim_preview="placed" if placed and not flags else "fails", preview_label=what,
                      preview_flags=";".join(flags),
                      preview_source=source + (" (run used another policy)" if other else ""),
                      sim_near=f"{sum(r[0] and not r[2] for r in near)}/{len(near)}" if near else "")
        out.update({key + suffix: value for key, value in result.items()})
        print(f"  {os.path.basename(run)} ep {row['episode']}: real {row['label']:12s} | sim {result['sim_preview']:6s}"
              f" ({what}{'; audit: ' + ', '.join(flags) if flags else ''}) | near {result['sim_near'] or '-'}"
              f"{'  [other policy]' if other else ''}")
    for path, (fields, rows) in tables.items():
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    print("written into each folder's trials_v2.csv (and epNNN_replay.npz)")


if __name__ == "__main__":
    main()
