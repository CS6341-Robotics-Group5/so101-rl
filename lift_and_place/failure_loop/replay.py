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

What the policy is told (2026-12-02): by default the replay gives the policy what the real run gave it, from the
log: the gripper check's aim shifts and tip heights (check_* columns), or with no check the hand corrections in the
options (--vial-shift, --tip-dz), and the run's steps / speed / max_delta. --clean gives it the camera's clean scene
instead (the replays before 2026-12-02; 11-26's test found the clean replay can't tell which attempts fail).
Exception (2026-12-03): a gripper-check run on the exact sim arm (no --tip-error) gets the clean aim, still with its
own policy, steps and speed. The check's shifts cancel the real arm's error, so on an arm without that error they
aim 2-6 cm off: every check run replayed 0/10, real placements included. With the clean aim, 15 of 16 real
placements place in the replay. --tip-from-check was no better: it failed 14 of 16 real placements.
--tip-from-check (with --tip-error): the sim arm's tip error anchored to each run's own grasp check instead of one
global fit; written to the *_tipchk columns. Runs without a grasp reading use the global fit there.

A replay is not the live preview: the arm starts at PARK instead of wherever it really was, and a replay with a newer
policy says what that policy does there, not why the logged run failed. Run it once per folder; rerunning replaces
the replay columns.
"""
import argparse
import ast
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
# real.SPEED stays real.py's 0.8 here unless a run's options say otherwise (the replays before 2026-12-02 all ran at
# 0.8; real_place.py's own preview runs at the run's --speed, 1.0 since 2026-11-25)
_DEFAULTS = {"steps": real_place.STEPS, "speed": real.SPEED}


def scene_of(row):
    """The logged scene: true vial (pos, axis) and rack corner / yaw, in the sim frame (as real_place.py's preview)."""
    vial_pos = np.array([row["vial_fwd_cm"] / 100 + real.PAN_XY[0], row["vial_left_cm"] / 100 + real.PAN_XY[1],
                         vision.LYING_Z])
    cap = np.radians(row["cap_deg"])
    corner = np.array([row["rack_fwd_cm"] / 100 + real.PAN_XY[0], row["rack_left_cm"] / 100 + real.PAN_XY[1]])
    return vial_pos, np.array([np.cos(cap), np.sin(cap), 0.0]), corner, np.radians(row["rack_deg"])


def options_of(row):
    """The run's logged options (real_place.py's `options` column, "key=value;..."), values parsed; {} if not logged
    (runs before 2026-11-25)."""
    out = {}
    for item in (row.get("options") or "").split(";"):
        if "=" in item:
            key, value = item.split("=", 1)
            try:
                out[key] = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                out[key] = value
    return out


def _cm(row, key):
    value = row.get(key, "")
    return float(value) / 100 if value not in ("", None) else None


def told(row):
    """What the real run told the policy, beyond the camera's scene (real_place.py main): the gripper check's aim
    shifts and tip heights (check_* columns: the hand corrections when the check read no board), or, with no check,
    the hand corrections --vial-shift and --tip-dz from the options. Returns (vial shift (m, 2), slot shift (m, 2),
    tip_dz: a number or (mat, rack) in m, source text)."""
    options = options_of(row)
    if _cm(row, "check_vial_fwd_cm") is not None:          # --gripper-check: the aim as the check left it
        vial = np.array([_cm(row, "check_vial_fwd_cm"), _cm(row, "check_vial_left_cm")])
        slot = np.array([_cm(row, "check_slot_fwd_cm") or 0.0, _cm(row, "check_slot_left_cm") or 0.0])
        dz = np.array([_cm(row, "check_dz_mat_cm") or 0.0, _cm(row, "check_dz_rack_cm") or 0.0])
        return vial, slot, dz, f"gripper check ({row.get('check_read') or 'no board read'})"
    if not options:
        return np.zeros(2), np.zeros(2), 0.0, "options not logged"
    vial = np.array(options.get("vial_shift") or [0.0, 0.0], float)[:2] / 100
    tip_dz = np.array(options.get("tip_dz") or [0.0], float) / 100
    return vial, np.zeros(2), (float(tip_dz[0]) if len(tip_dz) == 1 else tip_dz[:2]), "hand corrections"


def policy_for(row, default, told_mode):
    """(policy folder to replay with, whether it is the one the run used). Told mode: the run's own policy (options
    `policy`) when its folder is here (loop copies may live on one laptop only), else the default."""
    default_folder = os.path.join(ROOT, default)
    logged = options_of(row).get("policy") if told_mode else None
    if not logged:
        return default_folder, True
    folder = os.path.join(ROOT, str(logged))
    if os.path.exists(os.path.join(folder, "model.zip")):
        return folder, True
    return default_folder, os.path.normpath(str(logged)) == os.path.normpath(default)


def tip_from_check(row, tip_error):
    """The sim arm's tip error for this run, anchored to its grasp check: the global model's shape (tip_error.json's
    slope over height) moved so that at the check's height (CHECK_FLOOR, servos' numbers: the grasp checks stop at
    8.5 cm) the believed - true tip is what the check measured, (aim shift, -tip height). None without a grasp reading.
    The aim shift also holds the move onto the rack marker's plane: a few mm (2026-11-25..12-01 logs)."""
    if "grasp" not in (row.get("check_read") or "").split(";") or tip_error is None:
        return None
    a, b, z_range = tip_error
    measured = np.array([_cm(row, "check_vial_fwd_cm"), _cm(row, "check_vial_left_cm"), -_cm(row, "check_dz_mat_cm")])
    return measured - b * np.clip(real_place.CHECK_FLOOR, *z_range), b, z_range


def replay_one(job):
    """One sim episode: (placed, label, audit flags, step log). job = (row, policy folder, estimate shift (dx, dy,
    dyaw) or None for the exact replay, servo model or None, tip error or None[, replay settings]). The true scene is
    always the logged one; only what the policy is told moves. Replay settings (a dict, replay.py's main): "told": give
    the policy what the real run gave it (told()), and the run's steps / speed / max_delta; "tip_from_check": anchor
    the tip error to the run's grasp check (tip_from_check())."""
    row, folder, shift, servo, tip_error = job[:5]
    settings = job[5] if len(job) > 5 else {}
    options = options_of(row) if settings.get("told") else {}
    # per job (a worker runs many): the run's own settings, else the defaults this module started with
    real_place.STEPS = int(options.get("steps", settings.get("steps", _DEFAULTS["steps"])))
    real.SPEED = float(options.get("speed", _DEFAULTS["speed"]))
    max_delta = float(options.get("max_delta", real.MAX_DELTA))
    if settings.get("tip_from_check"):
        tip_error = tip_from_check(row, tip_error) or tip_error
    if folder not in _POLICY:
        _POLICY[folder] = load_policy(folder)
    vial_pos, axis, corner, yaw = scene_of(row)
    slot = int(row["slot"])
    sim = PlaceSimArm(20_000 + int(row["episode"]), {
        "vial_pos": np.array([*vial_pos[:2], scene.MAT_TOP + 0.02]), "vial_quat": lying_quat(np.arctan2(axis[1], axis[0])),
        "rack_pos": corner, "rack_yaw": yaw, "slot": slot}, servo=servo, tip_error=tip_error)
    real.start_at(sim, np.r_[real.PARK[:5], 0.0])        # the live preview starts where the real arm is: parked
    arm = real.Audit(sim, "lab_follower", max_delta)
    real.swing(arm, [*real.HOME[:5], 0.0])
    estimate = (vial_pos, axis)
    top = np.array([*vision.rack_slot(corner, yaw, slot), RACK_TOP])
    tip_dz = 0.0
    if settings.get("told"):                              # the aim the real run used, not the camera's clean scene
        vial_shift, slot_shift, tip_dz, _ = told(row)
        if _cm(row, "check_vial_fwd_cm") is not None and tip_error is None:
            # 2026-12-03: the check's shifts cancel the real arm's error; on an exact sim arm they only aim it 2-6 cm
            # off (every check run replayed 0/10, its real placements too). The check leaves an arm that hits what it
            # aims at, which is what an exact arm told the clean scene does (that replay placed 15 of 16 real
            # placements): so the clean aim, with the run's own policy, steps and speed.
            vial_shift, slot_shift, tip_dz = np.zeros(2), np.zeros(2), 0.0
        estimate = (vial_pos + np.r_[vial_shift, 0.0], axis)
        top = top + np.r_[slot_shift, 0.0]
    if shift is not None:                                 # a camera-sized error in what the policy is told
        turn = np.arctan2(axis[1], axis[0]) + shift[2]
        estimate = (estimate[0] + [shift[0], shift[1], 0.0], np.array([np.cos(turn), np.sin(turn), 0.0]))
    log = run_place(arm, _POLICY[folder], estimate, top, max_delta, False, tip_dz)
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
    parser.add_argument("--clean", action="store_true",
                        help="give the policy the camera's clean scene, not what the run told it (check / hand "
                             "corrections, the run's steps and speed): the replays before 2026-12-02")
    parser.add_argument("--tip-from-check", action="store_true",
                        help="with --tip-error: anchor the tip error to each run's grasp check (*_tipchk columns)")
    args = parser.parse_args()
    if args.tip_from_check and not args.tip_error:
        sys.exit("--tip-from-check needs --tip-error (its shape over height comes from tip_error.json)")
    real_place.STEPS = args.steps
    settings = {"told": not args.clean, "tip_from_check": args.tip_from_check, "steps": args.steps}
    servo = load_servo_fit() if args.servo == "fitted" else None
    if args.servo == "fitted" and servo is None:
        sys.exit("no servo_fit.json: run failure_loop/fit_servo.py first, or use --servo ideal")
    tip_error = real_place.load_tip_error() if args.tip_error else None
    if args.tip_error and tip_error is None:
        sys.exit("no tip_error.json: run failure_loop/fit_tip_error.py first")
    suffix = ("_tipchk" if args.tip_from_check else "_tip") if args.tip_error else ""   # the plain columns stay
    columns = [c + suffix for c in REPLAY_COLUMNS]
    source = (f"replay {time.strftime('%Y-%m-%d')} {args.policy}, servo {args.servo}"
              + (", tip error (tip_error.json" + (", anchored to the run's grasp check)" if args.tip_from_check else ")")
                 if args.tip_error else "")
              + (", clean scene" if args.clean else ", told as the run"))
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
        folder = policy_for(row, args.policy, settings["told"])[0]
        jobs.append((row, folder, None, servo, tip_error, settings))
        for _ in range(args.near):
            jobs.append((row, folder, (*rng.normal(0, DETECT_POS, 2), rng.normal(0, DETECT_YAW)), servo, tip_error,
                         settings))
    print(f"{len(todo)} attempts, {len(jobs)} sim episodes on {args.workers} workers ...", flush=True)
    with Pool(args.workers) as pool:
        results = pool.map(replay_one, jobs, chunksize=1)

    per = 1 + args.near
    for k, (path, i, row) in enumerate(todo):
        exact, near = results[k * per], results[k * per + 1:(k + 1) * per]
        placed, what, flags, log = exact
        run = os.path.dirname(path)
        np.savez(os.path.join(run, f"ep{int(row['episode']):03d}_replay{suffix}.npz"), **log)
        used, own = policy_for(row, args.policy, settings["told"])
        # run folders are named YYYYMMDD-HHMMSS; a run that logged its policy says it itself
        other = not own or (not options_of(row) and os.path.basename(run)[:15] < args.policy_since)
        out = tables[path][1][i]
        how = told(row)[3] if settings["told"] else "clean scene"
        if settings["told"] and _cm(row, "check_vial_fwd_cm") is not None and tip_error is None:
            how += ": clean aim on the exact arm"
        result = dict(sim_preview="placed" if placed and not flags else "fails", preview_label=what,
                      preview_flags=";".join(flags),
                      preview_source=source + f" [{how}; policy {os.path.relpath(used, ROOT)}]"
                      + (" (run used another policy)" if other else ""),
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
