"""Relabel logged real attempts with the current label() rule, and mark short test runs. Plain script.

    cd lift_and_place
    uv run python failure_loop/relabel.py                       # every folder in real_runs/: print what changes
    uv run python failure_loop/relabel.py real_runs/20261119-* --write   # also write trials_v2.csv in each folder

Why: label() (tracked_place.py) v1 counted any pass of the jaw through the "holding" range as a grasp, so a jaw that
closed on air was logged as "dropped". The v2 rule needs HOLD_DWELL steps in a row there. Old trials.csv files keep
the v1 labels; this writes trials_v2.csv next to each one (the original is never changed). fail2sim.read_trials
reads trials_v2.csv when it exists.

Added columns (the same ones real_place.py writes from 2026-11-21):
- run_type: "attempt", or "test" for short watched runs (--stop-after). Old logs don't record the option, so a run
  shorter than SHORT_RUN steps that never closed on nothing is taken as a test (that matches every such run in the
  ledger: --stop-after 10, 30, 60, 200).
- ended, reason: "completed" for attempts; "stopped early" + why for tests.
- grasp_hold_steps, steps_run: the longest run of steps in the holding range (the evidence behind the label) and
  the episode length.
- label_v1: the label the run was logged with. label_version: the rule now in `label`.
- sim_preview, preview_label, preview_flags, options: empty here (old runs did not log them). session_id: the
  folder's date.

Folders with no row (skipped scenes, guard stops, unplugged runs) can't be rebuilt as scenes; they are counted and
listed, so the totals in a report add up.
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # lift_and_place/
sys.path.insert(0, ROOT)
from tracked_place import LABEL_VERSION, grasp_hold_steps, label   # noqa: E402

SHORT_RUN = 300                        # steps; full real attempts logged so far ran 396-840
# the columns real_place.py writes after "note" (2026-11-21), plus label_v1; unknown ones stay empty for old logs
NEW_COLUMNS = ["run_type", "ended", "reason", "sim_preview", "preview_label", "preview_flags", "grasp_hold_steps",
               "steps_run", "label_version", "options", "session_id", "label_v1"]


def episode_log(folder, episode):
    """The episode's step log (epNNN.npz, else epNNN_partial.npz) as a dict of arrays, or None."""
    for name in (f"ep{episode:03d}.npz", f"ep{episode:03d}_partial.npz"):
        path = os.path.join(folder, name)
        if os.path.exists(path):
            with np.load(path) as data:
                return {key: data[key] for key in data.files}
    return None


def relabel_row(row, log, folder):
    """One trials.csv row -> the same row with the v2 label and the new columns."""
    if row.get("ended") and row.get("label_version") == LABEL_VERSION:
        # written by real_place.py since 2026-11-21: already v2, and "ended" says what happened (a skipped scene
        # has no step log of its own; an epNNN_partial.npz beside it can be the previous episode's, 2026-11-25)
        return {**row, "label_v1": row["label"]}
    out = {**row, **{column: "" for column in NEW_COLUMNS}, "label_v1": row["label"], "label_version": LABEL_VERSION,
           "session_id": os.path.basename(folder.rstrip("/"))[:8]}   # run folders are named YYYYMMDD-HHMMSS
    if log is None or len(log["q"]) == 0:
        out.update(run_type="attempt", ended="completed", reason="no step log to relabel from")
        out["label_version"] = "v1"          # nothing to recompute: keep the logged label, say so
        return out
    placed = bool(int(row["success"]))
    closed_on_nothing = bool((log["q"][:, 5] < -0.1).any())
    out["grasp_hold_steps"], out["steps_run"] = str(grasp_hold_steps(log)), str(len(log["q"]))
    out["label"] = label(log, placed)
    if len(log["q"]) < SHORT_RUN and not closed_on_nothing and not placed:
        out.update(run_type="test", ended="stopped early",
                   reason=f"short run ({len(log['q'])} steps), no grasp attempt: likely --stop-after")
    else:
        out.update(run_type="attempt", ended="completed")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", default=[os.path.join(ROOT, "real_runs", "*")],
                        help="run folders (globs are fine); default: every folder in real_runs/")
    parser.add_argument("--write", action="store_true", help="write trials_v2.csv in each folder")
    args = parser.parse_args()
    folders = sorted({path for pattern in args.runs for path in glob.glob(pattern) if os.path.isdir(path)
                      and not path.rstrip("/").endswith(("-sim", "-dry-sim"))})
    changed, kinds, empty = 0, {}, []
    for folder in folders:
        csv_path = os.path.join(folder, "trials.csv")
        if not os.path.exists(csv_path):
            continue
        with open(csv_path) as csv_file:
            reader = csv.DictReader(csv_file)
            fields, rows = reader.fieldnames or [], list(reader)
        if not rows:
            partial = sorted(glob.glob(os.path.join(folder, "ep*_partial.npz")))
            empty.append((os.path.basename(folder), [os.path.basename(p) for p in partial]))
            continue
        new_rows = [relabel_row(row, episode_log(folder, int(row["episode"])), folder) for row in rows]
        for row in new_rows:
            kinds[(row["run_type"], row["label"])] = kinds.get((row["run_type"], row["label"]), 0) + 1
            if row["label"] != row["label_v1"] or row["run_type"] != "attempt":
                changed += 1
                print(f"  {os.path.basename(folder)} ep {row['episode']}: {row['label_v1']} -> {row['label']}"
                      f" ({row['run_type']}, held {row['grasp_hold_steps'] or '?'} steps)")
        if args.write:
            with open(os.path.join(folder, "trials_v2.csv"), "w", newline="") as out_file:
                writer = csv.DictWriter(out_file, fieldnames=fields + [c for c in NEW_COLUMNS if c not in fields])
                writer.writeheader()
                writer.writerows(new_rows)
    total = sum(kinds.values())
    print(f"\n{len(folders)} folders, {total} rows, {changed} changed or marked as tests")
    for (run_type, what), count in sorted(kinds.items()):
        print(f"  {run_type:8s} {what:13s} {count}")
    print(f"{len(empty)} folders with no row (nothing to rebuild a scene from):")
    for name, partial in empty:
        print(f"  {name}{'  partial log: ' + ', '.join(partial) if partial else ''}")
    if not args.write:
        print("\n(dry run: add --write to save trials_v2.csv in each folder)")


if __name__ == "__main__":
    main()
