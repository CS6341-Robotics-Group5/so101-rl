"""One round of the failure-guided Sim2Real2Sim loop for the place policy. Plain script.

    uv run python loop.py real_runs/20261020-*                 # learn from these runs' failures (real: condition C)
    uv run python loop.py real_runs/*-simfail                  # from sim failures (fail2sim.py --from-sim: condition B)
    uv run python loop.py --uniform                            # same extra compute, random scenes (condition A)
    ... --install                                              # also copy the chosen policy into policy/

How this fits: real_place.py (or fail2sim.py --from-sim) logs attempts -> fail2sim.py rebuilds the failed scenes
in sim and varies them -> here the hand-written script is recorded in those scenes (extra demonstrations, added to
the existing ones) -> train.py copies the combined demonstrations (behaviour cloning) a few times -> the copies are
judged on validation scenes (ordinary random ones, and fresh variations of the failures) in the real-arm view ->
the best one is reported (and installed with --install). Then back to the arm for the next round.

Matched compute: every condition adds the same number of extra demonstration scenes (--extra) to the same base.
"""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np

import fail2sim
from so101 import imitate
from tracked_place import measure, run_episode

HERE = os.path.dirname(os.path.abspath(__file__))
ON = dict(quant=True, detect=True, track=True, rack=True)          # the real-arm view (tracked_place.py)
VAL_FAIL_SEEDS = 800_000                                           # fresh failure variations for judging copies


def judge(folder, failures, n_val, n_fail):
    """(placed on random validation scenes, placed on fresh variations of the failures), real-arm view."""
    val, _ = measure(ON, n_val, folder)
    if not failures:
        return val, np.nan
    from multiprocessing import Pool
    scenes = fail2sim.mixture(failures, n_fail, 1.0, seed=VAL_FAIL_SEEDS)
    with Pool(8) as p:
        res = p.starmap(run_episode, [(ON, VAL_FAIL_SEEDS + i, folder, s) for i, s in enumerate(scenes)])
    return val, float(np.mean([r[0] for r in res]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*", help="run folders with trials.csv (globs are fine)")
    p.add_argument("--uniform", action="store_true", help="extra demos from random scenes instead (condition A)")
    p.add_argument("--base", default="demos/place_v2.npz", help="the demonstrations the current policy came from")
    p.add_argument("--extra", type=int, default=1500, help="extra demonstration scenes to try")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="one copy per seed")
    p.add_argument("--val", type=int, default=400, help="random validation scenes per copy")
    p.add_argument("--val-fail", type=int, default=200, help="failure-variation scenes per copy")
    p.add_argument("--install", action="store_true", help="copy the best copy into policy/")
    a = p.parse_args()

    rows = fail2sim.read_trials([x for r in a.runs for x in glob.glob(r)])
    failures = [fail2sim.to_scene(r) for r in rows if not r["success"]]
    if not a.uniform and not failures:
        sys.exit("no failures to learn from (give runs with trials.csv, or --uniform)")
    tag = time.strftime("%Y%m%d-%H%M%S") + ("-uniform" if a.uniform else f"-{len(failures)}fail")
    out = os.path.join(HERE, "runs", f"loop_{tag}")
    os.makedirs(out)
    print(f"round {tag}: {len(rows)} logged attempts, {len(failures)} failures")

    # 1. extra demonstrations: variations of the failures (or random scenes), recorded from the hand-written script
    scenes = [None] * a.extra if a.uniform else fail2sim.mixture(failures, a.extra, 1.0, seed=1)
    new = imitate.collect(a.extra, scenes=scenes, first_seed=700_000)
    base = dict(np.load(os.path.join(HERE, a.base)))
    merged = {k: np.concatenate([base[k], new[k]]) for k in ("obs", "actions", "returns")}
    merged.update(episodes=int(base["episodes"]) + new["episodes"], tried=int(base["tried"]) + new["tried"])
    demos = os.path.join(HERE, "demos", f"loop_{tag}.npz")
    np.savez_compressed(demos, **merged)
    print(f"extra demos: {new['episodes']}/{a.extra} kept; total {merged['episodes']} -> {demos}")

    # 2. copies, 3. judged on validation scenes only (never the test scenes)
    results = []
    for seed in a.seeds:
        log = subprocess.run([sys.executable, "train.py", "--task", "place", "--envs", "8", "--steps", "0",
                              "--seed", str(seed), "--bc", demos], cwd=HERE, capture_output=True, text=True).stdout
        run = os.path.join(HERE, re.findall(r"-> (runs/\S+)", log)[-1])
        val, vf = judge(run, failures, a.val, a.val_fail)
        results.append({"seed": seed, "run": run, "val": val, "val_fail": vf})
        print(f"  copy {seed}: random scenes {100 * val:.1f} %, failure variations {100 * vf:.1f} %", flush=True)

    # pick on the average of both (or random scenes alone for --uniform without failures)
    score = lambda r: np.nanmean([r["val"], r["val_fail"]])
    best = max(results, key=score)
    current = judge(os.path.join(HERE, "policy"), failures, a.val, a.val_fail)
    report = {"tag": tag, "failures": len(failures), "extra_kept": new["episodes"], "copies": results,
              "best": best, "current_policy": {"val": current[0], "val_fail": current[1]}}
    json.dump(report, open(os.path.join(out, "report.json"), "w"), indent=1, default=float)
    print(f"current policy: random {100 * current[0]:.1f} %, failure variations {100 * current[1]:.1f} %")
    print(f"best copy: seed {best['seed']} ({best['run']})")
    if a.install:
        for f in ("model.zip", "vecnormalize.pkl"):
            shutil.copy(os.path.join(best["run"], f), os.path.join(HERE, "policy", f))
        print("installed into policy/ (update policy/README.md)")


if __name__ == "__main__":
    main()
