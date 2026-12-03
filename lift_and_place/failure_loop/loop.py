"""One round of the failure-guided Sim2Real2Sim loop for the place policy. Plain script.

    cd lift_and_place
    uv run python failure_loop/loop.py real_runs/20261020-*    # learn from these runs' failures (real: condition C)
    ... --include-borderline                                   # also failures the sim places 3-7 of 10 times
    ... --include-unknown                                      # also runs that logged no sim preview (pre 2026-11-21)
    ... --all-failures                                         # every failure, sim gaps included (no triage)
    ... --mix 0.5                                              # half failure variations, half random scenes
    uv run python failure_loop/loop.py real_runs/*-simfail     # from sim failures (fail2sim.py --from-sim: condition B)
    uv run python failure_loop/loop.py --uniform               # same extra compute, random scenes (condition A)
    ... --install                                              # also copy the chosen copy into policy-slow/

Needs demos/place_slow.npz, the demonstrations policy-slow was copied from. demos/ is not in git; make it once with
    caffeinate -i uv run python robust_bc.py collect --demos 5000      # ~1 h, keeps ~3850
Recipe (policy-slow's): the script played at its own speed (robust_bc.SPEED) in 14 s episodes (robust_bc.STEPS), and
copies made by robust_bc.copy. Every scene the copies are judged on uses that episode length too.

How this fits: real_place.py (or fail2sim.py --from-sim) logs attempts -> fail2sim.py rebuilds the failed scenes
in sim and varies them -> here the hand-written script is recorded in those scenes (extra demonstrations, added to
the existing ones) -> robust_bc.copy copies the combined demonstrations a few times (behaviour cloning) -> the copies are
judged on validation scenes (ordinary random ones, and fresh variations of the failures) in the real-arm view ->
the best one is reported (and installed with --install). Then back to the arm for the next round.

Matched compute: every condition adds the same number of extra demonstration scenes (--extra) to the same base.

Key ideas for a newcomer:
- The three conditions are the project's experiment. A adds random scenes, B adds scenes around the policy's sim
  failures, C adds scenes around its real failures. Only where the extra scenes come from differs, so a better
  result can be credited to the failures and not to more data.
- "Copies": behaviour cloning gives a noticeably different policy for each random seed, so a round trains a few
  and keeps the best.
- Validation vs test scenes: the copies are compared on validation scenes. The test scenes are kept for the final
  number, so picking the best copy can't inflate it.
"""
import argparse
import glob
import json
import os
import shutil
import sys
import time

import numpy as np

import fail2sim                                                     # also puts lift_and_place/ on the import path
from fail2sim import ROOT
from robust_bc import SPEED, STEPS, copy
from so101 import imitate
from tracked_place import measure, run_episode

ON = dict(quant=True, detect=True, track=True, rack=True, episode_steps=STEPS)   # the real-arm view (tracked_place.py)
VAL_FAIL_SEEDS = 800_000                                           # fresh failure variations for judging copies


def judge(folder, failures, n_val, n_fail):
    """(placed on random validation scenes, placed on fresh variations of the failures), real-arm view."""
    placed_random, _ = measure(ON, n_val, folder)     # fraction placed on ordinary random validation scenes
    if not failures:
        return placed_random, np.nan                  # nan: "no number", for --uniform runs given no failures
    from multiprocessing import Pool
    # frac 1.0: every scene is a failure variation. The seed differs from training's (1), so these are new variations
    scenes = fail2sim.mixture(failures, n_fail, 1.0, seed=VAL_FAIL_SEEDS)
    with Pool(8) as pool:
        results = pool.starmap(run_episode, [(ON, VAL_FAIL_SEEDS + i, folder, layout)
                                             for i, layout in enumerate(scenes)])
    return placed_random, float(np.mean([result[0] for result in results]))   # result[0]: placed or not


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", help="run folders with trials.csv (globs are fine)")
    parser.add_argument("--uniform", action="store_true", help="extra demos from random scenes instead (condition A)")
    parser.add_argument("--base", default="demos/place_slow.npz", help="the demonstrations the current policy came from")
    parser.add_argument("--policy", default="policy-slow", help="the policy in use (a folder in lift_and_place/)")
    parser.add_argument("--extra", type=int, default=1500, help="extra demonstration scenes to try")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="one copy per seed")
    parser.add_argument("--val", type=int, default=400, help="random validation scenes per copy")
    parser.add_argument("--val-fail", type=int, default=200, help="failure-variation scenes per copy")
    parser.add_argument("--install", action="store_true", help="copy the best copy into --policy's folder")
    parser.add_argument("--include-borderline", action="store_true",
                        help="also learn from failures the sim places only sometimes (3-7 of 10 nudged replays)")
    parser.add_argument("--include-unknown", action="store_true",
                        help="also learn from failures with no logged sim preview (runs before 2026-11-21)")
    parser.add_argument("--all-failures", action="store_true",
                        help="learn from every failure, sim gaps included (the behaviour before triage)")
    parser.add_argument("--mix", type=float, default=1.0,
                        help="share of the extra scenes that are failure variations; the rest are random scenes (the "
                             "proposal's fixed mixture of the uniform sampler and the failure density). 1.0 = all "
                             "failure variations (round 1, 2026-11-26: C then lost ~9 points on random scenes)")
    args = parser.parse_args()
    if not 0.0 <= args.mix <= 1.0:
        sys.exit("--mix is a share: 0 to 1")

    rows = fail2sim.read_trials([path for pattern in args.runs for path in glob.glob(pattern)])
    # Which failures teach the policy something (fail2sim.triage): ones its sim preview also failed (policy weakness)
    # and the policy's own sim failures (condition B). A real failure whose preview placed is a sim gap: more scenes
    # like it train on a sim that already succeeds there, so they are left out unless --all-failures. A borderline
    # failure (the sim places it 3-7 of 10 times) is left out unless --include-borderline.
    use = ({"policy weakness", "sim failure"} | ({"borderline"} if args.include_borderline else set())
           | ({"unknown"} if args.include_unknown else set()))
    failed = [row for row in rows if not row["success"]]
    counts = {name: sum(row["triage"] == name for row in failed) for name in sorted({row["triage"] for row in failed})}
    failures = [fail2sim.to_scene(row) for row in failed if args.all_failures or row["triage"] in use]
    if not args.uniform and not failures:
        sys.exit(f"no failures to learn from; failures by triage: {counts}. Give runs with trials.csv, add "
                 "--include-borderline or --include-unknown, or use --uniform")
    print(f"failures by triage: {counts}; learning from {len(failures)}")
    tag = time.strftime("%Y%m%d-%H%M%S") + ("-uniform" if args.uniform else f"-{len(failures)}fail")
    if not args.uniform and args.mix < 1.0:
        tag += f"-mix{round(100 * args.mix)}"
    out = os.path.join(ROOT, "runs", f"loop_{tag}")
    os.makedirs(out)
    print(f"round {tag}: {len(rows)} logged attempts, {len(failures)} failures")

    # 1. extra demonstrations: variations of the failures (a --mix share; the rest random), or all random (--uniform),
    # recorded from the hand-written script
    scenes = [None] * args.extra if args.uniform else fail2sim.mixture(failures, args.extra, args.mix, seed=1)
    # only the successful episodes are kept; same speed and length as the base demos
    new = imitate.collect(args.extra, scenes=scenes, first_seed=700_000, speed=SPEED, episode_steps=STEPS)
    base = dict(np.load(os.path.join(ROOT, args.base)))
    # append the new rows to the old table: observations, the script's actions, and the returns
    merged = {key: np.concatenate([base[key], new[key]]) for key in ("obs", "actions", "returns")}
    merged.update(episodes=int(base["episodes"]) + new["episodes"], tried=int(base["tried"]) + new["tried"])
    demos = os.path.join(ROOT, "demos", f"loop_{tag}.npz")
    np.savez_compressed(demos, **merged)
    print(f"extra demos: {new['episodes']}/{args.extra} kept; total {merged['episodes']} -> {demos}")

    # 2. copies, 3. judged on validation scenes only (never the test scenes)
    results = []
    for seed in args.seeds:
        run = copy(demos, seed)                       # behaviour cloning only (robust_bc.copy), -> runs/<folder>
        placed_random, placed_failures = judge(run, failures, args.val, args.val_fail)
        results.append({"seed": seed, "run": run, "val": placed_random, "val_fail": placed_failures})
        print(f"  copy {seed}: random scenes {100 * placed_random:.1f} %, failure variations "
              f"{100 * placed_failures:.1f} %", flush=True)

    # pick on the average of both (or random scenes alone for --uniform without failures)
    score = lambda result: np.nanmean([result["val"], result["val_fail"]])   # nanmean skips a missing number
    best = max(results, key=score)
    current = judge(os.path.join(ROOT, args.policy), failures, args.val, args.val_fail)   # the policy in use, same scenes
    report = {"tag": tag, "failures": len(failures), "mix": None if args.uniform else args.mix,
              "extra_kept": new["episodes"], "copies": results,
              "best": best, "current_policy": {"val": current[0], "val_fail": current[1]}}
    json.dump(report, open(os.path.join(out, "report.json"), "w"), indent=1, default=float)
    print(f"current policy: random {100 * current[0]:.1f} %, failure variations {100 * current[1]:.1f} %")
    print(f"best copy: seed {best['seed']} ({best['run']})")
    if args.install:
        for file_name in ("model.zip", "vecnormalize.pkl"):
            shutil.copy(os.path.join(best["run"], file_name), os.path.join(ROOT, args.policy, file_name))
        print(f"installed into {args.policy}/ (update its README.md)")


if __name__ == "__main__":
    main()
