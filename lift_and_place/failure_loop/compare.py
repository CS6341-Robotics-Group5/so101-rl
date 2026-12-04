"""Score several place policies on the same scenes: the common comparison of conditions A, B and C.

    cd lift_and_place
    uv run python failure_loop/compare.py                              # policy-slow + the latest A, B and C rounds
    uv run python failure_loop/compare.py --policies policy-slow runs/robustbc_...   # any policy folders

Why: loop.py judges each round's copies on its own failure variations (A on none, B on sim-failure variations, C on
real-failure variations), so the three reports can't be lined up. Here every policy plays the same scenes:
  test        random scenes from the test seeds (10000+): never used to make or pick a copy
  real_C      fresh variations of the real failures C learned from (policy weakness + borderline)
  real_all    fresh variations of every completed real failure (sim gaps included)
  sim_B       fresh variations of B's sim failures (the -simfail log)
  tip_test    random test scenes on the sim arm with the real arm's measured tip error (tip_error.json)
  tip_real    the logged real scenes (all completed real attempts) on that sim arm, as replay.py --tip-error
  tip_test_check, tip_real_check   the same scenes with the gripper check (--gripper-check), as the real runs use it:
              a sim preview on an exact arm gives the two hover poses (real_place.hover_poses), the tip-error arm stops
              there, the camera "sees" the true tip + N(0, CHECK_NOISE) per axis, the servos' tip is Kin(arm.read()),
              and real_place.corrected() moves the vial / slot and sets the tip heights, as real_place.check_episode
              (a correction over 4 cm is not trusted: that target stays uncorrected; the real run uses hand corrections)
All but the tip_ sets run in the real-arm view (tracked_place.TrackedPlaceEnv, as loop.py's judge). Variations use a
seed none of the rounds used (900_000). Each number is the placed fraction with a 95 % interval (normal approximation).
Results: printed, and written to runs/compare_<time>.json.
"""
import argparse
import glob
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

import fail2sim                                                     # also puts lift_and_place/ on the import path
from fail2sim import ROOT
from robust_bc import STEPS
from tracked_place import run_episode

ON = dict(quant=True, detect=True, track=True, rack=True, episode_steps=STEPS)   # the real-arm view, as loop.judge
TEST_SEEDS, VAR_SEED = 10_000, 900_000


def latest_round(kind):
    """The best copy of the newest loop round of a kind ("uniform" or "<n>fail" with a source)."""
    reports = sorted(glob.glob(os.path.join(ROOT, "runs", "loop_*", "report.json")))
    for path in reversed(reports):
        report = json.load(open(path))
        if kind(report["tag"]):
            return report["best"]["run"]
    return None


CHECK_NOISE = 0.005    # m per axis: the wall camera's error on the jaw tip in the gripper check (Yusuf, 2026-12-03)


def sim_check(arm, plan, vial, top, rng):
    """real_place.check_episode on a sim arm: stop above the grasp and the release (hover_poses of the preview plan),
    compare the true tip (+ camera noise) with the servos' tip, correct the vial / slot with real_place.corrected.
    Returns (vial, slot top, tip_dz (mat, rack)) for run_place."""
    import real_place as rp
    real, kin = rp.real, rp.real.Kin()
    pos, axis = vial
    dz = np.zeros(2)
    hovers = rp.hover_poses(plan, top)
    for k, (name, target) in enumerate((("grasp", np.asarray(pos, float)), ("release", top))):
        if hovers[name] is None:
            continue
        real.swing(arm, [*real.HOME[:5], rp.CHECK_JAW])
        real.swing(arm, np.r_[hovers[name][:5], rp.CHECK_JAW])
        seen = kin(arm.d.qpos[arm.env.qadr])[0] + rng.normal(0, CHECK_NOISE, 3)   # true tip, as the camera sees it
        believed = kin(arm.read())[0]                                              # read() carries the tip error
        real.swing(arm, [*real.HOME[:5], arm.read()[5]])
        found = rp.corrected(target, (seen, believed), "vial" if name == "grasp" else "slot")
        if found is None:
            continue
        dz[k] = found[1]
        if name == "grasp":
            pos = found[0]
        else:
            top = found[0]
    return (pos, axis), top, dz


def tip_episode(job):
    """One episode on real_place.PlaceSimArm with the measured tip error: placed or not. job = (folder, seed, scene[,
    check]); check: run the gripper check first (sim_check), as real runs with --gripper-check."""
    import contextlib
    import io

    import real_place as rp
    folder, seed, scene = job[:3]
    check = len(job) > 3 and job[3]
    real = rp.real
    if folder not in tip_episode.policies:
        tip_episode.policies[folder] = rp.load_policy(folder)
    policy = tip_episode.policies[folder]

    def fresh(tip_error):
        arm = real.Audit(rp.PlaceSimArm(seed, scene, tip_error=tip_error), "lab_follower", real.MAX_DELTA)
        real.start_at(arm, np.r_[real.PARK[:5], 0.0])
        real.swing(arm, [*real.HOME[:5], 0.0])
        return arm

    with contextlib.redirect_stdout(io.StringIO()):
        arm = fresh(rp.load_tip_error())
        slot, vial = arm.env.slot, real.lift.vial_pose(arm.m, arm.d)
        top = np.array([*rp.slot_xy(arm.d, slot), rp.RACK_TOP])
        tip_dz = 0.0
        if check:   # the live sim preview (an exact arm, the camera's scene) gives the poses to stop at
            plan = rp.run_place(fresh(None), policy, vial, top, real.MAX_DELTA, False)
            vial, top, tip_dz = sim_check(arm, plan, vial, top, np.random.default_rng(seed))
        rp.run_place(arm, policy, vial, top, real.MAX_DELTA, False, tip_dz)
    return bool(rp.is_placed(arm.m, arm.d, slot, arm.env.slot0))


tip_episode.policies = {}


def tracked(job):
    folder, seed, scene = job
    return run_episode(ON, seed, folder, scene)[0]


def interval(hits):
    p, n = float(np.mean(hits)), len(hits)
    return p, 1.96 * np.sqrt(p * (1 - p) / n), n


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policies", nargs="+", help="policy folders (default: policy-slow + latest A, B, C)")
    parser.add_argument("--n", type=int, default=400, help="random test scenes")
    parser.add_argument("--n-var", type=int, default=200, help="variations per failure set")
    parser.add_argument("--n-tip", type=int, default=200, help="random test scenes with the tip error")
    parser.add_argument("--workers", type=int, default=os.cpu_count() - 2)
    parser.add_argument("--sets", nargs="+", help="only these scene sets (e.g. tip_test tip_test_check); default all")
    args = parser.parse_args()

    if args.policies:
        policies = {os.path.basename(p.rstrip("/\\")): os.path.join(ROOT, p) for p in args.policies}
    else:
        policies = {"policy-slow": os.path.join(ROOT, "policy-slow"),
                    "A uniform": latest_round(lambda tag: tag.endswith("-uniform")),
                    "B sim failures": latest_round(lambda tag: tag.endswith("-125fail")),
                    "C real failures": latest_round(lambda tag: tag.endswith("-15fail"))}
    for name, folder in policies.items():
        if not folder or not os.path.exists(os.path.join(folder, "model.zip")):
            sys.exit(f"{name}: no policy folder ({folder})")
        print(f"{name:16s} {os.path.relpath(folder, ROOT)}")

    real_runs = [p for p in glob.glob(os.path.join(ROOT, "real_runs", "*"))
                 if os.path.basename(p)[:15].replace("-", "").isdigit() and len(os.path.basename(p)) == 15]
    real_rows = fail2sim.read_trials(real_runs)
    real_failed = [r for r in real_rows if not r["success"]]
    real_c = [fail2sim.to_scene(r) for r in real_failed if r["triage"] in ("policy weakness", "borderline")]
    real_all = [fail2sim.to_scene(r) for r in real_failed]
    simfail = sorted(glob.glob(os.path.join(ROOT, "real_runs", "*-simfail")))[-1:]
    sim_b = [fail2sim.to_scene(r) for r in fail2sim.read_trials(simfail) if not r["success"]]
    print(f"scenes: {args.n} test; variations of {len(real_c)} (C) / {len(real_all)} (all) real failures and "
          f"{len(sim_b)} sim failures; {args.n_tip} test + {len(real_rows)} real scenes with the tip error")

    sets = {"test": [(TEST_SEEDS + i, None) for i in range(args.n)]}
    for name, failures in (("real_C", real_c), ("real_all", real_all), ("sim_B", sim_b)):
        scenes = fail2sim.mixture(failures, args.n_var, 1.0, seed=VAR_SEED)
        sets[name] = [(VAR_SEED + i, scene) for i, scene in enumerate(scenes)]
    tip_sets = {"tip_test": [(TEST_SEEDS + i, None) for i in range(args.n_tip)],
                "tip_real": [(20_000 + int(r["episode"]), fail2sim.env_scene(fail2sim.to_scene(r))) for r in real_rows]}
    tip_sets.update({f"{name}_check": [(s, sc, True) for s, sc in jobs] for name, jobs in list(tip_sets.items())})
    if args.sets:
        sets = {k: v for k, v in sets.items() if k in args.sets}
        tip_sets = {k: v for k, v in tip_sets.items() if k in args.sets}

    results = {}
    start = time.time()
    with Pool(args.workers) as pool:
        for name, folder in policies.items():
            results[name] = {}
            for set_name, jobs in sets.items():
                results[name][set_name] = pool.map(tracked, [(folder, s, sc) for s, sc in jobs], chunksize=4)
            for set_name, jobs in tip_sets.items():
                results[name][set_name] = pool.map(tip_episode, [(folder, *job) for job in jobs], chunksize=4)
            print(f"  {name} done ({(time.time() - start) / 60:.0f} min)", flush=True)

    columns = list(sets) + list(tip_sets)
    print("\nplaced (95 % interval)          " + "".join(f"{c:>15s}" for c in columns))
    table = {}
    for name in policies:
        table[name] = {c: interval(results[name][c]) for c in columns}
        print(f"{name:32s}" + "".join(f"{100 * p:8.1f} +-{100 * h:4.1f}" for p, h, _ in table[name].values()))
    print("n: " + ", ".join(f"{c} {len(results[next(iter(policies))][c])}" for c in columns))
    out = os.path.join(ROOT, "runs", f"compare_{time.strftime('%Y%m%d-%H%M%S')}.json")
    json.dump({"policies": {k: os.path.relpath(v, ROOT) for k, v in policies.items()},
               "placed": {k: {c: list(v) for c, v in t.items()} for k, t in table.items()},
               "hits": {k: {c: [bool(x) for x in v] for c, v in r.items()} for k, r in results.items()}},
              open(out, "w"), indent=1)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
