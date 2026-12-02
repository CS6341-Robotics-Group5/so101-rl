"""Does --late-open (jaws nearly shut until over the vial) cost the policy anything in sim? Run before using it on the arm.

    cd lift_and_place
    uv run python failure_loop/late_open_test.py                 # 200 scenes, off vs 4 / 6 / 8 cm
    uv run python failure_loop/late_open_test.py --n 400 --tip-error

Each scene: real_place.PlaceSimArm (the preview's sim arm) at seed 30000+i, PARK -> HOME, policy-slow through
run_place, as the preview runs it; placed = is_placed with no audit flag. Also reports how close the open moving jaw
comes to the rack before the grasp (the 2026-12-02 failure: an open jaw caught the rack): the smallest distance from
the moving jaw's geoms to the rack's while the jaw is open, before it closes on the vial.
"""
import argparse
import contextlib
import io
import os
import sys
from multiprocessing import Pool

import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import real_place as rp                                              # noqa: E402

_POLICY = {}


def episode(job):
    seed, late, tip = job
    if "p" not in _POLICY:
        _POLICY["p"] = rp.load_policy(os.path.join(ROOT, "policy-slow"))
    real = rp.real
    sim = rp.PlaceSimArm(seed, tip_error=rp.load_tip_error() if tip else None)
    arm = real.Audit(sim, "lab_follower", real.MAX_DELTA)
    slot, vial = sim.env.slot, real.lift.vial_pose(sim.m, sim.d)
    top = np.array([*rp.slot_xy(sim.d, slot), rp.RACK_TOP])
    m, d = sim.m, sim.d
    jaw_body, rack_body = m.body("moving_jaw_so101_v1").id, m.body("rack").id
    jaw_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == jaw_body]
    rack_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == rack_body]
    closest = [np.inf]
    write = sim.write

    def watched(target):                                  # after every step: open jaw vs rack, before the first close
        write(target)
        if d.qpos[sim.env.qadr][5] > 0.3 and closest[0] is not None:
            for a in jaw_geoms:
                for b in rack_geoms:
                    closest[0] = min(closest[0], mujoco.mj_geomDistance(m, d, a, b, 0.05, None))
        if target[5] < 0 and closest[0] is not None and d.qpos[sim.env.qadr][5] < 0.3:
            closest.append(closest[0])                    # remember the value before the grasp, then stop watching
            closest[0] = None

    sim.write = watched
    with contextlib.redirect_stdout(io.StringIO()):
        real.start_at(arm, np.r_[real.PARK[:5], 0.0])
        real.swing(arm, [*real.HOME[:5], 0.0])
        rp.run_place(arm, _POLICY["p"], vial, top, real.MAX_DELTA, False, late_open=late)
    flags = [k for k, v in arm.bad.items() if v and k != "servo range"]
    placed = bool(rp.is_placed(m, d, slot, sim.env.slot0)) and not flags
    before_grasp = closest[1] if len(closest) > 1 else closest[0]
    return placed, (np.inf if before_grasp is None else before_grasp)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--late", type=float, nargs="+", default=[0.04, 0.06, 0.08], help="late-open heights (m)")
    parser.add_argument("--tip-error", action="store_true", help="the sim arm with the real arm's measured tip error")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    settings = [None] + args.late
    with Pool(args.workers) as pool:
        out = {s: pool.map(episode, [(30_000 + i, s, args.tip_error) for i in range(args.n)], chunksize=2) for s in settings}
    base = np.array([p for p, _ in out[None]])
    print(f"{args.n} scenes, policy-slow, preview sim arm{' + tip error' if args.tip_error else ''}:")
    for s in settings:
        placed = np.array([p for p, _ in out[s]])
        gap = np.array([g for _, g in out[s]])
        both = int(np.sum(placed & base)) if s is not None else int(base.sum())
        print(f"  {'off' if s is None else f'late open at {100 * s:.0f} cm':22s} placed {100 * placed.mean():5.1f} % "
              f"({placed.sum()}/{args.n}; same scenes as off: lost {int(np.sum(base & ~placed))}, gained "
              f"{int(np.sum(~base & placed))}) | open jaw within 1 cm of the rack before the grasp: "
              f"{100 * np.mean(gap < 0.01):.1f} % of scenes")


if __name__ == "__main__":
    main()
