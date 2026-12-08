"""Score the re-planning expert (so101/expert.py, deploy mode) or a policy folder inside the arm's own control loop.

    .venv/Scripts/python.exe lift_and_place/expert_loop_eval.py expert                 # 200 test scenes, 3 arms
    .venv/Scripts/python.exe lift_and_place/expert_loop_eval.py policy-slow            # a policy folder, same scenes
    .venv/Scripts/python.exe lift_and_place/expert_loop_eval.py expert --arms exact --n 400
    .venv/Scripts/python.exe lift_and_place/expert_loop_eval.py expert --real --arms tip_check  # = compare's tip_real_check

Why (2026-12-06): copies of the expert built in PlaceEnv placed 12 % inside real_place.run_place (policy-slow 65 %):
the loop allows one grasp, ends the run at the first release, holds the arm at its self-collision guard, and gives
the policy the tracker's vial estimate rather than the vial. An expert worth copying must work here first.

Each episode is compare.py's tip_episode: real_place.run_place on PlaceSimArm (MuJoCo servos, 5 physics substeps per
loop step as real.SPEED = 0.8), started from PARK -> HOME. Arms:
  exact      no tip error, no check
  tip        the real arm's measured tip error (tip_error.json)
  tip_check  the tip error and the gripper check (sim preview on an exact arm, stop above grasp and release)
The expert reads only the loop's observation plus the targets the loop last sent (and the rack's pose at the start).
Prints placed % and why the failed runs stopped (run_place's STOP reason, tracked_place.label) per arm.
"""
import argparse
import collections
import contextlib
import io
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "failure_loop"))

TEST_SEEDS = 10_000


class Tap:
    """An arm that remembers the last joint targets written to it (the control loop's own targets)."""

    def __init__(self, arm):
        self.arm, self.last = arm, None

    def write(self, target):
        self.last = np.array(target, dtype=float)
        self.arm.write(target)

    def __getattr__(self, name):
        return getattr(self.arm, name)


def expert_policy(arm, noise=0.0, rng=None, record=None):
    """policy(obs) for run_place: the deploy-mode expert on this arm. noise: added to the executed action (demos);
    record: a list that gets (obs, clean action) per step."""
    import real_place as rp
    from so101.expert import PlaceExpert
    expert = PlaceExpert(arm.env, deploy=True, guard=rp.Guard())

    def policy(obs):
        action = expert.act(obs, arm.last)
        if record is not None:
            record.append((np.array(obs, dtype=np.float32), action.astype(np.float32)))
        if noise:
            return np.clip(action + noise * rng.standard_normal(6), -1, 1)
        return action
    policy.expert = expert
    return policy


def real_scenes():
    """The logged real scenes (every completed real attempt) as compare.py's tip_real set: [(seed, scene)]."""
    import glob
    import fail2sim
    runs = [p for p in glob.glob(os.path.join(fail2sim.ROOT, "real_runs", "*"))
            if os.path.basename(p)[:15].replace("-", "").isdigit() and len(os.path.basename(p)) == 15]
    return [(20_000 + int(r["episode"]), fail2sim.env_scene(fail2sim.to_scene(r))) for r in fail2sim.read_trials(runs)]


def fresh_arm(seed, scene, tip_error):
    import real_place as rp
    real = rp.real
    arm = Tap(real.Audit(rp.PlaceSimArm(seed, scene, tip_error=tip_error), "lab_follower", real.MAX_DELTA))
    real.start_at(arm, np.r_[real.PARK[:5], 0.0])
    real.swing(arm, [*real.HOME[:5], 0.0])
    arm.last = arm.read().copy()           # run_place starts from target = the reading
    return arm


def episode(job):
    """(placed, why it stopped, label, steps) for one scene. job = (what, seed, arm kind[, scene])."""
    import real_place as rp
    import tracked_place
    what, seed, kind = job[:3]
    scene = job[3] if len(job) > 3 else None
    real = rp.real
    tip_error = rp.load_tip_error() if kind != "exact" else None
    with contextlib.redirect_stdout(io.StringIO()):
        if what != "expert" and what not in episode.policies:
            episode.policies[what] = rp.load_policy(what)
        make = (lambda a: expert_policy(a)) if what == "expert" else (lambda a: episode.policies[what])
        arm = fresh_arm(seed, scene, tip_error)
        slot, vial = arm.env.slot, real.lift.vial_pose(arm.m, arm.d)
        top = np.array([*rp.slot_xy(arm.d, slot), rp.RACK_TOP])
        tip_dz = 0.0
        if kind == "tip_check":
            from compare import sim_check
            preview = fresh_arm(seed, scene, None)
            plan = rp.run_place(preview, make(preview), vial, top, real.MAX_DELTA, False)
            vial, top, tip_dz = sim_check(arm, plan, vial, top, np.random.default_rng(seed))
            arm.last = arm.read().copy()
        log = rp.run_place(arm, make(arm), vial, top, real.MAX_DELTA, False, tip_dz)
    placed = bool(rp.is_placed(arm.m, arm.d, slot, arm.env.slot0))
    why = rp.STOP["reason"].split(":")[0] if rp.STOP["reason"] else "clock ran out"
    log = {k: np.array(log[k]) for k in ("q", "target")}
    label = tracked_place.label(log, placed) if len(log["q"]) else "no steps"
    return placed, why, label, len(log["q"])


episode.policies = {}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", help="'expert', or a policy folder (relative to lift_and_place/)")
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--first", type=int, default=TEST_SEEDS)
    parser.add_argument("--arms", nargs="+", default=["exact", "tip", "tip_check"])
    parser.add_argument("--workers", type=int, default=os.cpu_count() - 2)
    parser.add_argument("--real", action="store_true",
                        help="the logged real scenes (compare.py's tip_real set) instead of --n test scenes")
    args = parser.parse_args()
    what = args.what if args.what == "expert" else os.path.join(HERE, args.what)
    with Pool(args.workers) as pool:
        for kind in args.arms:
            jobs = ([(what, seed, kind, scene) for seed, scene in real_scenes()] if args.real
                    else [(what, args.first + i, kind) for i in range(args.n)])
            rows = pool.map(episode, jobs, chunksize=2)
            p = np.mean([r[0] for r in rows])
            steps = [r[3] for r in rows if r[0]]
            print(f"{args.what} | {kind:9s}: placed {100 * p:.1f} % (+-{196 * np.sqrt(p * (1 - p) / len(rows)):.1f}, "
                  f"n {len(rows)}), median steps placed {int(np.median(steps)) if steps else 0}", flush=True)
            print("   failures by stop:", dict(collections.Counter(r[1] for r in rows if not r[0]).most_common(6)))
            print("   failures by label:", dict(collections.Counter(r[2] for r in rows if not r[0]).most_common(6)),
                  flush=True)


if __name__ == "__main__":
    main()
