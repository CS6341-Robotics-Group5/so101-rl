"""Train with the arm's tip error, seen through the gripper check: does it help where the sim arm is wrong? Plain script.

    cd lift_and_place
    uv run python failure_loop/tip_train.py collect --kind tip     # extra demos through a randomized tip error (T)
    uv run python failure_loop/tip_train.py collect --kind exact   # same view, no tip error: the matched control (T0)
    uv run python failure_loop/tip_train.py eval --policies policy-slow policy-C-r2 runs/robustbc_...

Why (2026-12-02): with the real arm's measured tip error (tip_error.json) every policy places 16-31 % in sim. The 11-15
attempt (demos recorded through randomized arms) gave no gain: the policy saw nothing that showed it the error. On the
real arm --gripper-check does show it: the wall camera measures the jaw tip above the grasp and above the release and
moves the vial / slot the policy is told into the arm's own (believed) frame, plus a tip-height fix (tip_dz). So:
- TipCheckEnv: the real-arm view (TrackedPlaceEnv) on an arm whose servos report angles with a tip error (as
  real_place.PlaceSimArm, randomized per episode around tip_error.json), and the vial / slot / tip height corrected the
  way real_place.check_episode corrects them, from a simulated check (with camera noise). The script that is copied
  acts on the true state, so the demos show what to do given what the policy will see.
- collect: base demos (demos/place_slow.npz) + --extra scenes recorded through TipCheckEnv (kind "tip") or through
  the same env with no tip error (kind "exact": separates the view from the error), then robust_bc.copy.
- eval: every policy through real_place.run_place on PlaceSimArm (as compare.py's tip sets), same test scenes:
    exact        no tip error, nothing corrected
    tip          the measured tip error, nothing corrected (compare.py's tip_test, at --speed 1.0)
    tip_check    the measured tip error, the simulated gripper check's corrections
    tip_1202     a tip error whose check reading at the grasp is the 2026-12-02 one (+1.0 fwd, -2.9 left cm), checked
  Printed, and written to runs/tip_eval_<time>.json.
Not modelled: the check failing to read a board (then the real run falls back to hand corrections), the servos' lag.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # lift_and_place/
sys.path.insert(0, ROOT)
import real_place as rp                                               # noqa: E402  (also puts lift/ on the path)
from real_place import CHECK_FLOOR, TIP_DZ_HEIGHTS, real              # noqa: E402
from robust_bc import SPEED, STEPS, copy                              # noqa: E402
from so101 import imitate, scene                                      # noqa: E402
from so101.env import SUBSTEPS                                        # noqa: E402
from so101.place import GRIP_ALONG, OBS, RACK_TOP, SLOT_FLOOR, RELEASE_UP, PlaceEnv   # noqa: E402
from tracked_place import TICK, TrackedPlaceEnv                       # noqa: E402

TEST_SEEDS = 10_000
EXTRA_SEEDS = 600_000                  # extra demo scenes: none of the loop's (700_000+) or the base's (100_000+)
# the release check's tip height (true, m): 2.5 cm above where the script lets go (above tip_error.json's range anyway)
RELEASE_Z = SLOT_FLOOR + RELEASE_UP + scene.VIAL_L / 2 + GRIP_ALONG + 0.025
# per-episode randomization around tip_error.json (fitted from 7 touches on 2026-11-25, before the 12-01 jaw change,
# and the 12-02 checks read +1 / -2.9 cm where the fit says +0.4 / -0.7: so wide)
A_STD = np.array([0.015, 0.015, 0.007])   # m, the error's offset
B_SCALE = (0.6, 1.4)                      # its slope over height, times this
P_EXACT = 0.2                             # share of episodes with no tip error at all
CHECK_NOISE = 0.003                       # m per axis: the check's own camera error


def offset(tip_error, z):
    """Believed - true tip (m, 3) at true tip height z: tip_error.json's model, as PlaceSimArm."""
    a, b, z_range = tip_error
    return np.asarray(a) + np.asarray(b) * np.clip(z, *z_range)


def check_shifts(tip_error, rng=None, noise=0.0):
    """What --gripper-check tells the policy on an arm with this tip error (None: an exact arm, no check needed):
    (vial shift xy, slot shift xy, tip_dz (mat, rack)) in m. As real_place.corrected: the target moves by believed -
    seen tip, measured above the grasp (CHECK_FLOOR) and above the release; tip_dz = seen - believed height."""
    if tip_error is None:
        return np.zeros(2), np.zeros(2), np.zeros(2)
    jitter = (lambda: rng.normal(0, noise, 3)) if rng is not None and noise else (lambda: np.zeros(3))
    grasp, release = offset(tip_error, CHECK_FLOOR) + jitter(), offset(tip_error, RELEASE_Z) + jitter()
    return grasp[:2], release[:2], -np.array([grasp[2], release[2]])


def error_1202(tip_error):
    """tip_error.json's slope, its offset moved so the grasp check reads what it read on 2026-12-02 (+1.0 fwd, -2.9
    left cm: the aim moved by that much; height as the fit)."""
    a, b, z_range = tip_error
    at_check = np.array([0.010, -0.029, offset(tip_error, CHECK_FLOOR)[2]])
    return at_check - np.asarray(b) * np.clip(CHECK_FLOOR, *z_range), np.asarray(b), z_range


def random_error(rng, tip_error):
    """One episode's tip error around the fitted one (None: exact arm)."""
    if rng.random() < P_EXACT:
        return None
    a, b, z_range = tip_error
    return np.asarray(a) + rng.normal(0, A_STD), np.asarray(b) * rng.uniform(*B_SCALE), z_range


class TipCheckEnv(TrackedPlaceEnv):
    """The real-arm view of an arm with a tip error, after the gripper check. kind "tip": a random tip error per
    episode (random_error); "exact": none (the same view and noise otherwise). The physics, the reward and the
    success test are the true ones; the joints the policy sees are the servos' believed angles (true + dq, the
    offset whose tip is the believed tip, as PlaceSimArm), the tip is their forward kinematics plus the check's tip_dz,
    and the vial / slot are shifted by the check's corrections."""

    def __init__(self, kind="tip", tip_error=None, **kw):
        self.kind, self.fitted = kind, tip_error if tip_error is not None else rp.load_tip_error()
        self.kin, self.error, self.dq, self.dz = real.Kin(), None, np.zeros(6), np.zeros(2)
        super().__init__(**kw)

    def reset(self, seed=None, options=None):
        # its own generator: the scene, detection noise and demo noise stay those of the plain env for this seed
        rng = np.random.default_rng(None if seed is None else 7 * seed + 3)
        self.error = random_error(rng, self.fitted) if self.kind == "tip" else None
        self.dq, self.warm = np.zeros(6), False
        vial_shift, slot_shift, self.dz = check_shifts(self.error, rng, CHECK_NOISE)
        super().reset(seed=seed, options=options)
        self.tracker.pos[:2] += vial_shift
        self.slot_seen = self.slot_seen + slot_shift
        self.q_prev = self._q()
        return self._obs(), {}

    def _q(self):
        """Believed joint angles, 12-bit."""
        q = self.data.qpos[self.qadr].copy()
        if self.error is not None:
            if not self.warm:              # as in eval, where the arm starts at PARK: from HOME's folded pose (nearly
                self.warm = True           # singular for these 3 joints) a cold solve diverges
                for f in np.linspace(0, 1, 30):
                    self._solve(real.PARK + f * (q - real.PARK))
            self._solve(q)
            q = q + self.dq
        return np.round(q / TICK) * TICK

    def _solve(self, q):
        """As PlaceSimArm._belief_offset: dq on pan, lift, elbow putting the tip of q + dq at the believed tip. Damped
        steps from the last step's dq; if that ends more than 2 mm off (it wandered off through a nearly singular
        pose), again from dq = 0, keeping the closer one. Near full reach (arm almost straight) no dq on these joints
        reaches the believed tip: ~9 % of steps below 6 cm end 0.3-3 cm off, as PlaceSimArm's would."""
        tip = self.kin(q)[0]
        goal = tip + offset(self.error, tip[2])

        def run(dq, iters):
            for _ in range(iters):
                here = self.kin(q + dq)[0]
                miss = goal - here
                if np.linalg.norm(miss) < 2e-4:
                    break
                J = np.column_stack([(self.kin(q + dq + 1e-4 * np.eye(6)[j])[0] - here) / 1e-4 for j in range(3)])
                dq[:3] += np.clip(J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(3), miss), -0.1, 0.1)
            return dq, np.linalg.norm(goal - self.kin(q + dq)[0])

        dq, miss = run(self.dq.copy(), 8)
        if miss > 0.002:
            fresh, fresh_miss = run(np.zeros(6), 40)
            if fresh_miss < miss:
                dq = fresh
        self.dq = dq

    def _obs(self):
        if self.tracker is None:           # inside PlaceEnv.reset
            return PlaceEnv._obs(self)
        q = self._q()
        tip, rotation = self.kin(q)
        tip = tip + [0, 0, np.interp(tip[2], TIP_DZ_HEIGHTS, self.dz)]   # as run_place's tip_dz
        pos, axis = self.tracker.update(q, self.q_prev, self.data.ctrl, tip, rotation)
        joint_vel = (q - self.q_prev) / (SUBSTEPS / 240)
        self.q_prev = q
        return OBS(q, joint_vel, tip, pos, axis, self.prev_action, np.array([*self.slot_seen, RACK_TOP]),
                   self.t / self.episode_steps)


def record(job):
    seed, kind = job
    return imitate.demo(seed, env=TipCheckEnv(kind, episode_steps=STEPS), speed=SPEED)


def collect(args):
    with Pool(args.workers) as pool:
        demos = [d for d in pool.map(record, [(EXTRA_SEEDS + i, args.kind) for i in range(args.extra)], chunksize=4)
                 if d]
    new = {key: np.concatenate(x).astype(np.float32) for key, x in zip(("obs", "actions", "returns"), zip(*demos))}
    base = dict(np.load(os.path.join(ROOT, args.base)))
    merged = {key: np.concatenate([base[key], new[key]]) for key in ("obs", "actions", "returns")}
    merged.update(episodes=int(base["episodes"]) + len(demos), tried=int(base["tried"]) + args.extra)
    out = os.path.join(ROOT, "demos", f"tiptrain_{time.strftime('%Y%m%d-%H%M%S')}-{args.kind}{args.extra}.npz")
    np.savez_compressed(out, **merged)
    print(f"{args.kind}: {len(demos)}/{args.extra} extra demos kept, total {merged['episodes']} -> {out}", flush=True)
    for seed in args.seeds:
        copy(out, seed)


SETS = ("exact", "tip", "tip_check", "tip_1202")


def eval_episode(job):
    """One test scene through run_place on PlaceSimArm: placed or not. job = (policy folder, seed, set name)."""
    import contextlib
    import io
    folder, seed, name = job
    real.SPEED = 1.0                       # the real runs' --speed since 2026-11-25
    fitted = rp.load_tip_error()
    error = {"exact": None, "tip": fitted, "tip_check": fitted, "tip_1202": error_1202(fitted)}[name]
    arm = real.Audit(rp.PlaceSimArm(seed, None, tip_error=error), "lab_follower", real.MAX_DELTA)
    slot = arm.env.slot
    pos, axis = real.lift.vial_pose(arm.m, arm.d)
    top = np.array([*rp.slot_xy(arm.d, slot), RACK_TOP])
    vial_shift, slot_shift, dz = check_shifts(error if name != "tip" else None,
                                              np.random.default_rng(seed), CHECK_NOISE)
    if folder not in eval_episode.policies:
        eval_episode.policies[folder] = rp.load_policy(folder)
    with contextlib.redirect_stdout(io.StringIO()):
        real.start_at(arm, np.r_[real.PARK[:5], 0.0])
        real.swing(arm, [*real.HOME[:5], 0.0])
        rp.run_place(arm, eval_episode.policies[folder], (pos + np.r_[vial_shift, 0], axis),
                     top + np.r_[slot_shift, 0], real.MAX_DELTA, False, dz)
    return bool(rp.is_placed(arm.m, arm.d, slot, arm.env.slot0))


eval_episode.policies = {}


def evaluate(args):
    policies = {os.path.basename(p.rstrip("/\\")): os.path.join(ROOT, p) for p in args.policies}
    results, start = {}, time.time()
    with Pool(args.workers) as pool:
        for name, folder in policies.items():
            results[name] = {s: pool.map(eval_episode, [(folder, TEST_SEEDS + i, s) for i in range(args.n)],
                                         chunksize=4) for s in args.sets}
            print(f"  {name} done ({(time.time() - start) / 60:.0f} min)", flush=True)
    print("\nplaced % (95 % interval), " + f"{args.n} test scenes each")
    print(f"{'':58s}" + "".join(f"{s:>14s}" for s in args.sets))
    table = {}
    for name in policies:
        table[name] = {}
        for s in args.sets:
            p = float(np.mean(results[name][s]))
            table[name][s] = (p, 1.96 * np.sqrt(p * (1 - p) / args.n))
        print(f"{name[:58]:58s}" + "".join(f"{100 * p:7.1f} +-{100 * h:4.1f}" for p, h in table[name].values()))
    out = os.path.join(ROOT, "runs", f"tip_eval_{time.strftime('%Y%m%d-%H%M%S')}.json")
    json.dump({"policies": {k: os.path.relpath(v, ROOT) for k, v in policies.items()}, "n": args.n,
               "placed": table, "hits": results}, open(out, "w"), indent=1)
    print(f"-> {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cmd", choices=["collect", "eval"])
    parser.add_argument("--kind", choices=["tip", "exact"], default="tip")
    parser.add_argument("--extra", type=int, default=3000, help="collect: extra demo scenes to try")
    parser.add_argument("--base", default="demos/place_slow.npz")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--policies", nargs="+", default=["policy-slow"])
    parser.add_argument("--n", type=int, default=200, help="eval: test scenes per set")
    parser.add_argument("--sets", nargs="+", choices=SETS, default=list(SETS), help="eval: which sets")
    parser.add_argument("--workers", type=int, default=os.cpu_count() - 2)
    args = parser.parse_args()
    {"collect": collect, "eval": evaluate}[args.cmd](args)
