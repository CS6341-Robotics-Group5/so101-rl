"""policy-cont: policy-slow's recipe, recorded the way --continuous runs on the real arm. Plain script, opt-in.

    caffeinate -i uv run python cont_bc.py collect --demos 8000        # -> demos/place_cont.npz
    caffeinate -i uv run python robust_bc.py train --demos-file demos/place_cont.npz --seed 1 --episodes 0
    uv run python cont_bc.py eval policy-slow policy-cont --episodes 100   # sim, tip error, with / without the fix

Why (2026-11-30): with --continuous, policy-slow got 1 grasp in 5 and circled. Its tip input changed mid-run (the
wall camera's correction, TipFix) and it had never seen that: in its demos the tip input always matched the joints,
and the script always knew where it was. Here each demo runs on PlaceSimArm with a randomized servo tip error (the
fit in tip_error.json, scaled, plus a random part), the tip input is the servos' tip plus a sim TipFix (reads only
when the arm is still, like WallTip), and the script is fooled the same way: it aims with the servos' tip plus the
fix so far, so it starts off, then corrects when a reading arrives. The copy learns "close the gap the corrected tip
shows", which is what it must do on the real arm. A 0.6 s hover 4.5 cm above the grasp gives the camera a still look.

Sim, 40 scenes each (2026-12-02): the fooled script places 40 % (no look 33 %, hover 5.5 cm 40 %, a perfect fix 60 %;
the run_place path at real.SPEED 0.8 alone costs grasps). Only placed demos are kept: --demos 8000 -> ~3000.

Nothing else changes: robust_bc.py, imitate.py and failure_loop/ record exactly the demos they did. The demos go
through real_place.run_place itself (the deployment code path: tracker, guard, finite-difference speeds).
"""
import argparse
import os
from multiprocessing import Pool

import numpy as np

import real_place as rp
from so101.imitate import DEMO_SEEDS, NOISE, script_timeline
from tracked_place import VAL_SEEDS

real = rp.real
HERE = os.path.dirname(os.path.abspath(__file__))
HOVER_KNOT = 22      # scripted_hover's knots: 0 start, 1 jaw open, 2-21 glide to 5.5 cm up, 22: 4.5 cm (the real check's height)
HOVER_PAUSE = 0.6    # s held at that hover: the stop-and-look check's moment, now inside the demo
READ_NOISE = 0.004   # m per axis: the wrist board's reading (stop-and-look checks: ~0.5 cm)
CHUNK = 500          # scenes per saved chunk (collect)
SEEN = 0.5           # chance a still frame gives a reading (board hidden / blurred / misread)


def tip_error(rng):
    """A random servo tip error around the measured one: (a, b, z_range) for PlaceSimArm. Scaled 0-1.3x plus up to
    ~1 cm of its own, so the copy can't learn one fixed offset from the joints and must read the tip input."""
    a, b, z_range = rp.load_tip_error()
    scale = rng.uniform(0, 1.3)
    return scale * a + rng.normal(0, 0.007, 3), scale * b, z_range


class Arm(rp.PlaceSimArm):
    """PlaceSimArm that remembers its last target (run_place's `target`, in the servos' angles) for the script."""
    target = None                           # set by the first write; run_place starts from arm.read() otherwise

    def _belief_offset(self):
        """PlaceSimArm's, solved from zero every step (6 Gauss-Newton steps). Warm-started from the last step's answer
        it can jump to a far solution during fast moves (2026-12-03: pan 0.5 / elbow -0.7 rad off for a 3 cm error,
        then the self-collision guard refused every move)."""
        self.dq = np.zeros(6)
        super()._belief_offset()
        return super()._belief_offset()

    def write(self, target):
        self.target = np.array(target, float)
        super().write(target)


class Look:
    """run_place's wall_tip (and its .fix) in sim: TipFix's update, fed the true tip only on still frames (WallTip's
    rule) at the camera's ~30 fps, some missed, with noise. ponytail: no frame delay, as reads are on still frames."""
    def __init__(self, arm, rng):
        self.arm, self.rng, self.readings, self.step = arm, rng, [], 0
        self.fix, self.offset, self.reads = self, np.zeros(3), 0

    def __call__(self, fk_tip):
        """fk_tip: the servos' tip this step (run_place appended this step's joints to .readings first)."""
        self.step += 1
        q = [r[1] for r in self.readings]
        still = len(q) > 6 and np.abs(q[-1][:5] - q[-7][:5]).max() < rp.WallTip.STILL   # 6 steps = 0.1 s
        if still and self.step % 2 == 0 and self.rng.random() < SEEN:
            seen = self.arm.kin(self.arm.d.qpos[self.arm.env.qadr])[0] + self.rng.normal(0, READ_NOISE, 3)
            if np.linalg.norm(seen - fk_tip) <= rp.CHECK_MAX:             # TipFix.see's misreading rule
                gap = seen - fk_tip
                self.offset = gap if not self.reads else self.offset + rp.TipFix.SMOOTH * (gap - self.offset)
                self.reads += 1
        return fk_tip + self.offset


class Expert:
    """The script as a run_place policy, fooled like the arm: it steers so that the servos' tip plus the fix so far
    follows the script's tip. Records (obs, clean action); returns the action with NOISE, as imitate.demo does."""
    def __init__(self, seed, arm, look, rng):
        times, targets = script_timeline(seed, None, arm.m.actuator_forcerange)
        times = np.r_[times[:HOVER_KNOT + 1], times[HOVER_KNOT:] + HOVER_PAUSE]   # hold the hover knot
        self.times, self.targets = times, np.r_[targets[:HOVER_KNOT + 1], targets[HOVER_KNOT:]]
        self.arm, self.look, self.rng, self.corr = arm, look, rng, np.zeros(6)
        self.obs, self.actions = [], []

    def aim(self, want, est):
        """Joint change c (pan, lift, elbow) with fk(want + c) + est = fk(want): 3 Gauss-Newton steps."""
        kin, goal = self.arm.kin, self.arm.kin(want)[0] - est
        for _ in range(3):
            here = kin(want + self.corr)[0]
            J = np.column_stack([(kin(want + self.corr + 1e-4 * np.eye(6)[j])[0] - here) / 1e-4 for j in range(3)])
            self.corr[:3] += np.linalg.lstsq(J, goal - here, rcond=None)[0]
        return want + self.corr

    def __call__(self, obs):
        step = round(obs[-1] * rp.STEPS)               # the clock input is step / STEPS
        t = (step + 1) * real.DT
        want = np.array([np.interp(t, self.times, self.targets[:, j]) for j in range(6)])
        if self.arm.target is None:                    # no write yet (PARK -> HOME moved nothing): as run_place
            self.arm.target = self.arm.read().copy()
        action = np.clip((self.aim(want, self.look.offset) - self.arm.target) / real.MAX_DELTA, -1, 1)
        self.obs.append(obs)
        self.actions.append(action)
        return np.clip(action + NOISE * self.rng.standard_normal(6), -1, 1)


def stop_and_look(arm, policy, seed, vial, top, rng):
    """--gripper-check in sim, as real_place.check_episode: a preview run on a perfect arm gives the two hover poses
    (4.5 cm above the grasp, 2.5 cm above the release); at each, the camera's tip (true tip + board noise) against
    the servos' tip moves the vial / slot target (real_place.corrected) and sets the tip height correction.
    ponytail: the camera sees vial and slot exactly; the real check also carries the camera's error at the vial."""
    preview = rp.PlaceSimArm(seed)
    real.start_at(preview, arm.read())
    real.swing(preview, [*real.HOME[:5], 0.0])
    plan = rp.run_place(preview, policy, vial, top, real.MAX_DELTA, False)
    hovers, (pos, axis), dz = rp.hover_poses(plan, top), vial, np.zeros(2)
    for k, (name, target) in enumerate((("grasp", pos), ("release", top))):
        if hovers[name] is None:
            continue
        real.swing(arm, [*real.HOME[:5], rp.CHECK_JAW])
        real.swing(arm, np.r_[hovers[name][:5], rp.CHECK_JAW])
        seen = arm.kin(arm.d.qpos[arm.env.qadr])[0] + rng.normal(0, READ_NOISE, 3)
        found = rp.corrected(target, (seen, arm.kin(arm.read())[0]), name)
        real.swing(arm, [*real.HOME[:5], arm.read()[5]])
        if found:
            dz[k] = found[1]
            pos, top = (found[0], top) if name == "grasp" else (pos, found[0])
    return (pos, axis), top, dz


def episode(seed, policy=None, live=True, err=None, check=False):
    """One sim episode from PARK -> HOME -> run_place, with a tip error and (live) the sim TipFix, or (check) the
    stop-and-look gripper check.
    policy None: the fooled script, returns (obs, actions) if it placed, else None. Else: placed (bool)."""
    import contextlib
    import io
    rng = np.random.default_rng(seed)
    arm = Arm(seed, tip_error=err if err is not None else tip_error(rng))
    look = Look(arm, rng) if live else None
    slot, vial = arm.env.slot, real.lift.vial_pose(arm.m, arm.d)
    top = np.array([*rp.slot_xy(arm.d, slot), rp.RACK_TOP])
    with contextlib.redirect_stdout(io.StringIO()):
        real.start_at(arm, np.r_[real.PARK[:5], 0.0])
        real.swing(arm, [*real.HOME[:5], 0.0])
        actor = policy or Expert(seed, arm, look or Look(arm, rng), rng)
        aim_vial, aim_top, dz = stop_and_look(arm, policy, seed, vial, top, rng) if check else (vial, top, 0.0)
        rp.run_place(arm, actor, aim_vial, aim_top, real.MAX_DELTA, False, tip_dz=dz, wall_tip=look)
    placed = bool(rp.is_placed(arm.m, arm.d, slot, arm.env.slot0))
    if policy is not None:
        return placed
    return (np.array(actor.obs), np.array(actor.actions)) if placed else None


def demo(seed):
    """episode() for collect: a scene that raises counts as a failed demo, not a dead run (2026-12-03)."""
    try:
        return episode(seed)
    except Exception as error:      # noqa: BLE001
        print(f"  scene {seed}: {type(error).__name__}: {error}", flush=True)
        return None


def collect(args):
    """Record in chunks of CHUNK scenes, each saved as it finishes (2026-12-03: a laptop crash mid-run lost a whole
    unsaved run). A rerun skips the chunks already on disk; the last step joins them into args.out."""
    parts = os.path.splitext(args.out)[0] + "_parts"
    os.makedirs(parts, exist_ok=True)
    with Pool(args.workers) as pool:
        for start in range(0, args.demos, CHUNK):
            path = os.path.join(parts, f"{start:06d}.npz")
            if os.path.exists(path):
                continue
            seeds = [DEMO_SEEDS + i for i in range(start, min(start + CHUNK, args.demos))]
            demos = [d for d in pool.map(demo, seeds, chunksize=4) if d]
            obs, actions = (np.concatenate(x).astype(np.float32) for x in zip(*demos))
            np.savez_compressed(path, obs=obs, actions=actions, episodes=len(demos), tried=len(seeds))
            print(f"scenes {start}-{start + len(seeds)}: {len(demos)} placed -> {path}", flush=True)
    chunks = [np.load(os.path.join(parts, f)) for f in sorted(os.listdir(parts))]
    obs, actions = (np.concatenate([c[k] for c in chunks]) for k in ("obs", "actions"))
    episodes, tried = (sum(int(c[k]) for c in chunks) for k in ("episodes", "tried"))
    # ponytail: returns only train the critic, which BC never uses (robust_bc.copy: no RL after the copy)
    np.savez_compressed(args.out, obs=obs, actions=actions, returns=np.zeros(len(obs), np.float32),
                        episodes=episodes, tried=tried)
    print(f"{episodes}/{tried} demos, {len(obs)} steps -> {args.out}")


_policies = {}


def scored(job):
    folder, seed, mode = job
    if folder not in _policies:
        _policies[folder] = rp.load_policy(folder)
    return episode(seed, _policies[folder], mode == "live fix", err=rp.load_tip_error(),   # the measured error
                   check=mode == "stop-and-look")


def evaluate(args):
    for folder in args.folders:
        for mode in args.modes:
            with Pool(args.workers) as pool:
                hits = pool.map(scored, [(folder, VAL_SEEDS + i, mode) for i in range(args.episodes)])
            print(f"{folder:28s} tip error, {mode:14s}: placed "
                  f"{100 * np.mean(hits):.1f} % ({args.episodes} scenes)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cmd", choices=["collect", "eval"])
    parser.add_argument("folders", nargs="*", help="eval: policy folders")
    parser.add_argument("--demos", type=int, default=5000)
    parser.add_argument("--modes", nargs="+", default=["no check", "live fix", "stop-and-look"],
                        help="eval: no check / live fix (--continuous) / stop-and-look (--gripper-check)")
    parser.add_argument("--out", default=os.path.join(HERE, "demos", "place_cont.npz"))
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--workers", type=int, default=os.cpu_count() - 2)
    args = parser.parse_args()
    {"collect": collect, "eval": evaluate}[args.cmd](args)
