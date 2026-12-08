"""Score a demo expert on the same scenes the policies are scored on, and say how each failure happened. Plain script.

    .venv/Scripts/python.exe lift_and_place/expert_eval.py script            # the hand-written timeline (policy-slow's demos)
    .venv/Scripts/python.exe lift_and_place/expert_eval.py replan            # so101/expert.py, re-planned from the live state
    .venv/Scripts/python.exe lift_and_place/expert_eval.py replan --noise 0  # without the demo noise

Why: a behaviour-cloned copy can't beat its expert. policy-slow scores ~70 % on the test scenes and the script it
copies places 72.5 % of its demo scenes, so the expert is the ceiling. This plays an expert exactly the way the demos
are recorded (imitate.demo: PlaceEnv at 60 Hz, actions = target steps / MAX_DELTA, NOISE added to the executed
action, 840 steps at speed 1.0) on the test seeds compare.py uses (10000+), and labels every failure:
  missed grasp     never lifted the vial off the mat
  dropped          lost it during the carry (let go away from the rack)
  missed slot      let go over the rack but more than SLOT_TOL off the slot
  jammed           in the slot's footprint but not deep / not upright at the end
  rack moved       the rack was shoved (RACK_MOVED)
  still holding    the episode ran out with the vial in the jaws
Results: printed (overall, by failure, by scene feature) and written to runs/expert_<kind>_<time>.json.
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from so101 import imitate
from so101.env import MAX_DELTA
from so101.lift import PAN_XY, is_airborne, is_grasped, vial_low_end, vial_pose
from so101.place import RACK_MOVED, RACK_TOP, SLOT_TOL, UPRIGHT_OK, PlaceEnv, slot_xy, touches_robot

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS, SPEED = 840, 1.0          # policy-slow's demos (robust_bc.py)
TEST_SEEDS = 10_000              # compare.py's "test" set


class Watch:
    """Follows one episode step by step and labels how it ended."""

    def __init__(self, env):
        self.env, self.held_ever, self.held_last, self.release, self.was_touching = env, False, -999, None, False
        self.rack_hit = None
        self.grasps = 0                  # separate grasps (held after not holding): > 1 means a retry worked

    def step(self):
        m, d = self.env.model, self.env.data
        held = is_grasped(m, d) and is_airborne(m, d)
        if held:                        # contacts flicker: a new grasp only after 0.5 s without holding
            if self.env.t - self.held_last > 30:
                self.grasps += 1
            self.held_last = self.env.t
        self.held_ever |= held
        touching = touches_robot(m, d)
        if self.held_ever and self.was_touching and not touching and self.release is None:
            pos, axis = vial_pose(m, d)   # the first let-go after a lift: where and how it was let go
            self.release = {"dxy": float(np.linalg.norm(pos[:2] - slot_xy(d, self.env.slot))),
                            "upright": float(axis[2]), "low": float(vial_low_end(m, d)), "t": self.env.t}
        self.was_touching = touching
        moved = float(np.linalg.norm(slot_xy(d, self.env.slot) - self.env.slot0))
        if self.rack_hit is None and moved > 0.003:   # the first shove of the rack: when, and by what
            rack = m.body("rack").id
            pairs = m.geom_bodyid[d.contact.geom[:d.ncon]]
            other = set(pairs[pairs[:, 0] == rack, 1]) | set(pairs[pairs[:, 1] == rack, 0])
            names = sorted({m.body(b).name for b in other} - {"world", "mat", "table"})
            pos, axis = vial_pose(m, d)
            self.rack_hit = {"t": self.env.t, "by": names, "held": bool(held), "vial_up": float(axis[2]),
                             "tip_z": float(d.site_xpos[self.env.tip][2])}

    def label(self, placed):
        m, d, env = self.env.model, self.env.data, self.env
        if placed:
            return "placed"
        if np.linalg.norm(slot_xy(d, env.slot) - env.slot0) >= RACK_MOVED:
            return "rack moved"
        if not self.held_ever:
            return "missed grasp"
        if touches_robot(m, d):
            return "still holding"
        r = self.release
        if r and r["dxy"] > 0.04:
            return "dropped"
        pos, axis = vial_pose(m, d)
        if np.linalg.norm(pos[:2] - slot_xy(d, env.slot)) < SLOT_TOL:
            return "jammed"
        return "missed slot"


def features(env):
    """Where the scene sits: what a failure pocket would be described by."""
    d = env.data
    pos, axis = vial_pose(env.model, d)
    slot = slot_xy(d, env.slot)
    radial = (pos[:2] - PAN_XY) / np.linalg.norm(pos[:2] - PAN_XY)        # from the pan axis out through the vial
    flat = axis[:2] / np.linalg.norm(axis[:2])                          # toward the cap
    cap = np.degrees(np.arctan2(radial[0] * flat[1] - radial[1] * flat[0], radial @ flat))   # 0: cap pointing away
    return {"vial_r": float(np.linalg.norm(pos[:2] - PAN_XY)), "slot_r": float(np.linalg.norm(slot - PAN_XY)),
            "cap_deg": float(cap), "vial_slot": float(np.linalg.norm(pos[:2] - slot)), "slot": int(env.slot)}


def script_actor(env, seed):
    """The demo expert as recorded today: the script's knots from a clean run, played back open-loop."""
    times, targets = imitate.script_timeline(seed, None, env.model.actuator_forcerange)

    def act():
        script_time = (env.t + 1) * imitate.DT * SPEED
        target = np.array([np.interp(script_time, times, targets[:, j]) for j in range(6)])
        return np.clip((target - env.data.ctrl) / MAX_DELTA, -1, 1)
    return act


def replan_actor(env, seed):
    from so101.expert import PlaceExpert
    expert = PlaceExpert(env)
    return expert.act


ACTORS = {"script": script_actor, "replan": replan_actor}


def episode(job):
    """One test scene: (placed, label, features, release, grasps, steps used)."""
    kind, seed, noise = job
    env = PlaceEnv(episode_steps=STEPS)
    env.reset(seed=seed)
    act = ACTORS[kind](env, seed)
    feats = features(env)
    rng = np.random.default_rng(seed)    # imitate.demo's noise stream
    watch = Watch(env)
    placed = False
    for _ in range(STEPS):
        action = act()
        _, _, done, truncated, info = env.step(np.clip(action + noise * rng.standard_normal(6), -1, 1))
        watch.step()
        if done or truncated:
            placed = bool(info["is_success"])
            break
    return {"seed": seed, "placed": placed, "label": watch.label(placed), "grasps": watch.grasps,
            "release": watch.release, "rack_hit": watch.rack_hit, "steps": env.t, **feats}


def summary(rows):
    n = len(rows)
    hits = np.array([r["placed"] for r in rows])
    p = hits.mean()
    print(f"placed {hits.sum()}/{n} = {100 * p:.1f} % (+-{196 * np.sqrt(p * (1 - p) / n):.1f})")
    labels = {}
    for r in rows:
        labels[r["label"]] = labels.get(r["label"], 0) + 1
    print("  " + ", ".join(f"{k} {v}" for k, v in sorted(labels.items(), key=lambda kv: -kv[1])))
    retried = [r for r in rows if r["grasps"] > 1]
    if retried:
        print(f"  {len(retried)} episodes grasped more than once ({sum(r['placed'] for r in retried)} of them placed)")
    for name, edges in (("vial_r", [0, .14, .18, .22, .26]), ("slot_r", [.22, .25, .28, .31]),
                        ("cap_deg", [-180, -135, -45, 45, 135, 180]), ("vial_slot", [0, .08, .12, .18, .4])):
        values = np.array([r[name] for r in rows])
        cells = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            inside = (values >= lo) & (values < hi)
            if name == "cap_deg" and lo == -180:         # |cap| > 135: one bin, cap toward the robot
                inside = np.abs(values) >= 135
            elif name == "cap_deg" and hi == 180:
                continue
            if inside.any():
                cells.append(f"{lo:g}..{hi:g}: {100 * hits[inside].mean():.0f} % of {inside.sum()}")
        print(f"  by {name:9s} " + " | ".join(cells))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kind", choices=list(ACTORS))
    parser.add_argument("--n", type=int, default=400)
    parser.add_argument("--first", type=int, default=TEST_SEEDS)
    parser.add_argument("--noise", type=float, default=imitate.NOISE, help="executed-action noise (demos: 0.1)")
    parser.add_argument("--workers", type=int, default=os.cpu_count() - 2)
    args = parser.parse_args()
    start = time.time()
    with Pool(args.workers) as pool:
        rows = pool.map(episode, [(args.kind, args.first + i, args.noise) for i in range(args.n)], chunksize=2)
    print(f"{args.kind}, noise {args.noise}, seeds {args.first}..{args.first + args.n - 1} "
          f"({(time.time() - start) / 60:.1f} min)")
    summary(rows)
    out = os.path.join(HERE, "runs", f"expert_{args.kind}_n{args.noise:g}_{time.strftime('%Y%m%d-%H%M%S')}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(rows, open(out, "w"), indent=0)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
