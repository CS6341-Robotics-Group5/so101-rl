"""Hold detection on the physical arm, replayed from a real run: ../.venv/bin/python test_tracker.py

2026-11-20 run 165121: the arm gripped and lifted the vial, but the hold never registered (the policy saw the vial
still on the mat, dropped it and climbed). Also: an empty close (jaw stopped at JAW_MIN ~0.03) must not count as held."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "lift"))
import real                                                    # noqa: E402
from tracked_place import REAL_EMPTY, PlaceTracker             # noqa: E402


def replay(q, target, vial):
    kin, tracker = real.Kin(), PlaceTracker(vial[:3], vial[3:], real=True, physical=True)
    prev, tgt, held_at, z = q[0], q[0].copy(), None, []
    for i in range(len(q)):
        tip, rotation = kin(q[i])
        pos, _ = tracker.update(q[i], prev, tgt, tip + [0, 0, 0.01], rotation)   # --tip-dz 1.0, as run
        if tracker.rel is not None and held_at is None:
            held_at = i
        z.append(pos[2])
        prev, tgt = q[i], target[i]
    return held_at, np.array(z), tracker


log = dict(np.load(os.path.join(HERE, "real_runs", "20261120-165121", "ep000_partial.npz")))
log["q"] = log["q"].copy()
log["q"][:, 5] -= 0.152      # that run's jaw read 0 at touching; re-seated on 2026-11-22 it touches at -0.152
held_at, z, _ = replay(log["q"], log["target"], log["vial"][0])
assert held_at is not None and 180 < held_at < 200, held_at      # the jaw stopped on the vial at ~step 185
assert z[380] > z[0] + 0.08, z[380]                               # the vial input rides up with the lift
empty = log["q"].copy()
empty[175:, 5] = np.maximum(np.linspace(0.15, -0.15, len(empty) - 175), real.JAW_MIN)   # jaw closing slowly on nothing
_, _, tracker = replay(empty, log["target"], log["vial"][0])
assert tracker.rel is None                                        # once shut: not holding anything
assert empty[-1, 5] < REAL_EMPTY                                  # and the run's miss check would fire
print(f"ok: real grasp held from step {held_at}; an empty close lets go")
