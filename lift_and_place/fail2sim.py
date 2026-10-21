"""Failures -> sim scenes around them: the failure-guided half of the Sim2Real2Sim loop. Plain module (not written by a
notebook).

    uv run python fail2sim.py real_runs/20261020-*          # what failed in these runs, and where
    uv run python fail2sim.py --from-sim 400                # log the policy's own sim failures (proposal condition B)

How this fits: real_place.py logs every attempt to trials.csv: the scene as the camera saw it (vial pose, rack pose,
slot) and the outcome (placed, or how it failed, from the jaw readings). Here each failed attempt becomes a sim
scene (PlaceEnv.reset(options={"scene": ...}) rebuilds it exactly), and small random variations around it
(JITTER) give many training scenes like it, in the spirit of Fail2Progress, which generates simulation environments
resembling observed failures. mixture() mixes those with ordinary random scenes so the next policy keeps what it
already does well; loop.py turns the mix into demonstrations and a retrained policy.
"""
import argparse
import csv
import glob
import os
import time
from multiprocessing import Pool

import numpy as np

from so101 import scene
from so101.lift import MAX_R, PAN_XY, lying_quat

HERE = os.path.dirname(os.path.abspath(__file__))
# How far variations stray from a failure: about the camera's error plus a little more, so the new scenes cover
# "near this failure" rather than one exact pose.
JITTER = {"vial": 0.01, "vial_yaw": np.radians(10), "rack": 0.005, "rack_yaw": np.radians(2)}
SIM_FAIL_SEEDS = 500_000               # scenes for --from-sim (not training, test, validation or demo scenes)


def read_trials(paths):
    """Rows of trials.csv files (paths: run folders or csv files), with numbers parsed."""
    rows = []
    for p in paths:
        f = os.path.join(p, "trials.csv") if os.path.isdir(p) else p
        with open(f) as fh:
            for r in csv.DictReader(fh):
                if "rack_fwd_cm" not in r:          # logs from before the rack was detected can't be rebuilt
                    continue
                rows.append({**r, "run": os.path.basename(os.path.dirname(f)), "success": int(r["success"]),
                             **{k: float(r[k]) for k in ("vial_fwd_cm", "vial_left_cm", "cap_deg", "rack_fwd_cm",
                                                         "rack_left_cm", "rack_deg")}, "slot": int(r["slot"])})
    return rows


def to_scene(row):
    """A logged attempt -> PlaceEnv scene dict (cm and degrees from the base axis -> metres and radians, sim frame)."""
    return {"vial_pos": np.array([row["vial_fwd_cm"] / 100 + PAN_XY[0], row["vial_left_cm"] / 100 + PAN_XY[1],
                                  scene.MAT_TOP + 0.02]),
            "vial_yaw": np.radians(row["cap_deg"]),
            "rack_pos": np.array([row["rack_fwd_cm"] / 100 + PAN_XY[0], row["rack_left_cm"] / 100 + PAN_XY[1]]),
            "rack_yaw": np.radians(row["rack_deg"]), "slot": row["slot"]}


def env_scene(s):
    """What PlaceEnv.reset wants: the vial's yaw as a quaternion."""
    return {"vial_pos": s["vial_pos"], "vial_quat": lying_quat(s["vial_yaw"]), "rack_pos": s["rack_pos"],
            "rack_yaw": s["rack_yaw"], "slot": s["slot"]}


def valid(s):
    """Reachable vial, both on the mat, the vial at least 1 cm clear of the rack (as sample_place requires)."""
    xy, a = s["vial_pos"][:2], np.array([np.cos(s["vial_yaw"]), np.sin(s["vial_yaw"])])
    lo, hi = np.array(scene.MAT_CENTER) - scene.MAT_HALF, np.array(scene.MAT_CENTER) + scene.MAT_HALF
    if np.linalg.norm(xy - PAN_XY) > MAX_R or np.any(xy < lo + 0.02) or np.any(xy > hi - 0.02):
        return False
    corner = s["rack_pos"]
    if np.any(corner < lo) or np.any(corner + 0.12 > hi):
        return False
    pts = xy + np.outer(np.linspace(-0.067, 0.067, 5), a)          # along the lying vial
    gap = np.maximum(np.maximum(corner - pts, pts - (corner + 0.12)), 0)
    return bool(np.linalg.norm(gap, axis=1).min() >= 0.01)


def around(s, rng, tries=50):
    """A random variation of scene s within JITTER (a valid one; s itself if none is found)."""
    for _ in range(tries):
        v = {"vial_pos": s["vial_pos"] + [*rng.normal(0, JITTER["vial"], 2), 0],
             "vial_yaw": s["vial_yaw"] + rng.normal(0, JITTER["vial_yaw"]),
             "rack_pos": s["rack_pos"] + rng.normal(0, JITTER["rack"], 2),
             "rack_yaw": s["rack_yaw"] + rng.normal(0, JITTER["rack_yaw"]), "slot": s["slot"]}
        if valid(v):
            return v
    return s


def mixture(failures, n, frac, seed=0):
    """n scenes for the next round: a fraction frac are variations of the failures (cycling through them), the rest
    None (= an ordinary random scene). Returned as PlaceEnv scene dicts, shuffled."""
    rng = np.random.default_rng(seed)
    k = int(round(frac * n)) if failures else 0
    scenes = [env_scene(around(failures[i % len(failures)], rng)) for i in range(k)] + [None] * (n - k)
    rng.shuffle(scenes)
    return scenes


def sim_trials(n, folder="policy", out=None):
    """Proposal condition B: run the policy n times in the real-arm view (tracked_place.TrackedPlaceEnv) and log the
    attempts in real_place.py's trials.csv format, so the same loop can learn from sim failures instead of real ones."""
    from tracked_place import run_episode
    out = out or os.path.join(HERE, "real_runs", time.strftime("%Y%m%d-%H%M%S") + "-simfail")
    os.makedirs(out, exist_ok=True)
    on = dict(quant=True, detect=True, track=True, rack=True)
    with Pool(8) as p:
        res = p.starmap(run_episode, [(on, SIM_FAIL_SEEDS + i, folder) for i in range(n)])
    with open(os.path.join(out, "trials.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["episode", "slot", "vial_fwd_cm", "vial_left_cm", "cap_deg", "rack_fwd_cm", "rack_left_cm",
                    "rack_deg", "cap_to_slot_cm", "label", "success", "note"])
        for i, (ok, _, lab, s) in enumerate(res):
            f, l = 100 * (s["vial_pos"][:2] - PAN_XY)
            rf, rl = 100 * (s["rack_pos"] - PAN_XY)
            w.writerow([i, s["slot"], f"{f:.1f}", f"{l:.1f}", f"{np.degrees(s['vial_yaw']):.0f}", f"{rf:.1f}",
                        f"{rl:.1f}", f"{np.degrees(s['rack_yaw']):.1f}", "nan", lab, int(ok), "sim"])
    return out


def summary(rows):
    """Counts by outcome, and where the failures were."""
    fails = [r for r in rows if not r["success"]]
    labels = {}
    for r in rows:
        labels[r["label"]] = labels.get(r["label"], 0) + 1
    print(f"{len(rows)} attempts, {len(rows) - len(fails)} placed. Outcomes: {labels}")
    for r in fails[:20]:
        print(f"  {r['run']} ep {r['episode']}: {r['label']:13s} vial {r['vial_fwd_cm']:.1f} fwd {r['vial_left_cm']:.1f} "
              f"left, cap {r['cap_deg']:.0f} deg; rack {r['rack_fwd_cm']:.1f}/{r['rack_left_cm']:.1f}; slot {r['slot']}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*", help="run folders or trials.csv files (globs are fine)")
    p.add_argument("--from-sim", type=int, help="log this many sim attempts of --policy first (condition B)")
    p.add_argument("--policy", default="policy")
    a = p.parse_args()
    runs = [x for r in a.runs for x in glob.glob(r)]
    if a.from_sim:
        runs.append(sim_trials(a.from_sim, a.policy))
        print(f"sim attempts logged to {runs[-1]}")
    summary(read_trials(runs))
