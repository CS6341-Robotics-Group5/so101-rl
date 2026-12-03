"""Failures -> sim scenes around them: the failure-guided half of the Sim2Real2Sim loop.

    cd lift_and_place
    uv run python failure_loop/fail2sim.py real_runs/20261119-*     # what failed in these runs, and where
    uv run python failure_loop/fail2sim.py --from-sim 400           # log policy-slow's own sim failures (condition B)

How this fits: real_place.py logs every attempt to trials.csv: the scene as the camera saw it (vial pose, rack pose,
slot) and the outcome (placed, or how it failed, from the jaw readings). Here each failed attempt becomes a sim
scene (PlaceEnv.reset(options={"scene": ...}) rebuilds it exactly), and small random variations around it
(JITTER) give many training scenes like it, in the spirit of Fail2Progress, which generates simulation environments
resembling observed failures. mixture() mixes those with ordinary random scenes so the next policy keeps what it
already does well; loop.py turns the mix into demonstrations and a retrained policy.

Key ideas for a newcomer:
- A "scene" here is a small dict: where the vial lies (position + yaw), where the rack's corner is (position + yaw),
  and which slot is the target. That is everything needed to rebuild an attempt in the simulator.
- Two frames: trials.csv is in centimetres and degrees measured from the arm's base (forward / left), which is how a
  person reads the table. The sim uses metres and radians from the world origin. PAN_XY (the base's position in the
  sim) converts between them.
- Why vary a failure instead of replaying it exactly: the camera's reading is a few mm off, and one exact pose would
  teach the policy one exact pose. Variations cover the area around it.
- Not every failure belongs here (2026-11-21). read_trials keeps completed attempts only (no short tests, skips or
  guard stops) and triage() sorts each failure by how the sim does on the same scene: a scene the sim also fails is
  a policy weakness; a scene the sim places is a sim-to-real gap, which more training in that same sim can't fix; a
  scene the sim places only sometimes is borderline. failure_loop/relabel.py brings old logs up to the current label
  rule (trials_v2.csv); failure_loop/replay.py adds the sim result (10 nudged replays) to logs that lack it.
"""
import argparse
import csv
import glob
import os
import time
from multiprocessing import Pool

import sys

import numpy as np

from so101 import scene
from so101.lift import MAX_R, PAN_XY, lying_quat

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # lift_and_place/: policies, runs, real_runs
sys.path.insert(0, ROOT)                                             # its scripts: tracked_place, robust_bc
from robust_bc import STEPS                                          # noqa: E402  policy-slow's episode length
# How far variations stray from a failure: about the camera's error plus a little more, so the new scenes cover
# "near this failure" rather than one exact pose. Each value is a standard deviation: metres for positions,
# radians for angles.
JITTER = {"vial": 0.01, "vial_yaw": np.radians(10), "rack": 0.005, "rack_yaw": np.radians(2)}
SIM_FAIL_SEEDS = 500_000               # scenes for --from-sim (not training, test, validation or demo scenes)


SCENE_COLUMNS = ("vial_fwd_cm", "vial_left_cm", "cap_deg", "rack_fwd_cm", "rack_left_cm", "rack_deg")


# Triage by the nudged replays (replay.py's sim_near, "k/N" placed) when a row has them: one replay of a scene is
# close to a coin flip when the scene sits near the policy's edge (2026-11-21: most logged failures placed 3-7 of
# 10). Placed share at or below NEAR_WEAK -> policy weakness, at or above NEAR_GAP -> sim gap, in between -> borderline.
NEAR_WEAK, NEAR_GAP = 0.2, 0.8


def near_share(text):
    """sim_near "k/N" -> k / N, or None when the row has no nudged replays."""
    try:
        placed, runs = (int(part) for part in str(text).split("/"))
    except ValueError:
        return None
    return placed / runs if runs else None


def triage(row):
    """Where a failed attempt belongs (Fail2Progress's split): the sim fails the same scene too -> "policy weakness"
    (more training scenes like it can help: condition C); the sim places it -> "sim gap" (the simulator is wrong
    there, so more of those scenes can't help: fix the sim instead).
    With nudged replays (sim_near, replay.py): 0-2 of 10 placed -> policy weakness, 8-10 of 10 -> sim gap, 3-7 ->
    "borderline" (the scene is on the policy's edge in sim; one replay can't say which). Without them, the single
    preview decides (sim_preview, as real_place.py logs it live). Rows logged from the sim itself (fail2sim
    --from-sim, condition B) are "sim failure"; rows with neither (before 2026-11-21, not replayed) are "unknown"."""
    if row["success"]:
        return "placed"
    if row.get("note") == "sim" or row.get("run_type") == "sim":
        return "sim failure"
    share = near_share(row.get("sim_near", ""))
    if share is not None:
        if share <= NEAR_WEAK + 1e-9:
            return "policy weakness"
        return "sim gap" if share >= NEAR_GAP - 1e-9 else "borderline"
    return {"fails": "policy weakness", "placed": "sim gap"}.get(row.get("sim_preview", ""), "unknown")


def read_trials(paths, include_eval=False):
    """Rows of trials.csv files (paths: run folders or csv files), with numbers parsed and a "triage" field. In a run
    folder, trials_v2.csv (failure_loop/relabel.py: current labels, short tests marked) is read when it exists.
    Kept: completed attempts with a full scene. Dropped: short tests (--stop-after), skipped attempts, guard stops and
    crashes; those rows exist so the counts add up, but they say nothing about which scenes are hard. Also dropped
    unless include_eval: held-out evaluation attempts (scene_id "eval-...", failure_loop/scene_list.py), so their
    failures never reach training (the proposal's held-out configurations)."""
    rows = []
    for path in paths:
        if os.path.isdir(path):
            v2 = os.path.join(path, "trials_v2.csv")
            csv_path = v2 if os.path.exists(v2) else os.path.join(path, "trials.csv")
        else:
            csv_path = path
        with open(csv_path) as csv_file:
            for row in csv.DictReader(csv_file):    # one dict per attempt, every value still a string
                if "rack_fwd_cm" not in row:        # logs from before the rack was detected can't be rebuilt
                    continue
                if row.get("run_type", "attempt") not in ("attempt", "sim") or row.get("ended", "completed") != "completed":
                    continue
                if any(row[key] in ("", "nan") for key in SCENE_COLUMNS):
                    continue
                if not include_eval and (row.get("scene_id") or "").startswith("eval"):
                    continue
                # keep every column, add the run folder's name, and turn the numeric columns into numbers
                parsed = {**row, "run": os.path.basename(os.path.dirname(os.path.abspath(csv_path))),
                          "success": int(row["success"]), **{key: float(row[key]) for key in SCENE_COLUMNS},
                          "slot": int(row["slot"])}
                parsed["triage"] = triage(parsed)
                rows.append(parsed)
    return rows


def to_scene(row):
    """A logged attempt -> PlaceEnv scene dict (cm and degrees from the base axis -> metres and radians, sim frame)."""
    # / 100: cm -> m; + PAN_XY: from "relative to the arm's base" to the sim's world frame.
    # The vial starts 2 cm above the mat and drops onto it while the scene settles.
    return {"vial_pos": np.array([row["vial_fwd_cm"] / 100 + PAN_XY[0], row["vial_left_cm"] / 100 + PAN_XY[1],
                                  scene.MAT_TOP + 0.02]),
            "vial_yaw": np.radians(row["cap_deg"]),          # the direction the cap points, on the mat
            "rack_pos": np.array([row["rack_fwd_cm"] / 100 + PAN_XY[0], row["rack_left_cm"] / 100 + PAN_XY[1]]),
            "rack_yaw": np.radians(row["rack_deg"]), "slot": row["slot"]}


def env_scene(layout):
    """What PlaceEnv.reset wants: the vial's yaw as a quaternion."""
    # a quaternion is the 4-number rotation format MuJoCo stores; lying_quat builds one for a vial lying at this yaw
    return {"vial_pos": layout["vial_pos"], "vial_quat": lying_quat(layout["vial_yaw"]),
            "rack_pos": layout["rack_pos"], "rack_yaw": layout["rack_yaw"], "slot": layout["slot"]}


def valid(layout):
    """Reachable vial, both on the mat, the vial at least 1 cm clear of the rack (as sample_place requires)."""
    vial_xy = layout["vial_pos"][:2]
    vial_direction = np.array([np.cos(layout["vial_yaw"]), np.sin(layout["vial_yaw"])])   # unit vector along the vial
    # the mat's two opposite corners (x, y), in metres
    mat_low = np.array(scene.MAT_CENTER) - scene.MAT_HALF
    mat_high = np.array(scene.MAT_CENTER) + scene.MAT_HALF
    # the vial must be within the arm's reach (MAX_R from the base) and at least 2 cm inside the mat's edges
    if (np.linalg.norm(vial_xy - PAN_XY) > MAX_R or np.any(vial_xy < mat_low + 0.02)
            or np.any(vial_xy > mat_high - 0.02)):
        return False
    corner = layout["rack_pos"]
    if np.any(corner < mat_low) or np.any(corner + 0.12 > mat_high):   # the rack's 12 cm footprint must fit on the mat
        return False
    # five points along the lying vial (it is ~13.4 cm long), to measure its distance from the rack
    points = vial_xy + np.outer(np.linspace(-0.067, 0.067, 5), vial_direction)
    # per point: how far it is outside the rack's square in x and in y (0 where it is inside along that axis)
    gap = np.maximum(np.maximum(corner - points, points - (corner + 0.12)), 0)
    return bool(np.linalg.norm(gap, axis=1).min() >= 0.01)   # the closest point is at least 1 cm from the rack


def around(layout, rng, tries=50):
    """A random variation of a scene within JITTER (a valid one; the scene itself if none is found)."""
    for _ in range(tries):
        # rng.normal(0, std): a random shift, usually within +-std. The vial's height (third value) is not shifted.
        varied = {"vial_pos": layout["vial_pos"] + [*rng.normal(0, JITTER["vial"], 2), 0],
                  "vial_yaw": layout["vial_yaw"] + rng.normal(0, JITTER["vial_yaw"]),
                  "rack_pos": layout["rack_pos"] + rng.normal(0, JITTER["rack"], 2),
                  "rack_yaw": layout["rack_yaw"] + rng.normal(0, JITTER["rack_yaw"]), "slot": layout["slot"]}
        if valid(varied):
            return varied
    return layout


def mixture(failures, n, frac, seed=0):
    """n scenes for the next round: a fraction frac are variations of the failures (cycling through them), the rest
    None (= an ordinary random scene). Returned as PlaceEnv scene dicts, shuffled."""
    rng = np.random.default_rng(seed)                 # seeded, so the same call always gives the same scenes
    n_failure_scenes = int(round(frac * n)) if failures else 0
    # i % len(failures): go through the failures in turn, so each one gets about the same number of variations
    scenes = ([env_scene(around(failures[i % len(failures)], rng)) for i in range(n_failure_scenes)]
              + [None] * (n - n_failure_scenes))
    rng.shuffle(scenes)
    return scenes


def sim_trials(n, folder="policy-slow", out=None):
    """Proposal condition B: run the policy n times in the real-arm view (tracked_place.TrackedPlaceEnv) and log the
    attempts in real_place.py's trials.csv format, so the same loop can learn from sim failures instead of real ones."""
    from tracked_place import run_episode
    out = out or os.path.join(ROOT, "real_runs", time.strftime("%Y%m%d-%H%M%S") + "-simfail")
    os.makedirs(out, exist_ok=True)
    # every sensing error switched on; episode_steps: the length the policy was trained with (its clock input)
    real_arm_view = dict(quant=True, detect=True, track=True, rack=True, episode_steps=STEPS)
    with Pool(8) as pool:                             # 8 episodes at a time, one per process
        results = pool.starmap(run_episode, [(real_arm_view, SIM_FAIL_SEEDS + i, os.path.join(ROOT, folder))
                                             for i in range(n)])
    with open(os.path.join(out, "trials.csv"), "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["episode", "slot", "vial_fwd_cm", "vial_left_cm", "cap_deg", "rack_fwd_cm", "rack_left_cm",
                         "rack_deg", "cap_to_slot_cm", "label", "success", "note"])   # note "sim": triage() reads it
        # run_episode returns (placed, tracker error, outcome label, the scene as set up)
        for episode, (placed, _, outcome, layout) in enumerate(results):
            # back to the log's frame: metres from the world origin -> cm from the arm's base
            vial_fwd, vial_left = 100 * (layout["vial_pos"][:2] - PAN_XY)
            rack_fwd, rack_left = 100 * (layout["rack_pos"] - PAN_XY)
            writer.writerow([episode, layout["slot"], f"{vial_fwd:.1f}", f"{vial_left:.1f}",
                             f"{np.degrees(layout['vial_yaw']):.0f}", f"{rack_fwd:.1f}", f"{rack_left:.1f}",
                             f"{np.degrees(layout['rack_yaw']):.1f}", "nan", outcome, int(placed), "sim"])
    return out


def summary(rows):
    """Counts by outcome, and where the failures were."""
    failed_rows = [row for row in rows if not row["success"]]
    outcome_counts = {}
    for row in rows:
        outcome_counts[row["label"]] = outcome_counts.get(row["label"], 0) + 1
    triage_counts = {}
    for row in failed_rows:
        triage_counts[row["triage"]] = triage_counts.get(row["triage"], 0) + 1
    print(f"{len(rows)} attempts, {len(rows) - len(failed_rows)} placed. Outcomes: {outcome_counts}")
    print(f"Failures by triage: {triage_counts} (loop.py uses policy weaknesses and sim failures by default)")
    for row in failed_rows[:20]:                      # at most 20 lines, so a big log stays readable
        print(f"  {row['run']} ep {row['episode']}: {row['label']:13s} [{row['triage']}] vial {row['vial_fwd_cm']:.1f} fwd "
              f"{row['vial_left_cm']:.1f} left, cap {row['cap_deg']:.0f} deg; rack {row['rack_fwd_cm']:.1f}/"
              f"{row['rack_left_cm']:.1f}; slot {row['slot']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", help="run folders or trials.csv files (globs are fine)")
    parser.add_argument("--from-sim", type=int, help="log this many sim attempts of --policy first (condition B)")
    parser.add_argument("--policy", default="policy-slow", help="a policy folder in lift_and_place/")
    args = parser.parse_args()
    runs = [path for pattern in args.runs for path in glob.glob(pattern)]   # expand each glob into its matches
    if args.from_sim:
        runs.append(sim_trials(args.from_sim, args.policy))
        print(f"sim attempts logged to {runs[-1]}")
    summary(read_trials(runs))
