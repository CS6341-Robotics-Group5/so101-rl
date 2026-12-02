"""Measure the real loop's timing from the logged real runs, against what the sim assumes.

    cd lift_and_place
    uv run python failure_loop/timing.py                       # every real run folder with step times
    uv run python failure_loop/timing.py 'real_runs/20261125-*'

The sim (PlaceSimArm / PlaceEnv) assumes: a policy step is exactly real.DT (1/60 s) of servo motion; the policy gets
a fresh joint reading every step; a joint starts moving toward its new target at once and (MuJoCo's stiff servos)
gets there within the step. This reads each run's epNNN.npz ("t": the step's start time, "dt": the elapsed time
the policy was given, in training's time, "q" / "target": readings and commands) and epNNN_wrist_t.npy (wrist
camera frame times) and reports, per session (day):
  loop      the step period asked for (DT / speed) and the one that happened: median, 95th percentile, worst, and the
            share of steps more than 25 % late; the run's speed is dt / period (real.SPEED or --speed)
  servo     per arm joint, the response fitted by fit_servo's model with a dead time d:
              reached[k+1] = reached[k] + lag * (target[k - d] + bias - reached[k])
            d: whole steps before a command shows in the readings (0 = in the next reading, as in the sim);
            lag: share of the gap closed per step (sim: ~1); ~1/lag steps to catch up
  wrist     the wrist camera's frame interval, and how old the newest frame is when a step starts (the policy's vial
            input from that camera is at least that old)
  policy    one policy call's time on this computer (CPU), the part of a step not spent on the bus
The wall camera is not timed: it sets the vial once before the episode (the tracker follows it from the joints).
Results: printed, and written to runs/timing_<time>.json.
"""
import argparse
import glob
import json
import os
import re
import sys
import time
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # lift_and_place/
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fit_servo import BIASES, JOINTS, rollout                        # noqa: E402

DT = 1 / 60
DELAYS = range(0, 5)
LAGS = np.linspace(0.02, 1.0, 50)


def logs_in(runs):
    """(session day, run name, log, wrist frame times or None) for every real epNNN.npz with step times."""
    out = []
    for run in runs:
        for path in sorted(glob.glob(os.path.join(run, "ep[0-9][0-9][0-9].npz"))):
            log = dict(np.load(path))
            if len(log.get("t", [])) < 20:
                continue
            wrist = path[:-4] + "_wrist_t.npy"
            out.append((os.path.basename(run)[:8], os.path.basename(run) + "/" + os.path.basename(path), log,
                        np.load(wrist) if os.path.exists(wrist) else None))
    return out


def loop_stats(logs):
    periods, asked, speeds = [], [], []
    for _, _, log, _ in logs:
        period = np.diff(log["t"])
        speed = float(np.median(log["dt"][1:] / period))
        periods.append(period)
        asked.append(np.full(len(period), DT / speed))
        speeds.append(round(speed, 2))
    period, asked = np.concatenate(periods), np.concatenate(asked)
    return {"speeds": sorted(set(speeds)), "asked_ms": round(1000 * float(np.median(asked)), 1),
            "median_ms": round(1000 * float(np.median(period)), 1),
            "p95_ms": round(1000 * float(np.percentile(period, 95)), 1), "max_ms": round(1000 * float(period.max()), 1),
            "late_pct": round(100 * float(np.mean(period > 1.25 * asked)), 1),
            "rate_hz": round(1 / float(np.median(period)), 1), "steps": int(len(period))}


def servo_fit(logs):
    """Per arm joint: the (dead time, lag, bias) with the smallest rms over every step, and that rms (deg)."""
    lags, biases = (grid.ravel() for grid in np.meshgrid(LAGS, BIASES))
    result = []
    for joint, name in enumerate(JOINTS):
        best = None
        for d in DELAYS:
            squared, steps = np.zeros(len(lags)), 0
            for _, _, log, _ in logs:
                target = log["target"]
                shifted = {"q": log["q"], "target": np.r_[np.repeat(target[:1], d, axis=0), target[:len(target) - d]]}
                squared += ((rollout(shifted, joint, lags, biases) - log["q"][:, joint][:, None]) ** 2).sum(axis=0)
                steps += len(log["q"])
            i = int(np.argmin(squared))
            rms = float(np.degrees(np.sqrt(squared[i] / steps)))
            if best is None or rms < best["rms_deg"]:
                best = {"joint": name, "dead_steps": d, "lag": round(float(lags[i]), 2),
                        "catch_up_steps": round(1 / float(lags[i]), 1), "bias_deg": round(float(np.degrees(biases[i])), 2),
                        "rms_deg": round(rms, 2)}
        result.append(best)
    return result


def wrist_stats(logs):
    intervals, ages = [], []
    for _, _, log, frames in logs:
        if frames is None or len(frames) < 2:
            continue
        intervals.append(np.diff(frames))
        i = np.searchsorted(frames, log["t"], side="right") - 1      # newest frame taken before each step began
        ages.append((log["t"] - frames[np.clip(i, 0, None)])[i >= 0])
    if not intervals:
        return None
    interval, age = np.concatenate(intervals), np.concatenate(ages)
    return {"episodes": len(intervals), "frame_ms": round(1000 * float(np.median(interval)), 1),
            "fps": round(1 / float(np.median(interval)), 1),
            "age_median_ms": round(1000 * float(np.median(age)), 1), "age_p95_ms": round(1000 * float(np.percentile(age, 95)), 1)}


def policy_time(folder=os.path.join(ROOT, "policy-slow"), calls=2000):
    import real_place as rp
    policy = rp.load_policy(folder)
    obs = np.zeros(37, np.float32)
    for _ in range(50):
        policy(obs)
    start = time.perf_counter()
    for _ in range(calls):
        policy(obs)
    return round(1000 * (time.perf_counter() - start) / calls, 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", help="real run folders (globs are fine; default: all real runs)")
    args = parser.parse_args()
    patterns = args.runs or [os.path.join(ROOT, "real_runs", "*")]
    runs = sorted({p for pattern in patterns for p in glob.glob(pattern)
                   if os.path.isdir(p) and re.fullmatch(r"\d{8}-\d{6}", os.path.basename(p))})
    logs = logs_in(runs)
    if not logs:
        sys.exit("no real step logs with step times (epNNN.npz with 't')")
    sessions = defaultdict(list)
    for entry in logs:
        sessions[entry[0]].append(entry)
    report = {"sessions": {}, "policy_ms": policy_time()}
    print(f"{len(logs)} real episodes with step times, {len(sessions)} sessions. The sim: a step = {1000 * DT:.1f} ms, "
          "joints answer in the next reading and reach the target within ~1 step.\n")
    for day, entries in sorted(sessions.items()):
        groups = {"all": entries}
        with_wrist = [e for e in entries if e[3] is not None]
        if with_wrist and len(with_wrist) < len(entries):
            groups["wrist camera on"] = with_wrist
            groups["wrist camera off"] = [e for e in entries if e[3] is None]
        loop = {name: loop_stats(group) for name, group in groups.items()}
        servo, wrist = servo_fit(entries), wrist_stats(entries)
        report["sessions"][day] = {"episodes": [e[1] for e in entries], "loop": loop, "servo": servo, "wrist": wrist}
        print(f"== {day}: {len(entries)} episodes")
        for name, s in loop.items():
            print(f"  loop ({name:16s}) asked {s['asked_ms']} ms (speed {s['speeds']}); got median {s['median_ms']} ms "
                  f"({s['rate_hz']} Hz), 95 % {s['p95_ms']}, worst {s['max_ms']}; {s['late_pct']} % of steps >25 % late")
        for j in servo:
            print(f"  servo {j['joint']:13s} dead {j['dead_steps']} steps, closes {100 * j['lag']:3.0f} % of the gap a step "
                  f"(~{j['catch_up_steps']} steps), settles {j['bias_deg']:+.2f} deg; fit {j['rms_deg']:.2f} deg rms")
        if wrist:
            print(f"  wrist {wrist['episodes']} episodes: a frame every {wrist['frame_ms']} ms ({wrist['fps']} fps); "
                  f"newest frame {wrist['age_median_ms']} ms old at a step (95 %: {wrist['age_p95_ms']})")
        print()
    print(f"policy call (policy-slow, CPU): {report['policy_ms']} ms")
    out = os.path.join(ROOT, "runs", f"timing_{time.strftime('%Y%m%d-%H%M%S')}.json")
    json.dump(report, open(out, "w"), indent=1)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
