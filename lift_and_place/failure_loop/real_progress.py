"""Real-arm success rate across attempts: the base policy (policy-slow) vs the failure-guided copy (policy-C-r2).

    cd lift_and_place
    uv run python failure_loop/real_progress.py          # -> failure_loop/results/figs/real_arm_progress.png + .csv

Reads every real_runs/*/trials_v2.csv (or trials.csv) and keeps the real attempts that count:
- run_type "attempt", policy-slow or policy-C-r2, with the wall-camera gripper check (C-r2's only setup);
- first tries only (retry_of empty);
- an outcome the policy is responsible for: skipped previews, hardware stops (crashed: power / USB), guard stops and
  stopped-early tests are left out.
Attempts made while the arm's shoulder-pan calibration had slipped (real-ledger 2026-12-03 from 16:04, 2026-12-07
15:39 to the full fix at 17:16, 2026-12-08 to 2026-12-10 12:21) are counted, shaded, and also left out in the right
panel's second pair of bars. Re-run after new sessions: everything is read from the logs.
"""
import csv
import glob
import math
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "failure_loop", "results", "figs")
POLICIES = [("policy-slow", "policy-slow (base)", "#6b6b6b", "--"),          # baseline: recedes, dashed
            ("policy-C-r2", "policy-C-r2 (failure-guided, round 2)", "#00b894", "-")]   # C's colour in plots.py
LEFT_OUT = {"skipped", "crashed", "guard stop", "stopped early", ""}
SLIPS = [("20261203-160400", "20261203-235959"), ("20261207-153942", "20261207-171633"),   # real-ledger, 12-03 / 12-07
         ("20261208-154341", "20261210-122123")]   # the horn went back a tooth; pan offset undone before 122123 (12-10)
TEXT, TEXT2, GRID, SLIP = "#191919", "#666666", "#e6e6e6", "#f3efe6"

plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "text.color": TEXT, "axes.spines.top": False, "axes.spines.right": False})


def attempts():
    rows = []
    for folder in sorted(glob.glob(os.path.join(ROOT, "real_runs", "2026*"))):
        name = os.path.basename(folder)
        path = os.path.join(folder, "trials_v2.csv")
        path = path if os.path.exists(path) else os.path.join(folder, "trials.csv")
        if "simfail" in name or not os.path.exists(path):
            continue
        with open(path, encoding="utf-8", errors="replace") as f:
            for r in csv.DictReader(f):
                options = r.get("options") or ""
                policy = re.search(r"policy=([^;]+)", options)
                policy = policy.group(1) if policy else ""
                if (policy not in dict((p[0], p) for p in POLICIES) or "gripper_check=True" not in options
                        or r.get("run_type") != "attempt" or (r.get("label") or "") in LEFT_OUT or r.get("retry_of")):
                    continue
                rows.append({"folder": name, "episode": int(r.get("episode") or 0), "policy": policy,
                             "scene_id": r.get("scene_id", ""), "label": r["label"], "placed": r["label"] == "placed",
                             "slip": any(a <= name < b for a, b in SLIPS)})
    rows.sort(key=lambda r: (r["folder"], r["episode"]))
    for i, r in enumerate(rows, 1):
        r["n"] = i
    return rows


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def fisher(a, n1, b, n2):
    """Two-sided Fisher exact test: placed a of n1 vs b of n2."""
    k, total = a + b, n1 + n2
    prob = lambda x: math.comb(n1, x) * math.comb(n2, k - x) / math.comb(total, k)
    seen = prob(a)
    return min(1.0, sum(prob(x) for x in range(max(0, k - n2), min(k, n1) + 1) if prob(x) <= seen * (1 + 1e-9)))


def tally(rows, policy, keep=lambda r: True):
    sel = [r for r in rows if r["policy"] == policy and keep(r)]
    return sum(r["placed"] for r in sel), len(sel)


def simple(rows, every=5):
    """real_arm_simple.png: one slide-style chart, the success rate so far every `every` attempts, two lines."""
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ends = []
    for policy, name, color, style in reversed(POLICIES):          # failure-guided first in the legend
        sel = [r["placed"] for r in rows if r["policy"] == policy]
        xs = [x for x in range(every, len(sel) + 1, every) if len(sel) - x >= 3] + [len(sel)]   # no 2 points 1 apart
        ys = [100 * sum(sel[:x]) / x for x in xs]
        short = "Failure-guided policy (C, round 2)" if policy == "policy-C-r2" else "Base policy"
        ax.plot(xs, ys, color=color, lw=2.5, ls=style, marker="o", ms=7, mec="white", mew=1.5, label=short,
                zorder=3)
        ends.append((xs[-1], ys[-1], f"{ys[-1]:.0f}%"))
    for x, y, text in ends:
        ax.text(x + 1.0, y, text, fontsize=13, fontweight="bold", color=TEXT, va="center")
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlim(0, max(x for x, _, _ in ends) + 5)
    ax.set_xlabel("Real-arm attempts", fontsize=12, color=TEXT)
    ax.set_ylabel("Success rate (%)", fontsize=12, color=TEXT)
    ax.yaxis.grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0, labelsize=11)
    fig.text(0.04, 0.95, "Real-arm success rate", fontsize=20, fontweight="bold", va="top")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, fontsize=11, handlelength=2.2)
    fig.text(0.04, 0.02, "SO-101 vial pick-and-place, first tries. Different days and scenes, not a paired test.",
             fontsize=8.5, color=TEXT2)
    fig.subplots_adjust(left=0.1, right=0.97, top=0.76, bottom=0.18)
    fig.savefig(os.path.join(OUT, "real_arm_simple.png"), dpi=200)


FAILURES_USED = [0, 15, 20]       # real failures each C round trained on (loop_*-15fail, round 2's 20; real-ledger)


def loop_rounds(rows):
    """sim2real2sim_loop.png: success rate over loop rounds. Real arm: base policy (round 0) and policy-C-r2 (round
    2; round 1 never ran on the arm). Sim: the copy each round picked, on 200 variations of the logged real failures
    (figures_data.csv, plots.py's sim2real2sim_rounds), with A (extra training on random scenes) as the control."""
    sim = {}
    with open(os.path.join(OUT, "figures_data.csv")) as f:
        for r in csv.DictReader(f):
            if r["figure"] == "sim2real2sim_rounds" and r["set"] == "real_C":
                sim.setdefault(r["policy"], {})[int(r["round"])] = float(r["value"])
    real = [100 * s / n for s, n in (tally(rows, "policy-slow"), tally(rows, "policy-C-r2"))]
    teal = POLICIES[1][2]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    rounds = [0, 1, 2]
    ax.plot(rounds, [sim["C"][r] for r in rounds], color=teal, lw=2.5, ls="--", marker="o", ms=7, mfc="white",
            mec=teal, mew=2, label="Same policy in sim, on the logged failure scenes", zorder=3)
    ax.plot([0, 2], real, color=teal, lw=3, marker="o", ms=9, mec="white", mew=1.5, label="Real arm", zorder=4)
    counts = [tally(rows, "policy-slow"), tally(rows, "policy-C-r2")]
    days = sorted({r["folder"][:8] for r in rows if r["policy"] == "policy-C-r2"})
    first, last = (f"{['Nov', 'Dec'][int(d[4:6]) - 11]} {int(d[6:])}" for d in (days[0], days[-1]))
    when = f"{first} to {last}"
    for x, y, (s, n), note in ((0, real[0], counts[0], ""), (2, real[1], counts[1], f"\n({when})")):
        dy = -4 if x == 0 else 0                         # the base label goes under its point (the line rises right)
        ax.text(x + 0.06 * (x > 0), y + dy, f"{y:.0f}%", fontsize=13, fontweight="bold", color=TEXT,
                va="top" if x == 0 else "center", ha="left")
        ax.text(x + 0.06 * (x > 0), y + dy - (8 if x == 0 else 5), f"{s}/{n} attempts{note}", fontsize=8.5,
                color=TEXT2, va="top", ha="left")
    ax.text(2.06, sim["C"][2], f"{sim['C'][2]:.0f}%", fontsize=12, color=TEXT, va="center")
    ax.set_xticks(rounds, ["Base policy\n(no failures yet)", f"Round 1\n{FAILURES_USED[1]} real failures",
                           f"Round 2\n{FAILURES_USED[2]} real failures"], fontsize=10.5)
    ax.set_xlim(-0.15, 2.35)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Success rate (%)", fontsize=12)
    ax.yaxis.grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0, labelsize=11)
    fig.text(0.04, 0.96, "Sim2Real2Sim: learning from real-arm failures", fontsize=18, fontweight="bold", va="top")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=teal, lw=3), Line2D([], [], color=teal, lw=2.5, ls="--")]
    names = ["Real arm", "Same policy in sim, on the logged failure scenes"]
    ax.legend(handles, names, frameon=False, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=1, fontsize=9.5,
              handlelength=3.5)
    fig.text(0.04, 0.015, "Each round: real-arm failures logged, re-created and varied in sim, policy retrained "
             "(best of 3 training copies). Rounds 3-4 tried other recipes,\nscored lower in sim and were not put on "
             "the arm. Real arm: first tries, different days and scenes; round 1 was not run on the arm.",
             fontsize=7.5, color=TEXT2)
    fig.subplots_adjust(left=0.1, right=0.95, top=0.72, bottom=0.2)
    fig.savefig(os.path.join(OUT, "sim2real2sim_loop.png"), dpi=200)


EARLY = (5, 38)                   # place attempts Oct 15-28, 5 placed (real-ledger "Place totals"; older log format)
FULL_FIX = "20261207-171633"      # shoulder-pan fix verified (real-ledger 12-07): C-r2 attempts after it


def loop_iterations(rows):
    """sim2real2sim_iterations.png (also slide 9 of the final deck): real-arm success rate per iteration of the failure
    loop, observed counts with 95 % Wilson intervals. Iteration 3 is policy-C-r2, which only ever ran with the jaw tip
    re-measured on Dec 3 (policy-slow placed 5 of 7 once that fix was complete), so its step isn't retraining alone. Iteration 4 is the calibration fix's own day (Dec 7); the demo
    session after it (Dec 8-10, pan horn and camera had moved) is printed on the chart as a note."""
    stages = [("First policies", "Oct 15-28", *EARLY),
              ("+ gripper check", "Nov 25-Dec 3", *tally(rows, "policy-slow")),
              ("+ retrained, jaw-tip fix", "Dec 3-7", *tally(rows, "policy-C-r2", lambda r: r["folder"] <= FULL_FIX)),
              ("+ calibration fix", "Dec 7", *tally(rows, "policy-C-r2", lambda r: FULL_FIX < r["folder"] < "20261208"))]
    demo = tally(rows, "policy-C-r2", lambda r: r["folder"] >= "20261208")
    teal, xs = POLICIES[1][2], list(range(len(stages)))
    rates = [100 * s / n for _, _, s, n in stages]
    bounds = [[100 * b for b in wilson(s, n)] for _, _, s, n in stages]
    fig, ax = plt.subplots(figsize=(8.64, 4.875))                   # slide 9's picture frame, 1:1
    ax.errorbar(xs, rates, yerr=[[y - lo for y, (lo, _) in zip(rates, bounds)], [hi - y for y, (_, hi) in zip(rates, bounds)]],
                fmt="none", ecolor=teal, elinewidth=1.6, capsize=6, capthick=1.6, alpha=0.55, zorder=2)
    ax.plot(xs, rates, color=teal, lw=3.5, marker="o", ms=11, mec="white", mew=1.5, zorder=3)
    for x, y, (_, _, s, n) in zip(xs, rates, stages):
        ax.text(x + 0.08, y - 1.5, f"{y:.0f}%", fontsize=16, fontweight="bold", color=TEXT, ha="left", va="top")
        ax.text(x + 0.08, y - 9, f"{s} of {n}", fontsize=10.5, color=TEXT2, ha="left", va="top")
    ax.text(xs[-1] + 0.5, 4, f"Demo session after this, Dec 8-10: {demo[0]} of {demo[1]} placed\n"
            "(the pan horn and the camera had moved again)", fontsize=10.5, color=TEXT, ha="right", va="bottom", linespacing=1.4)
    ax.set_xticks(xs, [f"Iteration {i}\n{name}\n{when}" for i, (name, when, _, _) in enumerate(stages, 1)])
    ax.set_xlim(-0.35, len(stages) - 0.45)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Real-arm success rate (%)", fontsize=11.5)
    ax.yaxis.grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0, labelsize=10.5)
    fig.text(0.02, 0.975, "Real-arm success rate over the Sim2Real2Sim loop", fontsize=16, fontweight="bold", va="top")
    fig.text(0.02, 0.025, "First completed attempts, observed counts; bars are 95% Wilson intervals. Different days and "
             "scenes, not a paired test.", fontsize=9, color=TEXT2)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.88, bottom=0.24)
    fig.savefig(os.path.join(OUT, "sim2real2sim_iterations.png"), dpi=200)


def main():
    rows = attempts()
    os.makedirs(OUT, exist_ok=True)
    simple(rows)
    loop_rounds(rows)
    loop_iterations(rows)
    fig = plt.figure(figsize=(13, 5.8))
    grid = fig.add_gridspec(2, 2, width_ratios=[3.2, 1.25], height_ratios=[4, 1.05], hspace=0.08, wspace=0.16)
    ax, strip, bars = fig.add_subplot(grid[0, 0]), None, fig.add_subplot(grid[:, 1])
    strip = fig.add_subplot(grid[1, 0], sharex=ax)
    last = rows[-1]["n"]

    # calibration slips (shaded) and session days (thin lines, date on top)
    for r in rows:
        if r["slip"]:
            for a in (ax, strip):
                a.axvspan(r["n"] - 0.5, r["n"] + 0.5, color=SLIP, lw=0, zorder=0)
    days = {}
    for r in rows:
        days.setdefault(r["folder"][:8], []).append(r["n"])
    for day, ns in days.items():
        if ns[0] > 1:
            for a in (ax, strip):
                a.axvline(ns[0] - 0.5, color=GRID, lw=1, zorder=1)
        label = f"{['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'][int(day[4:6]) - 1]} {int(day[6:])}"
        ax.text((ns[0] + ns[-1]) / 2, 1.01, label, ha="center", va="bottom", fontsize=8, color=TEXT2,
                transform=ax.get_xaxis_transform())
    slipped = [r["n"] for r in rows if r["slip"]]
    if slipped:
        ax.text(slipped[-1] + 0.6, 4, "shaded: arm calibration\nhad slipped", fontsize=7.5, color=TEXT2, va="bottom")

    # cumulative success rate per policy, 95 % Wilson band
    for k, (policy, name, color, style) in enumerate(POLICIES):
        sel = [r for r in rows if r["policy"] == policy]
        xs, ys, lo, hi, placed = [], [], [], [], 0
        for i, r in enumerate(sel, 1):
            placed += r["placed"]
            xs.append(r["n"])
            ys.append(100 * placed / i)
            band = wilson(placed, i)
            lo.append(100 * band[0])
            hi.append(100 * band[1])
        xs_ext = xs + [last + 0.5]
        ax.fill_between(xs_ext, lo + lo[-1:], hi + hi[-1:], step="post", color=color, alpha=0.13, lw=0, zorder=2)
        ax.plot(xs_ext, ys + ys[-1:], drawstyle="steps-post", color=color, lw=2, ls=style, zorder=3, label=name)
        ax.plot(xs, ys, "o", color=color, ms=3.5, mec="white", mew=0.8, zorder=4)
        ax.text(last + 1.0, ys[-1], f"{placed}/{len(sel)} = {ys[-1]:.0f} %", color=TEXT, fontsize=9, va="center",
                fontweight="bold" if policy == "policy-C-r2" else "normal")
        # outcome strip: filled = placed, hollow = failed
        y = len(POLICIES) - 1 - k
        for r in sel:
            strip.plot(r["n"], y, "s", ms=6.5, color=color if r["placed"] else "white", mec=color, mew=1.3, zorder=3)
    ax.set_xlim(0.3, last + 6.5)
    ax.set_ylim(0, 103)                               # room for markers at 100 %
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Success rate so far: vial placed (%)")
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelbottom=False)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.99), fontsize=8.5)
    ax.set_title("Real arm, every attempt in time order: running success rate (band = 95 % interval)",
                 loc="left", fontsize=10, pad=16)
    strip.set_ylim(-0.7, len(POLICIES) - 0.3)
    strip.set_yticks(range(len(POLICIES)), [p[0] for p in reversed(POLICIES)], fontsize=8)
    strip.tick_params(length=0)
    strip.spines["left"].set_visible(False)
    strip.set_xlabel("Real-arm attempt number (filled = placed, hollow = failed)", fontsize=8.5, color=TEXT2)

    # right: totals, all attempts and with the calibration slips left out
    groups = [("All attempts", lambda r: True), ("Calibration slips\nleft out", lambda r: not r["slip"])]
    width, table = 0.36, []
    for g, (title, keep) in enumerate(groups):
        counts = [tally(rows, p[0], keep) for p in POLICIES]
        for k, ((policy, name, color, _), (s, n)) in enumerate(zip(POLICIES, counts)):
            x = g + (k - 0.5) * (width + 0.04)
            v = 100 * s / n
            lo, hi = (100 * b for b in wilson(s, n))
            bars.bar(x, v, width, color=color, zorder=2)
            bars.vlines(x, lo, hi, color=TEXT, lw=1.2, zorder=3)
            bars.text(x, hi + 2, f"{s}/{n}\n{v:.0f} %", ha="center", va="bottom", fontsize=8, color=TEXT)
            table.append([title.replace("\n", " "), policy, s, n, f"{v:.1f}", f"{lo:.1f}", f"{hi:.1f}"])
        p = fisher(counts[1][0], counts[1][1], counts[0][0], counts[0][1])
        bars.text(g, -13, f"Fisher p = {p:.3f}", ha="center", fontsize=7.5, color=TEXT2)
        table.append([title.replace("\n", " "), "fisher_p", "", "", f"{p:.4f}", "", ""])
    bars.set_xticks(range(len(groups)), [g[0] for g in groups], fontsize=8.5)
    bars.set_ylim(0, 100)
    bars.set_xlim(-0.6, len(groups) - 0.4)
    bars.yaxis.grid(True, color=GRID, lw=0.8)
    bars.set_axisbelow(True)
    bars.tick_params(length=0)
    bars.set_title("Totals (whisker = 95 % interval)", loc="left", fontsize=10, pad=16)

    both = [d for d in days if all(any(r["policy"] == p[0] and r["folder"].startswith(d) for r in rows) for p in POLICIES)]
    same_day = "; ".join(f"{d[4:6]}-{d[6:]}: " + " vs ".join(
        "{}/{}".format(*tally(rows, p[0], lambda r, d=d: r["folder"].startswith(d))) for p in POLICIES) for d in both)
    fig.text(0.01, 0.01,
             "Attempts: the vial and rack placed by hand, the policy runs once, all with the wall-camera gripper check; "
             "retries, skipped previews and hardware stops (power / USB) left out.\npolicy-slow: the base policy "
             "(trained on random sim scenes). policy-C-r2: round 2 of the failure-guided Sim2Real2Sim loop (condition C, "
             "retrained on sim variations of 20 logged real-arm failures).\nNot a paired comparison: different days and "
             f"scenes, and the setup improved over time (days both ran, policy-slow vs C-r2: {same_day}). "
             "A paired test on the same scenes was not run.",
             fontsize=7.5, color=TEXT2)
    fig.text(0.01, 0.975, "SO-101 vial pick-and-place on the real arm: the failure-guided policy vs the base policy",
             fontsize=12, fontweight="bold", va="top")
    fig.subplots_adjust(left=0.06, right=0.99, top=0.85, bottom=0.2)
    png = os.path.join(OUT, "real_arm_progress.png")
    fig.savefig(png, dpi=200)

    with open(os.path.join(OUT, "real_arm_progress.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "folder", "episode", "policy", "scene_id", "label", "placed", "calibration_slip"])
        for r in rows:
            w.writerow([r["n"], r["folder"], r["episode"], r["policy"], r["scene_id"], r["label"], int(r["placed"]),
                        int(r["slip"])])
        w.writerow([])
        w.writerow(["totals", "policy", "placed", "attempts", "rate_pct", "wilson_lo", "wilson_hi"])
        w.writerows(table)
    print(png)
    for t in table:
        print(t)


if __name__ == "__main__":
    main()
