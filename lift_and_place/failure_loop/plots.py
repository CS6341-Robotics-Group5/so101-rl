"""Report graphs for the failure-guided Sim2Real2Sim loop (A uniform / B sim failures / C real failures).

    cd lift_and_place
    uv run python failure_loop/plots.py                    # latest two compare_*.json -> failure_loop/results/figs/
    uv run python failure_loop/plots.py --r1 runs/compare_20261126-071537.json --r2 runs/compare_20261202-193948.json

Figures (PNG, 200 dpi) plus a CSV of every plotted number:
  round2_compare.png   placed % of policy-slow, A, B, C on the same sim scene sets, 95 % intervals
  rounds_change.png    each condition's change vs policy-slow, round 1 vs round 2 (random scenes; real failures)
  real_arm_1202.png    outcomes of the 2026-12-02 real attempts (policy-slow)
  sim2real2sim_rounds.png  A, B, C over rounds on the variations of all real failures (needs --rounds: compare.py on
                       policy-slow + round-1 A B C + round-2 A B C, in that order)
  accuracy_rounds.png  A, B, C success rate over rounds on random held-out scenes, without and with the real arm error
  accuracy_rounds_r4.png  start .. round 4 (the copy each round picked) and 5 copies per condition, on random scenes,
                       random + arm error + gripper check, the logged real scenes + error + check; plus the real arm
                       (needs ROUND_FILES in failure_loop/results/)
"""
import argparse
import csv
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "failure_loop", "results", "figs")

NAMES = ["policy-slow", "A  random scenes", "B  sim failures", "C  real failures"]
COLORS = ["#8c8c8c", "#257de0", "#f47230", "#00b894"]              # baseline gray, then fixed categorical order
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SETS = [("test", "Random test\nscenes"), ("real_C", "Real failures\nC learned from"),
        ("real_all", "All real\nfailures"), ("sim_B", "Sim failures\nB learned from"),
        ("tip_test", "Random scenes\n+ real arm error"), ("tip_real", "Logged real scenes\n+ real arm error")]

plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "text.color": TEXT, "axes.spines.top": False, "axes.spines.right": False})


def load(path):
    with open(path) as f:
        data = json.load(f)
    rows = list(data["placed"].values())                           # order: policy-slow, A, B, C (compare.py order)
    return {name: row for name, row in zip(NAMES, rows)}


def style(ax):
    ax.set_ylim(0, 100)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def bars(ax, groups, series, colors, values, errors, labels=True):
    width = 0.8 / len(series)
    for j, (name, color) in enumerate(zip(series, colors)):
        xs = [i - 0.4 + width * (j + 0.5) for i in range(len(groups))]
        vals = [values[name][g] for g in groups]
        errs = [errors[name][g] for g in groups] if errors else None
        ax.bar(xs, vals, width * 0.92, color=color, label=name, edgecolor="white", linewidth=0)
        if errs:
            ax.errorbar(xs, vals, yerr=errs, fmt="none", ecolor=TEXT2, elinewidth=0.8, capsize=2)
        if labels:
            for x, v, e in zip(xs, vals, errs or [0] * len(vals)):
                ax.text(x, max(v, 0) + e + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7, color=TEXT2)


def round2_compare(r2, table):
    pct = {n: {k: 100 * r2[n][k][0] for k, _ in SETS} for n in NAMES}
    ci = {n: {k: 100 * r2[n][k][1] for k, _ in SETS} for n in NAMES}
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [4, 2]}, sharey=True)
    for ax, keys, title in ((a, SETS[:4], "Sim arm as modelled"), (b, SETS[4:], "With the real arm's error")):
        groups = [k for k, _ in keys]
        bars(ax, groups, NAMES, COLORS, pct, ci)
        ax.set_xticks(range(len(groups)), [l for _, l in keys])
        ax.set_title(title, fontsize=10, color=TEXT, loc="left")
        style(ax)
    a.set_ylabel("Vial placed (%)")
    a.legend(frameon=False, ncol=4, loc="upper left", bbox_to_anchor=(0, 1.16), fontsize=9)
    n = {k: r2[NAMES[0]][k][2] for k, _ in SETS}
    fig.text(0.01, 0.01, "Round 2 (mixture 50 % failure variations / 50 % random scenes). Every policy plays the same "
             f"scenes; bars = placed %, whiskers = 95 % interval.\nn per set: {', '.join(f'{k} {v}' for k, v in n.items())}.",
             fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(os.path.join(OUT, "round2_compare.png"), dpi=200)
    for name in NAMES:
        for k, _ in SETS:
            table.append(["round2_compare", "round 2", name, k, f"{pct[name][k]:.1f}", f"{ci[name][k]:.1f}", n[k]])


def rounds_change(r1, r2, table):
    conds = NAMES[1:]
    ticks = ["A\nrandom scenes", "B\nsim failures", "C\nreal failures"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, key, title in ((axes[0], "test", "Random test scenes"),
                           (axes[1], "real_C", "Real failures C learned from")):
        delta = {}
        for label, r in (("Round 1 (100 % failure scenes)", r1), ("Round 2 (50 % failure / 50 % random)", r2)):
            delta[label] = {c: 100 * (r[c][key][0] - r[NAMES[0]][key][0]) for c in conds}
            for c in conds:
                table.append(["rounds_change", label, c, key, f"{delta[label][c]:+.1f}", "", r[c][key][2]])
        labels = list(delta)
        bars(ax, conds, labels, ["#b3b3b3", "#257de0"], {l: delta[l] for l in labels}, None, labels=False)
        for j, l in enumerate(labels):
            for i, c in enumerate(conds):
                v = delta[l][c]
                x = i - 0.4 + 0.4 * (j + 0.5)
                ax.text(x, v + (1 if v >= 0 else -1), f"{v:+.0f}", ha="center", va="bottom" if v >= 0 else "top",
                        fontsize=7.5, color=TEXT2)
        ax.axhline(0, color=TEXT2, lw=0.8)
        ax.set_xticks(range(len(conds)), ticks)
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_ylim(-15, 40)
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Change vs policy-slow (points)")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, frameon=False, loc="upper left", bbox_to_anchor=(0.06, 0.99), ncol=2, fontsize=9)
    fig.text(0.01, 0.01, "Each round's failure set is its own (round 2 adds the 2026-12-02 runs), so the right panel "
             "compares gains, not the same scenes.\nIntervals on single values: about +-4.5 (left), +-7 (right).",
             fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.08, 1, 0.92))
    fig.savefig(os.path.join(OUT, "rounds_change.png"), dpi=200)


def real_arm(table):
    outcomes = [("Placed", 1), ("Missed grasp", 1), ("Dropped", 2), ("Not in slot", 2), ("Jaw hit rack (power cut)", 1)]
    fig, ax = plt.subplots(figsize=(6, 2.6))
    ys = range(len(outcomes))[::-1]
    ax.barh(list(ys), [c for _, c in outcomes], height=0.6, color="#257de0")
    for y, (_, c) in zip(ys, outcomes):
        ax.text(c + 0.05, y, str(c), va="center", fontsize=8, color=TEXT2)
    ax.set_yticks(list(ys), [o for o, _ in outcomes])
    ax.set_xlim(0, 3)
    ax.set_xticks([0, 1, 2, 3])
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_title("Real arm, 2026-12-02: policy-slow, 7 attempts", fontsize=10, loc="left")
    ax.set_xlabel("Attempts")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "real_arm_1202.png"), dpi=200)
    for o, c in outcomes:
        table.append(["real_arm_1202", "2026-12-02", "policy-slow", o, c, "", 7])


ROUND_COLORS = COLORS[1:]                                          # A blue, B orange, C aqua (same as round2_compare)
REAL_USED = {"A": [0, 0, 0], "B": [0, 0, 0], "C": [0, 49, 55]}       # real attempts each round learned from (abc_*.log)


def load_rounds(path):
    """compare.py run on 7 policies, in order: policy-slow, round-1 A, B, C, round-2 A, B, C."""
    with open(path) as f:
        rows = list(json.load(f)["placed"].values())
    series = {}
    for k, cond in enumerate("ABC"):
        series[cond] = [rows[0], rows[1 + k], rows[4 + k]]
    return series


def rounds_lines(ax, series, key, title, annotate_last=True):
    xs = [0, 1, 2]
    placed_labels = []
    ends = {c: 100 * pts[-1][key][0] for c, pts in series.items()}
    for c in sorted(ends, key=lambda c: c != "C"):                 # C first, then any end label with room
        if all(abs(ends[c] - v) > 4 for v in placed_labels):
            placed_labels.append(ends[c])
        else:
            ends[c] = None
    for (cond, pts), color, name in zip(series.items(), ROUND_COLORS, NAMES[1:]):
        y = [100 * p[key][0] for p in pts]
        e = [100 * p[key][1] for p in pts]
        ax.fill_between(xs, [a - b for a, b in zip(y, e)], [a + b for a, b in zip(y, e)], color=color, alpha=0.10, lw=0)
        ax.plot(xs, y, color=color, lw=2, marker="o", ms=7, mec="white", mew=1.5, label=name, zorder=3)
        if annotate_last and ends[cond] is not None:
            ax.annotate(f"{y[-1]:.0f} %", (xs[-1], y[-1]), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=8, color=TEXT2)
    ax.annotate(f"{100 * pts[0][key][0]:.0f} %", (0, 100 * pts[0][key][0]), xytext=(-8, 0),
                textcoords="offset points", va="center", ha="right", fontsize=8, color=TEXT2)
    ax.set_xticks(xs, ["Start\n(policy-slow)", "Round 1", "Round 2"])
    ax.set_xlim(-0.35, 2.35)
    ax.set_title(title, fontsize=10, loc="left")
    style(ax)


def sim2real2sim_rounds(series, n, table):
    fig, ax = plt.subplots(figsize=(7.5, 5))
    rounds_lines(ax, series, "real_C", "Placing the vial in scenes where the real arm failed")
    ax.set_ylabel("Vial placed (%)")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    sec = ax.secondary_xaxis("top")
    sec.set_xticks([0, 1, 2], [f"C used {c} real trials" if c else "0 real trials" for c in REAL_USED["C"]])
    sec.tick_params(length=0, labelsize=8, colors=TEXT2)
    sec.spines["top"].set_visible(False)
    fig.text(0.01, 0.01, "Sim2Real2Sim loop: real-arm failures are logged, varied in sim and trained on. Every point is "
             f"scored on the same\n{n} sim variations of the 20 logged real failures the policy could fix (triage: policy weakness "
             "+ borderline);\nband = 95 % interval. A uses no failures, B uses sim-only failures. \nRound 1: 100 % failure scenes; round 2: 50 % failure / 50 % random. A trains on the same data both rounds, so its two "
             "points match.",
             fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.savefig(os.path.join(OUT, "sim2real2sim_rounds.png"), dpi=200)
    for cond, pts in series.items():
        for r, p in enumerate(pts):
            table.append(["sim2real2sim_rounds", r, cond, "real_C", f"{100 * p['real_C'][0]:.1f}",
                          f"{100 * p['real_C'][1]:.1f}", p["real_all"][2]])


def accuracy_rounds(series, table):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, key, title in ((axes[0], "test", "Random held-out scenes"),
                           (axes[1], "tip_test", "Random held-out scenes, real arm's error")):
        rounds_lines(ax, series, key, title)
        for cond, pts in series.items():
            for r, p in enumerate(pts):
                table.append(["accuracy_rounds", r, cond, key, f"{100 * p[key][0]:.1f}", f"{100 * p[key][1]:.1f}",
                              p[key][2]])
    axes[0].set_ylabel("Success rate: vial placed (%)")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, frameon=False, loc="upper left", bbox_to_anchor=(0.06, 0.995), ncol=3, fontsize=9)
    fig.text(0.01, 0.01, "Success rate on random scenes never used for training or picking a copy (400 left, 200 right; "
             "band = 95 % interval). Right: the sim arm carries the real arm's measured tip error.",
             fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    fig.savefig(os.path.join(OUT, "accuracy_rounds.png"), dpi=200)


RES = os.path.join(ROOT, "failure_loop", "results")
# compare.py results through round 4 (all on the same seeded scenes, so files combine). Kept in failure_loop/results/
ROUND_FILES = ["compare_20261204-000852.json",   # policy-slow; A, B 5 copies each (round-2 data); C round 4, 5 copies
               "compare_20261203-223657.json",   # policy-C-r2 (round 2's picked C)
               "compare_20261203-194101.json",   # round 3's picked C
               "compare_20261204-r1.json"]       # round 1's A, B, C
# the copy each round picked (loop.py: best on its validation scenes); A and B were not retrained after round 2
PICKED = {"A": [None, "loop_20261126-000850-uniform_s0", "loop_20261202-164147-uniform_s0"],
          "B": [None, "loop_20261126-010649-125fail_s0", "loop_20261202-173757-125fail-mix50_s0"],
          "C": [None, "loop_20261126-020831-15fail_s0", "policy-C-r2", "loop_20261203-165202-62fail-mix50_s1",
                "loop_20261203-213605-22fail-mix50_s1"]}
FIVE = {"A": "loop_20261202-164147-uniform_s", "B": "loop_20261202-173757-125fail-mix50_s",
        "C": "loop_20261203-213605-22fail-mix50_s"}
ROUND_SETS = [("test", "Random held-out scenes (sim)"),
              ("tip_test_check", "Random scenes, real arm's error + gripper check"),
              ("tip_real_check", "The 85 logged real scenes, real arm's error + check")]
# real arm, first tries with --gripper-check (real_runs/*/trials.csv, retries left out), through 2026-12-03
REAL = [("policy-slow", "practice scenes", 10, 36), ("policy-slow", "held-out", 0, 2),
        ("policy-C-r2", "practice scenes", 4, 6), ("policy-C-r2", "held-out", 1, 3)]


def rounds_through_r4(table):
    placed = {}
    for name in ROUND_FILES:
        with open(os.path.join(RES, name)) as f:
            for key, sets in json.load(f)["placed"].items():
                placed.setdefault(key, {}).update(sets)
    def pick(tag):
        if tag is None or tag == "policy-slow":
            return placed["policy-slow"]
        if tag in placed:
            return placed[tag]
        return next(v for k, v in placed.items() if k.startswith("robustbc_" + tag + "_"))

    fig = plt.figure(figsize=(15, 4.6))
    grid = fig.add_gridspec(1, 4, width_ratios=[3, 3, 3, 2.2], wspace=0.28)
    xs_round, x_five = [0, 1, 2, 3, 4], 5.4
    for p, (key, title) in enumerate(ROUND_SETS):
        ax = fig.add_subplot(grid[p])
        base = 100 * placed["policy-slow"][key][0]
        ax.axhline(base, color=COLORS[0], lw=1.2, ls="--", zorder=1)
        for k, (cond, color, name) in enumerate(zip("ABC", ROUND_COLORS, NAMES[1:])):
            ys = [100 * pick(t)[key][0] for t in PICKED[cond]]
            ax.plot(xs_round[:len(ys)], ys, color=color, lw=2, marker="o", ms=6, mec="white", mew=1.5, zorder=3,
                    label=name)
            five = [100 * v[key][0] for kk, v in placed.items() if FIVE[cond] in kk]
            x = x_five + (k - 1) * 0.28
            ax.scatter([x - 0.1] * len(five), five, s=12, color=color, alpha=0.5, lw=0, zorder=2)
            m, sd = sum(five) / len(five), (sum((v - sum(five) / len(five)) ** 2 for v in five) / (len(five) - 1)) ** 0.5
            ax.vlines(x, m - sd, m + sd, color=color, lw=2, zorder=3)
            ax.plot(x, m, "o", color=color, ms=6, mec="white", mew=1.5, zorder=4)
            for r, (t, y) in enumerate(zip(PICKED[cond], ys)):
                table.append(["accuracy_rounds_r4", r, cond, key, f"{y:.1f}", f"{100 * pick(t)[key][1]:.1f}",
                              pick(t)[key][2]])
            table.append(["accuracy_rounds_r4", "5 copies", cond, key, f"{m:.1f}", f"sd {sd:.1f}", len(five)])
        ax.axvline(4.7, color=GRID, lw=1)
        ax.set_xticks(xs_round + [x_five], ["Start", "R1", "R2", "R3", "R4", "5 copies\nmean ± sd"])
        ax.set_xlim(-0.4, 6.0)
        ax.set_title(title, fontsize=9.5, loc="left")
        style(ax)
        ax.text(4.6, base + 1.5, f"policy-slow {base:.0f}", fontsize=7, color=TEXT2, ha="right")
        if p == 0:
            ax.set_ylabel("Success rate: vial placed (%)")
    ax = fig.add_subplot(grid[3])
    labels = [f"{pol.replace('policy-', '')}\n{kind.replace(' scenes', '')}" for pol, kind, _, _ in REAL]
    vals = [100 * s / n for _, _, s, n in REAL]
    colors = [COLORS[0] if pol == "policy-slow" else COLORS[3] for pol, _, _, _ in REAL]
    ax.bar(range(len(REAL)), vals, 0.6, color=colors)
    for i, (_, _, s, n) in enumerate(REAL):
        ax.text(i, vals[i] + 1.5, f"{s}/{n}", ha="center", fontsize=8, color=TEXT2)
        table.append(["accuracy_rounds_r4", "real arm", REAL[i][0], REAL[i][1], f"{vals[i]:.1f}", "", n])
    ax.set_xticks(range(len(REAL)), labels, fontsize=7.5)
    ax.set_title("Real arm, first tries with the check", fontsize=9.5, loc="left")
    ax.set_xlabel("policy, scenes", fontsize=8, color=TEXT2)
    style(ax)
    handles, names = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, names, frameon=False, loc="upper left", bbox_to_anchor=(0.05, 1.0), ncol=3, fontsize=9)
    fig.text(0.01, 0.01, "Rounds: the copy each round picked (best of its copies on validation scenes). A and B were not "
             "retrained after round 2. R3 trained on all 62 real failures, R4 on the 22 the fixed triage keeps. Right of the "
             "line:\n5 copies per condition (A, B: round-2 data; C: round-4 data), dots = copies. Intervals on single points: "
             "about ±4.5 (left), ±6 (middle), ±10 (right sim panel).\nReal arm: 2026-11-25 .. 12-03, small counts, "
             "different days and scenes.", fontsize=7.5, color=TEXT2)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.84, bottom=0.24)
    fig.savefig(os.path.join(OUT, "accuracy_rounds_r4.png"), dpi=200)


def main():
    found = sorted(glob.glob(os.path.join(ROOT, "runs", "compare_*.json")))
    seven = [f for f in found if len(json.load(open(f))["policies"]) == 7]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--r1", default=os.path.join(ROOT, "runs", "compare_20261126-071537.json"),
                        help="round 1 compare_*.json")
    parser.add_argument("--r2", default=os.path.join(ROOT, "runs", "compare_20261202-193948.json"),
                        help="round 2 compare_*.json")
    parser.add_argument("--rounds", default=seven[-1] if seven else None,
                        help="compare_*.json of policy-slow + round-1 A, B, C + round-2 A, B, C (same scenes)")
    args = parser.parse_args()
    os.makedirs(OUT, exist_ok=True)
    r1, r2 = load(args.r1), load(args.r2)
    table = []
    round2_compare(r2, table)
    rounds_change(r1, r2, table)
    real_arm(table)
    if args.rounds:
        series = load_rounds(args.rounds)
        sim2real2sim_rounds(series, series["C"][0]["real_C"][2], table)
        accuracy_rounds(series, table)
    if all(os.path.exists(os.path.join(RES, name)) for name in ROUND_FILES):
        rounds_through_r4(table)
    with open(os.path.join(OUT, "figures_data.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["figure", "round", "policy", "set", "value", "ci95", "n"])
        w.writerows(table)
    print(f"round 1: {args.r1}\nround 2: {args.r2}\nrounds: {args.rounds}\n-> {OUT}")


if __name__ == "__main__":
    main()
