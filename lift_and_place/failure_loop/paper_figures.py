"""The report's and slides' plots and photo figures, in one style -> results/figs/paper/ (PDF for the report, PNG for
the slides and README). The behavior cloning diagram there (training.tex) shares the colours; the loop diagram is
../failure_loop_diagram.tex.

    uv run python lift_and_place/failure_loop/paper_figures.py

The photos come from paper_photos.py, which needs the run videos; its output is saved there.

Orange is the real arm, blue is simulation, grey is context. Counts come from the logs: real_progress.py's attempt list,
results/compare_*.json (five-seed test) and the triage labels; nothing is typed in that the repo can compute.
"""
import glob
import json
import os
import statistics

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle

import fail2sim
import real_progress as progress

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "figs", "paper")
RUNS = os.path.join(HERE, "..", "real_runs")
REAL, SIM, GREY = "#E4701D", "#2B6CB0", "#A3A9B1"
INK, SOFT, RULE, TURN = "#222222", "#5F6670", "#E3E6EA", "#4F8A1F"
plt.rcParams.update({
    "font.family": "Arial", "font.size": 8, "pdf.fonttype": 42, "axes.edgecolor": "#C4C9D0", "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": SOFT, "xtick.major.size": 0, "ytick.major.size": 0, "text.color": INK})
WIDTH, PAGE = 3.4, 7.0                         # one column and the full width of the report, inches


def save(fig, name):
    for ext, dpi in (("pdf", 400), ("png", 600)):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=dpi)
    plt.close(fig)


def percent_axis(ax, label=None):
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.yaxis.grid(True, color=RULE, lw=0.7)
    ax.set_axisbelow(True)
    if label:
        ax.set_ylabel(label, labelpad=3)


def photo(ax, img, tag=None, color=INK):
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), interpolation="lanczos")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if tag:
        ax.text(0.03, 0.955, tag, transform=ax.transAxes, va="top", ha="left", color="white", fontsize=7.6,
                fontweight="bold", bbox=dict(boxstyle="round,pad=0.28", fc=color, ec="none"))


def video_frame(folder, i):
    """A frame paper_photos.py saved from a run's recording (the videos are not in git)."""
    return cv2.imread(os.path.join(OUT, f"frame_{folder}_{i}.jpg"))


# ---------------------------------------------------------------- photos

def task():
    """One placement on the real arm (run 20261207-172418, policy-C-r2), from the wall camera's recording."""
    steps = {55: "Approach", 80: "Grasp", 100: "Lift", 224: "Carry", 305: "Lower", 345: "Release"}
    for name, frames, rows in (("task", list(steps), 3), ("task_slide", [55, 80, 224, 345], 2)):
        fig, axes = plt.subplots(rows, 2, figsize=(WIDTH, WIDTH * 0.40 * rows + 0.03 * (rows - 2)))
        for k, (ax, i) in enumerate(zip(axes.ravel(), frames), 1):
            photo(ax, video_frame("20261207-172418", i)[6:418, 125:], f"{k}  {steps[i]}")
        fig.subplots_adjust(0, 0, 1, 1, wspace=0.025, hspace=0.035)
        save(fig, name)


LABEL = dict(fontsize=7.6, fontweight="bold", color="white", bbox=dict(boxstyle="round,pad=0.28", fc=INK, ec="none"))


def check_photo(fig, rect, box=(285, 0, 1170, 720)):
    """The wall camera's view during a grasp check (same run as task), with where the servos put the tip and where it is
    seen. check_points.json: those two points and the board corners in this frame, from real_place.seen_tip()."""
    img = cv2.imread(os.path.join(RUNS, "20261207-172418", "ep000_check_grasp.jpg"))
    with open(os.path.join(OUT, "check_points.json")) as f:
        pts = json.load(f)
    x0, y0, x1, y1 = box
    ax = fig.add_axes(rect)
    photo(ax, img)
    for corners, pad in ((pts["wrist"], 9), (pts["base"], 12)):
        hull = cv2.minAreaRect(np.float32([c for m in corners for c in m]))
        hull = (hull[0], (hull[1][0] + 2 * pad, hull[1][1] + 2 * pad), hull[2])
        ax.add_patch(Polygon(cv2.boxPoints(hull), fill=False, ec=REAL, lw=1.6, joinstyle="round"))
    ax.text(662, 166, "Gripper markers", ha="left", va="center", **LABEL)
    ax.text(994, 611, "Base markers", ha="center", va="center", **LABEL)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    # zoom on the jaw, bottom left
    zx0, zx1, zy0, zy1 = 535, 655, 225, 325
    inset = ax.inset_axes([0.015, 0.018, 0.40, 0.40 * (zy1 - zy0) / (zx1 - zx0) / ((y1 - y0) / (x1 - x0))])
    photo(inset, img)
    inset.set_xlim(zx0, zx1)
    inset.set_ylim(zy1, zy0)
    for s in inset.spines.values():
        s.set_visible(True), s.set_color("white"), s.set_linewidth(1.6)
    ax.add_patch(Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, fill=False, ec="white", lw=0.9))
    (sx, sy), (bx, by) = pts["S"], pts["B"]
    inset.annotate("", (sx, sy), (bx, by), arrowprops=dict(arrowstyle="-", color="white", lw=1.4))
    inset.plot(bx, by, "o", ms=8, mfc="none", mec="white", mew=3.0), inset.plot(bx, by, "o", ms=8, mfc="none", mec=SIM, mew=1.8)
    inset.plot(sx, sy, "o", ms=8, mfc=REAL, mec="white", mew=1.2)
    small = dict(fontsize=6.8, fontweight="bold", color="white", va="center")
    inset.text(bx, by - 13, "Expected tip", ha="center", bbox=dict(boxstyle="round,pad=0.22", fc=SIM, ec="none"), **small)
    inset.text(sx + 8, sy + 15, "Seen tip", ha="left", bbox=dict(boxstyle="round,pad=0.22", fc=REAL, ec="none"), **small)


def check_geometry(fig, rect):
    """How the check works, on the deck's 3D picture (check_scene.jpg; the tip error in it is drawn 1.6 times too large):
    the two things the camera measures, and the correction T' = T + (B - S)."""
    ax = fig.add_axes(rect)
    photo(ax, cv2.imread(os.path.join(OUT, "check_scene.jpg")))
    ax.set_xlim(30, 1554)
    ax.set_ylim(1240, 0)
    for end, c in (((1045, 968), TURN), ((968, 598), REAL)):
        ax.plot(*zip((262, 98), end), color=c, lw=2.2, solid_capstyle="round")
    ax.text(312, 48, "Wall camera", ha="left", va="center", **LABEL)
    ax.plot([935, 946], [440, 556], color=INK, lw=1.0)
    ax.text(880, 436, "Gripper markers", ha="left", va="center", **LABEL)
    ax.text(1061, 1072, "Base markers", ha="center", va="center", **LABEL)
    points = {"S": ((957, 755), (992, 755), REAL), "B": ((911, 709), (870, 676), SIM),
              "T": ((910, 773), (945, 793), INK), "T\u2032": ((866, 729), (799, 729), TURN)}
    for name, (dot, text, c) in points.items():
        ax.text(*text, name, ha="center", va="center", fontsize=6.6, fontweight="bold", color=c,
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none"))
        ax.plot(*dot, "o", ms=3.8, mfc=c, mec="white", mew=0.7)
    # the same four points, larger, in the empty corner
    box = ax.inset_axes([0.615, 0.705, 0.37, 0.28])
    box.add_patch(FancyBboxPatch((0.02, 0.02), 0.96, 0.96, boxstyle="round,pad=0,rounding_size=0.06", fc="white", ec="#C4C9D0", lw=0.8))
    box.set_xlim(0, 1), box.set_ylim(0, 1), box.axis("off")
    S, B, T, d = np.array([0.72, 0.66]), np.array([0.48, 0.86]), np.array([0.48, 0.41]), np.array([-0.24, 0.20])
    box.plot(*zip(B, T), color=GREY, lw=0.9, ls=(0, (2, 2)))
    for start, c in ((S, SOFT), (T, TURN)):
        box.annotate("", start + d, start, arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.4", color=c, lw=1.6, shrinkA=4, shrinkB=4))
    for p, c, name, side in ((S, REAL, "S", 1), (B, SIM, "B", -1), (T, INK, "T", 1), (T + d, TURN, "T\u2032", -1)):
        box.plot(*p, "o", ms=6.5, mfc=c, mec="white", mew=0.8)
        box.text(p[0] + 0.06 * side, p[1], name, color=c, ha="left" if side > 0 else "right", va="center", fontsize=9, fontweight="bold")
    box.text(0.5, 0.15, "T\u2032 = T + (B \u2212 S)", ha="center", va="center", fontsize=8.6, fontweight="bold")


def gripper_check():
    """The check as a drawing and on the real arm, side by side (report); the photo alone (slides)."""
    h = 0.493 * PAGE * 720 / 885
    H = h + 0.20
    fig = plt.figure(figsize=(PAGE, H))
    check_geometry(fig, [0, 1 - h / H, 0.493, h / H])
    check_photo(fig, [0.507, 1 - h / H, 0.493, h / H])
    for x, text in ((0.2465, "(a) Principle"), (0.7535, "(b) On the real arm")):
        fig.text(x, 0.055 / H, text, ha="center", va="center", fontsize=8.2)
    save(fig, "gripper_check")
    fig = plt.figure(figsize=(WIDTH, WIDTH * 720 / 885))
    check_photo(fig, [0, 0, 1, 1])
    save(fig, "gripper_check_slide")


def triage_counts(before="20261208"):
    """Real failures by what ten nudged sim replays did (fail2sim.triage), held-out trials left out."""
    paths = sorted(glob.glob(os.path.join(RUNS, "2026*", "trials_v2.csv")))
    labels = [r["triage"] for r in fail2sim.read_trials(paths) if r["run"] < before]
    return [labels.count(k) for k in ("sim gap", "borderline", "policy weakness")]


def replay(slide=False):
    """A real failure beside the same scene in sim (20261202-135451 ep 0: real "not in slot", sim 9 of 10 placed), and
    what the replays said about all 66 failures through 12-07."""
    counts = triage_counts()
    print("triage:", counts)
    real = video_frame("20261202-135451", -12)
    sim = cv2.imread(os.path.join(OUT, "replay_sim.png"))
    fig = plt.figure(figsize=(WIDTH, 2.75 if slide else 1.98))
    H = 0.493 * WIDTH * 0.75 / fig.get_figheight() if slide else 0.645
    for x, img, tag, c in ((0, real, "Real: failed", REAL), (0.507, sim, "Simulated: placed", SIM)):
        ax = fig.add_axes([x, 1 - H, 0.493, H])
        s = img.shape[1] / 640
        photo(ax, img[int(0 * s):int(480 * s), int(0 * s):int(640 * s)], tag, c)
    ax = fig.add_axes([0, 0.07, 1, 0.255] if slide else [0, 0, 1, 1 - H])
    ax.axis("off")
    if slide:
        fig.text(0.003, 0.425, "66 real failures, replayed in simulation", fontsize=8.6, fontweight="bold", va="center")
    ax.set_xlim(0, sum(counts))
    ax.set_ylim(0, 1)
    left, gap = 0, 0.45
    for n, c, name, ink in zip(counts, (REAL, GREY, SIM), ("Fix the arm", "Borderline", "Retrain"), ("white", INK, "white")):
        ax.add_patch(FancyBboxPatch((left + gap / 2 + 0.25, 0.40), n - gap - 0.5, 0.36, boxstyle="round,pad=0.25,rounding_size=0.5",
                                    mutation_aspect=0.03, fc=c, ec="none"))
        ax.text(left + n / 2, 0.575, str(n), ha="center", va="center", color=ink, fontsize=9, fontweight="bold")
        ax.text(left + (n / 2 if n > 4 else n - 0.3), 0.19, name, ha="center" if n > 4 else "right", va="center", fontsize=7.8)
        left += n
    assert sum(counts) == 66
    save(fig, "replay_slide" if slide else "replay")


# ---------------------------------------------------------------- plots

def learning():
    """Same 50 held-out scenes: best PPO run (place-ledger run 10), the first clone and its PPO fine-tune (run 11)."""
    names, values = ["PPO\nfrom scratch", "Cloned\nexpert", "Cloned, then\nPPO"], [12, 80, 46]
    fig, ax = plt.subplots(figsize=(WIDTH, 1.75))
    for x, v in enumerate(values):
        ax.bar(x, v, width=0.46, color=SIM if x == 1 else GREY, zorder=2)
        ax.text(x, v + 2.5, f"{v}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_xticks(range(3), names)
    ax.set_xlim(-0.6, 2.6)
    percent_axis(ax, "Placed in simulation (%)")
    fig.subplots_adjust(left=0.125, right=0.995, top=0.965, bottom=0.205)
    save(fig, "learning")


def seeds():
    """Five retrained policies per data source (compare_20261204-000852.json): every seed, the mean, and the policy they
    started from. The third test there (modelled tip error) is in the report's text."""
    with open(os.path.join(HERE, "results", "compare_20261204-000852.json")) as f:
        hits = json.load(f)["hits"]
    groups = [("Random\nscenes", "uniform"), ("Sim\nfailures", "125fail"), ("Real\nfailures", "22fail")]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 1.95), sharey=True)
    for ax, key, title in zip(axes, ("test", "real_C"), ("New random scenes", "Scenes near real failures")):
        base = 100 * statistics.mean(hits["policy-slow"][key])
        ax.axhline(base, color=SOFT, lw=1.1, ls=(0, (5, 3)), zorder=1)
        for x, (name, tag) in enumerate(groups):
            ys = [100 * statistics.mean(v[key]) for k, v in hits.items() if tag in k]
            assert len(ys) == 5, (tag, len(ys))
            color = REAL if tag == "22fail" else SIM if tag == "125fail" else "#7C838C"
            ax.plot([x + d for d in (-0.16, -0.08, 0, 0.08, 0.16)], sorted(ys), "o", ms=4.6, mfc=color, mec="white", mew=0.7,
                    alpha=0.75, zorder=3)
            ax.plot([x - 0.3, x + 0.3], [statistics.mean(ys)] * 2, color=INK, lw=2, solid_capstyle="round", zorder=4)
        ax.set_xticks(range(3), [g[0] for g in groups], fontsize=7.4)
        ax.set_xlim(-0.5, 2.5)
        ax.set_title(title, fontsize=8, fontweight="bold", pad=5)
        percent_axis(ax, "Placed in simulation (%)" if key == "test" else None)
        if key == "test":
            ax.text(-0.45, base + 5.5, "Before retraining", fontsize=7, color=SOFT, ha="left", va="center",
                    bbox=dict(fc="white", ec="none", pad=0.8))
    fig.subplots_adjust(left=0.125, right=0.995, top=0.89, bottom=0.185, wspace=0.08)
    save(fig, "seeds")


def real_arm(slide=False):
    """Real-arm success per loop iteration, first completed attempts, with 95 % Wilson intervals.
    The demo session after it (Dec 8-10, 4 of 12) goes in the caption wherever this figure is used."""
    rows = progress.attempts()
    stages = [("First\npolicies", *progress.EARLY),
              ("+ gripper\ncheck", *progress.tally(rows, "policy-slow")),
              ("+ retraining,\njaw-tip fix", *progress.tally(rows, "policy-C-r2", lambda r: r["folder"] <= progress.FULL_FIX)),
              ("+ calibration\nfix", *progress.tally(rows, "policy-C-r2", lambda r: progress.FULL_FIX < r["folder"] < "20261208"))]
    demo = progress.tally(rows, "policy-C-r2", lambda r: r["folder"] >= "20261208")
    print("real arm:", [(s, n, round(100 * s / n)) for _, s, n in stages], "demo", demo)
    rates = [100 * s / n for _, s, n in stages]
    fig, ax = plt.subplots(figsize=(3.8, 3.8 * 4.875 / 8.64) if slide else (WIDTH, 2.05))
    for x, (_, s, n) in enumerate(stages):
        lo, hi = (100 * b for b in progress.wilson(s, n))
        ax.plot([x, x], [lo, hi], color=REAL, lw=7, alpha=0.20, solid_capstyle="round", zorder=2)
    ax.plot(range(4), rates, color=REAL, lw=2.2, marker="o", ms=7.5, mec="white", mew=1.4, zorder=3)
    for x, (r, (_, s, n)) in enumerate(zip(rates, stages)):
        ax.text(x - 0.12, r + 15, f"{r:.0f}%", fontsize=11, fontweight="bold", ha="right", va="center")
        ax.text(x - 0.12, r + 5.5, f"{s} of {n}", fontsize=7.4, color=SOFT, ha="right", va="center")
    ax.set_xticks(range(4), [s[0] for s in stages])
    ax.set_xlim(-0.62, 3.5)
    percent_axis(ax, "Placed on the real arm (%)")
    fig.subplots_adjust(left=0.125, right=0.995, top=0.975, bottom=0.175)
    save(fig, "real_arm_slide" if slide else "real_arm")


if __name__ == "__main__":
    task(), gripper_check(), learning(), seeds()
    for slide in (False, True):                 # same figures, shaped for the slides' picture frames
        replay(slide), real_arm(slide)
