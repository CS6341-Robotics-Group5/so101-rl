"""YOLO keypoint detector for the lying vial: two points, the middle of the blue cap and the middle of the bottom end.
A drop-in for vision.detect_vial (real_place.py --yolo). Plain script.

    cd lift_and_place
    uv run --no-sync python yolo_vial.py frames          # wall-video frames -> yolo/frames/ (~230 jpgs)
    uv run --no-sync python yolo_vial.py label           # click through them (window; resumable): ~15 min
    uv run --no-sync python yolo_vial.py train           # ~30-40 min on the Mac's CPU -> yolo/vial.pt
    uv run --no-sync python yolo_vial.py check           # held-out frames: YOLO vs the colour detector, in pixels

Labeling (the window shows a guess from the colour detector: blue dot = cap, red x = bottom end):
    guess right            Enter (or Space)
    fix it                 left-click the cap's middle, right-click (two-finger tap) the bottom end's middle, Enter
    no vial on the mat     n   (held in the jaws, off screen: saved as "nothing here", which teaches it too)
    useless frame          x   (blurred, half hidden: dropped)
    back one               b
    quit (saved)           q   (run `label` again to carry on)
Zoom with the toolbar's magnifier if a click needs precision; press the magnifier again before clicking points.

Why keypoints, not a box: the policy needs the vial's centre and direction. The colour blob's centre and its "cap
end" are what slip on real frames (lighting, vial beside the rack, the arm in view); two labelled points give both
directly. Pixels -> mat: each point's ray meets the plane at the vial axis' height (LYING_Z), as detect_vial's
top-down map does. ponytail: the cap point is the cap's visible middle, slightly above the axis (same bias as the
colour detector); fit a height per point if check shows a steady offset.

Install note: ultralytics is installed with `uv pip install --no-deps ultralytics==8.3.200 ultralytics-thop polars==1.31.0 scipy`
(its own opencv-python would clash with the project's opencv-python-headless). `uv sync` removes it: reinstall.
"""
import argparse
import glob
import os
import sys
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "..", "lift"))
import vision  # noqa: E402
from so101 import scene  # noqa: E402

cv2 = vision.cv2
ROOT = os.path.join(HERE, "yolo")
FRAMES, LABELS = os.path.join(ROOT, "frames"), os.path.join(ROOT, "labels")
WEIGHTS = os.path.join(ROOT, "vial.pt")
CAP_C = scene.VIAL_L / 2 + 0.0083      # vial centre -> cap middle along the axis (m), as real_place.CAP_C
BASE_C = scene.VIAL_L / 2              # vial centre -> bottom end
AT = (0.0, 0.15)                       # where in each wall video to take frames: parked, and the arm on its way in


def frames(args):
    """Two frames from each wall video (not the wrist ones) into yolo/frames/<run>_<ep>_<k>.jpg."""
    os.makedirs(FRAMES, exist_ok=True)
    videos = sorted(v for v in glob.glob(os.path.join(HERE, "real_runs", "*", "ep*.mp4")) if "wrist" not in v)
    n = 0
    for video in videos:
        cap = cv2.VideoCapture(video)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        run, ep = os.path.basename(os.path.dirname(video)), os.path.splitext(os.path.basename(video))[0]
        for k, at in enumerate(AT):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(at * count) + 2)   # +2: skip a first frame still auto-exposing
            ok, img = cap.read()
            if ok:
                cv2.imwrite(os.path.join(FRAMES, f"{run}_{ep}_{k}.jpg"), img)
                n += 1
    print(f"{n} frames from {len(videos)} videos -> {FRAMES}")


def guess(img):
    """The colour guess in pixels: (cap middle, bottom end) or None. Blue blob = cap; the bright blob touching it =
    body; the bottom end is the body's far end along the blob's long axis."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    cap = cv2.morphologyEx(cv2.inRange(hsv, vision.CAP_LO, vision.CAP_HI), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, cents = cv2.connectedComponentsWithStats(cap)
    blobs = [i for i in range(1, n) if 20 <= stats[i, cv2.CC_STAT_AREA] <= 4000]
    if not blobs:
        return None
    i = max(blobs, key=lambda b: stats[b, cv2.CC_STAT_AREA])
    body = ((hsv[..., 2] > vision.BODY_V) & (hsv[..., 1] < vision.BODY_S)).astype(np.uint8)
    both = cv2.morphologyEx(body | (labels == i).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    _, lab2 = cv2.connectedComponents(both)
    cap_pt = cents[i]
    blob = lab2 == lab2[int(cap_pt[1]), int(cap_pt[0])]
    ys, xs = np.nonzero(blob)
    if len(xs) < 50 or len(xs) > 20000:        # body merged with a wall / the mat glare: just the cap
        return cap_pt, None
    pts = np.c_[xs, ys].astype(float)
    axis = np.linalg.eigh(np.cov(pts.T))[1][:, -1]
    along = (pts - cap_pt) @ axis
    if np.median(along) < 0:                   # point the axis from the cap toward the body
        axis, along = -axis, -along
    return cap_pt, pts[along >= np.quantile(along, 0.97)].mean(axis=0)


def write_label(path, size, cap, base):
    """YOLO pose line: class, box (centre, size), 2 keypoints (x, y, visible), all as fractions of the image."""
    if cap is None:
        open(path, "w").close()                # nothing here: an empty label file is a negative example
        return
    w, h = size
    pts = np.array([cap, base])
    pad = 0.3 * np.linalg.norm(pts[0] - pts[1]) + 8          # the vial's width around its axis
    lo, hi = np.clip(pts.min(0) - pad, 0, [w, h]), np.clip(pts.max(0) + pad, 0, [w, h])
    box = [(lo[0] + hi[0]) / 2 / w, (lo[1] + hi[1]) / 2 / h, (hi[0] - lo[0]) / w, (hi[1] - lo[1]) / h]
    kps = [v for p in pts for v in (p[0] / w, p[1] / h, 2)]
    with open(path, "w") as f:
        f.write("0 " + " ".join(f"{v:.6f}" for v in box + kps) + "\n")


def read_label(path, size):
    """(cap, base) pixels from a label file, or None for "no vial"."""
    values = open(path).read().split()
    if not values:
        return None
    k = np.array(values[5:], float).reshape(2, 3)[:, :2] * size
    return k[0], k[1]


def label(args):
    """The click labeler: matplotlib window, one frame at a time, resumable (skips frames already labelled/dropped)."""
    import matplotlib
    import matplotlib.pyplot as plt
    matplotlib.rcParams["keymap.back"] = []    # free b / q / x / n / Enter from the toolbar's shortcuts
    matplotlib.rcParams["keymap.quit"] = []
    os.makedirs(LABELS, exist_ok=True)
    dropped_file = os.path.join(ROOT, "dropped.txt")
    dropped = set(open(dropped_file).read().split()) if os.path.exists(dropped_file) else set()
    names = sorted(os.path.splitext(f)[0] for f in os.listdir(FRAMES))
    todo = [n for n in names if n not in dropped and not os.path.exists(os.path.join(LABELS, n + ".txt"))]
    print(f"{len(names) - len(todo)} done, {len(todo)} to go")
    state = {"i": 0, "cap": None, "base": None, "history": []}
    fig, ax = plt.subplots(figsize=(13, 9.75))
    fig.subplots_adjust(0, 0, 1, 0.95)

    def show():
        if state["i"] >= len(todo):
            print("all labelled")
            plt.close(fig)
            return
        name = todo[state["i"]]
        img = cv2.imread(os.path.join(FRAMES, name + ".jpg"))
        state["img"] = img
        g = guess(img)
        state["cap"], state["base"] = (g if g else (None, None))
        draw()

    def draw():
        ax.clear()
        ax.imshow(cv2.cvtColor(state["img"], cv2.COLOR_BGR2RGB))
        ax.axis("off")
        if state["cap"] is not None:
            ax.plot(*state["cap"], "o", ms=9, mfc="none", mec="cyan", mew=2)
        if state["base"] is not None:
            ax.plot(*state["base"], "x", ms=10, color="red", mew=2)
        done = len(names) - len(todo) + state["i"]
        ax.set_title(f"{done}/{len(names)}  {todo[state['i']]}   left-click cap, right-click bottom end | "
                     f"Enter ok, n no vial, x drop, b back, q quit", fontsize=10)
        fig.canvas.draw_idle()

    def click(event):
        if event.inaxes is not ax or fig.canvas.toolbar.mode:      # zooming / panning: not a label click
            return
        state["cap" if event.button == 1 else "base"] = np.array([event.xdata, event.ydata])
        draw()

    def key(event):
        if state["i"] >= len(todo):
            return
        name = todo[state["i"]]
        path, size = os.path.join(LABELS, name + ".txt"), state["img"].shape[1::-1]
        if event.key in ("enter", " "):
            if state["cap"] is None or state["base"] is None:
                print("  need both points (or n / x)")
                return
            write_label(path, size, state["cap"], state["base"])
        elif event.key == "n":
            write_label(path, size, None, None)
        elif event.key == "x":
            dropped.add(name)
            open(dropped_file, "a").write(name + "\n")
        elif event.key == "b" and state["history"]:
            state["i"] = state["history"].pop()
            prev = todo[state["i"]]
            if os.path.exists(os.path.join(LABELS, prev + ".txt")):
                os.remove(os.path.join(LABELS, prev + ".txt"))
            show()
            return
        elif event.key == "q":
            plt.close(fig)
            return
        else:
            return
        state["history"].append(state["i"])
        state["i"] += 1
        show()

    fig.canvas.mpl_connect("button_press_event", click)
    fig.canvas.mpl_connect("key_press_event", key)
    show()
    plt.show()


def split(name):
    """Held-out by run (not by frame: two frames of one run look alike): ~1 run in 6 is validation."""
    return "val" if zlib.crc32(name.split("_ep")[0].encode()) % 6 == 0 else "train"


def dataset():
    """yolo/data/{images,labels}/{train,val} (copies) and data.yaml for ultralytics."""
    import shutil
    data = os.path.join(ROOT, "data")
    shutil.rmtree(data, ignore_errors=True)
    for f in sorted(os.listdir(LABELS)):
        name = os.path.splitext(f)[0]
        part = split(name)
        for kind, src, ext in (("images", FRAMES, ".jpg"), ("labels", LABELS, ".txt")):
            os.makedirs(os.path.join(data, kind, part), exist_ok=True)
            shutil.copy(os.path.join(src, name + ext), os.path.join(data, kind, part, name + ext))
    yaml = os.path.join(ROOT, "data.yaml")
    with open(yaml, "w") as f:
        # flip_idx [0, 1]: a mirrored image keeps cap = cap (the two points aren't a left/right pair)
        f.write(f"path: {data}\ntrain: images/train\nval: images/val\nnames: {{0: vial}}\n"
                f"kpt_shape: [2, 3]\nflip_idx: [0, 1]\n")
    return yaml


def train(args):
    from ultralytics import YOLO
    import shutil
    import torch
    yaml = dataset()
    # ponytail: CPU. MPS crashes in ultralytics' box assigner (8.3.200: "index out of bounds", 2026-12-03)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    result = YOLO(args.init).train(data=yaml, epochs=args.epochs, imgsz=640, batch=16, device=device,
                                           project=os.path.join(ROOT, "runs"), name="vial", exist_ok=True,
                                           degrees=10, hsv_v=0.5, mosaic=0.5, plots=False, verbose=False)
    shutil.copy(os.path.join(result.save_dir, "weights", "best.pt"), WEIGHTS)
    print(f"-> {WEIGHTS}")


_model = []


def keypoints(img):
    """YOLO's (cap, bottom end) pixels for the most confident vial, or None."""
    if not _model:
        from ultralytics import YOLO
        _model.append(YOLO(WEIGHTS))
    result = _model[0].predict(img, imgsz=640, conf=0.4, verbose=False)[0]
    if result.keypoints is None or len(result.boxes) == 0:
        return None
    best = int(result.boxes.conf.argmax())
    k = result.keypoints.xy[best].cpu().numpy()
    return k[0], k[1]


def on_plane(cam, pixels, z):
    """Pixels -> world points where their rays meet the horizontal plane at height z (lens distortion included)."""
    rays = cv2.undistortPoints(np.asarray(pixels, float).reshape(-1, 1, 2), cam["K"], cam["dist"]).reshape(-1, 2)
    centre = -cam["R"].T @ np.ravel(cam["t"])
    out = []
    for x, y in rays:
        d = cam["R"].T @ np.array([x, y, 1.0])
        out.append(centre + (z - centre[2]) / d[2] * d)
    return np.array(out)


def detect(img, cam, z=vision.LYING_Z):
    """vision.detect_vial's contract: (centre xyz, unit axis toward the cap, info dict: debug picture, cue, size) or None."""
    k = keypoints(img)
    if k is None:
        return None
    cap, base = on_plane(cam, k, z)
    axis = (cap - base) / max(np.linalg.norm(cap - base), 1e-6)
    centre = ((cap - CAP_C * axis) + (base + BASE_C * axis)) / 2
    debug = img.copy()
    cv2.circle(debug, tuple(int(v) for v in k[0]), 6, (255, 255, 0), 2)
    cv2.drawMarker(debug, tuple(int(v) for v in k[1]), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 12, 2)
    length = 1000 * np.linalg.norm(cap - base)
    return centre, axis, {"debug": debug, "cue": "yolo", "length_mm": length, "width_mm": 0.0}   # detect_vial's info


def check(args):
    """Held-out (val) frames: pixel error of YOLO and of the colour guess against the hand labels, and misses."""
    rows = {"yolo": [], "colour": []}
    missed = {"yolo": 0, "colour": 0}
    false = {"yolo": 0, "colour": 0}
    names = [os.path.splitext(f)[0] for f in sorted(os.listdir(LABELS)) if split(f) == "val"]
    for name in names:
        img = cv2.imread(os.path.join(FRAMES, name + ".jpg"))
        truth = read_label(os.path.join(LABELS, name + ".txt"), img.shape[1::-1])
        for who, found in (("yolo", keypoints(img)), ("colour", guess(img))):
            if found is not None and found[1] is None:
                found = None
            if truth is None:
                false[who] += found is not None
            elif found is None:
                missed[who] += 1
            else:
                rows[who].append([np.linalg.norm(found[j] - truth[j]) for j in (0, 1)])
    print(f"{len(names)} held-out frames ({sum(read_label(os.path.join(LABELS, n + '.txt'), (1, 1)) is None for n in names)} without a vial)")
    for who in rows:
        e = np.array(rows[who]) if rows[who] else np.full((1, 2), np.nan)
        print(f"  {who:6s}: cap {np.median(e[:, 0]):.1f} px median / {np.percentile(e[:, 0], 90):.1f} p90, "
              f"bottom end {np.median(e[:, 1]):.1f} / {np.percentile(e[:, 1], 90):.1f}; missed {missed[who]}, "
              f"found a vial where there is none {false[who]}")
    print("  (640x480 wall camera: ~1-1.5 mm per pixel on the mat)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cmd", choices=["frames", "label", "train", "check"])
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--init", default="yolo11n-pose.pt", help="train: starting weights (e.g. a stopped run's last.pt)")
    args = parser.parse_args()
    {"frames": frames, "label": label, "train": train, "check": check}[args.cmd](args)
