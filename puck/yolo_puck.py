"""YOLO keypoint detector for the puck: one point, the middle of its top face (as lift_and_place/yolo_vial.py, one
point instead of two). run_real.py uses yolo/puck.pt when it exists, else the colour detector.

    cd puck
    uv run --no-sync python yolo_puck.py capture        # live: a frame every 0.5 s while you move the puck about (q stops)
    uv run --no-sync python yolo_puck.py label          # click through them (resumable): ~1 s a frame
    uv run --no-sync python yolo_puck.py train          # CPU, ~45-60 min -> yolo/puck.pt
    uv run --no-sync python yolo_puck.py check          # held-out frames: pixel error and misses

Capture (aim for 300+ frames over a few runs): the puck everywhere on BOTH halves, against the band, under and beside
the jaw (move the arm by hand, torque off), sliding (flick it), a few with no puck. Same camera and lighting as runs.

Labeling: the window starts on the last click (frames in a row look alike)
    right already          Enter (or Space)
    fix it                 left-click the middle of the puck's top face, Enter
    no puck in view        n      (a negative example)
    useless frame          x      (dropped)
    back one               b
    quit (saved)           q
"""
import argparse
import os
import sys
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "..", "lift"))
import vision  # noqa: E402

cv2 = vision.cv2
ROOT = os.path.join(HERE, "yolo")
FRAMES, LABELS = os.path.join(ROOT, "frames"), os.path.join(ROOT, "labels")
WEIGHTS = os.path.join(ROOT, "puck.pt")
BOX = 24  # px half-size of the training box around the point (the puck is ~15-25 px radius at 1280x720)


def capture(args):
    os.makedirs(FRAMES, exist_ok=True)
    cap, run, n = vision.open_camera(args.camera, 1280, 720), time.strftime("%Y%m%d-%H%M%S"), 0
    for _ in range(10):  # auto exposure settles
        cap.read()
    last = 0
    while True:
        ok, img = cap.read()
        if not ok:
            continue
        if time.time() - last > args.every:
            cv2.imwrite(os.path.join(FRAMES, f"{run}_{n:04d}.jpg"), img)
            n, last = n + 1, time.time()
        cv2.imshow("capture (q stops)", cv2.putText(img.copy(), f"{n} saved", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                                                     (0, 0, 255), 2))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    print(f"{n} frames -> {FRAMES}")


def write_label(path, size, p):
    """YOLO pose line: class, box (centre, size), 1 keypoint (x, y, visible), as fractions; empty file = no puck."""
    if p is None:
        open(path, "w").close()
        return
    w, h = size
    with open(path, "w") as f:
        f.write(f"0 {p[0] / w:.6f} {p[1] / h:.6f} {2 * BOX / w:.6f} {2 * BOX / h:.6f} {p[0] / w:.6f} {p[1] / h:.6f} 2\n")


def read_label(path, size):
    v = open(path).read().split()
    return np.array(v[5:7], float) * size if v else None


def label(args):
    import matplotlib
    import matplotlib.pyplot as plt
    matplotlib.rcParams["keymap.back"] = []
    matplotlib.rcParams["keymap.quit"] = []
    os.makedirs(LABELS, exist_ok=True)
    dropped_file = os.path.join(ROOT, "dropped.txt")
    dropped = set(open(dropped_file).read().split()) if os.path.exists(dropped_file) else set()
    names = sorted(os.path.splitext(f)[0] for f in os.listdir(FRAMES))
    todo = [n for n in names if n not in dropped and not os.path.exists(os.path.join(LABELS, n + ".txt"))]
    print(f"{len(names) - len(todo)} done, {len(todo)} to go")
    st = {"i": 0, "p": None, "history": []}
    fig, ax = plt.subplots(figsize=(14, 8))
    fig.subplots_adjust(0, 0, 1, 0.95)

    def show():
        if st["i"] >= len(todo):
            print("all labelled")
            plt.close(fig)
            return
        st["img"] = cv2.imread(os.path.join(FRAMES, todo[st["i"]] + ".jpg"))
        draw()

    def draw():
        ax.clear()
        ax.imshow(cv2.cvtColor(st["img"], cv2.COLOR_BGR2RGB))
        ax.axis("off")
        if st["p"] is not None:
            ax.plot(*st["p"], "o", ms=14, mfc="none", mec="lime", mew=2)
        ax.set_title(f"{len(names) - len(todo) + st['i']}/{len(names)}  click the puck's middle | Enter ok, n no puck, "
                     f"x drop, b back, q quit", fontsize=10)
        fig.canvas.draw_idle()

    def click(event):
        if event.inaxes is ax and not fig.canvas.toolbar.mode and event.button == 1:
            st["p"] = np.array([event.xdata, event.ydata])
            draw()

    def key(event):
        if st["i"] >= len(todo):
            return
        name = todo[st["i"]]
        path, size = os.path.join(LABELS, name + ".txt"), st["img"].shape[1::-1]
        if event.key in ("enter", " "):
            if st["p"] is None:
                print("  click the puck first (or n / x)")
                return
            write_label(path, size, st["p"])
        elif event.key == "n":
            write_label(path, size, None)
        elif event.key == "x":
            dropped.add(name)
            open(dropped_file, "a").write(name + "\n")
        elif event.key == "b" and st["history"]:
            st["i"] = st["history"].pop()
            prev = os.path.join(LABELS, todo[st["i"]] + ".txt")
            if os.path.exists(prev):
                os.remove(prev)
            show()
            return
        elif event.key == "q":
            plt.close(fig)
            return
        else:
            return
        st["history"].append(st["i"])
        st["i"] += 1
        show()

    fig.canvas.mpl_connect("button_press_event", click)
    fig.canvas.mpl_connect("key_press_event", key)
    show()
    plt.show()


def split(name):
    """Held out by 20-frame block (neighbouring frames look alike): ~1 block in 6 is validation."""
    run, i = name.rsplit("_", 1)
    return "val" if zlib.crc32(f"{run}_{int(i) // 20}".encode()) % 6 == 0 else "train"


def train(args):
    import shutil
    from ultralytics import YOLO
    data = os.path.join(ROOT, "data")
    shutil.rmtree(data, ignore_errors=True)
    for f in sorted(os.listdir(LABELS)):
        name, part = os.path.splitext(f)[0], split(os.path.splitext(f)[0])
        for kind, src, ext in (("images", FRAMES, ".jpg"), ("labels", LABELS, ".txt")):
            os.makedirs(os.path.join(data, kind, part), exist_ok=True)
            shutil.copy(os.path.join(src, name + ext), os.path.join(data, kind, part, name + ext))
    yaml = os.path.join(ROOT, "data.yaml")
    with open(yaml, "w") as f:
        f.write(f"path: {data}\ntrain: images/train\nval: images/val\nnames: {{0: puck}}\nkpt_shape: [1, 3]\nflip_idx: [0]\n")
    # ponytail: CPU (MPS crashed in ultralytics' box assigner for the vial). 960 px: the puck is small at 640
    result = YOLO(args.init).train(data=yaml, epochs=args.epochs, imgsz=960, batch=8, device="cpu",
                                   project=os.path.join(ROOT, "runs"), name="puck", exist_ok=True,
                                   degrees=5, hsv_v=0.5, mosaic=0.5, plots=False, verbose=False)
    shutil.copy(os.path.join(result.save_dir, "weights", "best.pt"), WEIGHTS)
    print(f"-> {WEIGHTS}")


_model = []


def points(img, conf=0.4):
    """Every puck YOLO sees: [(pixel x, y, confidence)], most confident first."""
    if not _model:
        from ultralytics import YOLO
        _model.append(YOLO(WEIGHTS))
    r = _model[0].predict(img, imgsz=960, conf=conf, verbose=False)[0]
    if r.keypoints is None or len(r.boxes) == 0:
        return []
    k, c = r.keypoints.xy[:, 0].cpu().numpy(), r.boxes.conf.cpu().numpy()
    return [(*k[i], c[i]) for i in np.argsort(-c)]


def check(args):
    names = [os.path.splitext(f)[0] for f in sorted(os.listdir(LABELS)) if split(os.path.splitext(f)[0]) == "val"]
    err, missed, false, t = [], 0, 0, []
    for name in names:
        img = cv2.imread(os.path.join(FRAMES, name + ".jpg"))
        truth = read_label(os.path.join(LABELS, name + ".txt"), img.shape[1::-1])
        t0 = time.time()
        found = points(img)
        t.append(time.time() - t0)
        if truth is None:
            false += bool(found)
        elif not found:
            missed += 1
        else:
            err.append(np.linalg.norm(np.array(found[0][:2]) - truth))
    e = np.array(err) if err else np.array([np.nan])
    print(f"{len(names)} held-out frames: error {np.median(e):.1f} px median / {np.percentile(e, 90):.1f} p90; missed "
          f"{missed}; puck seen where there is none {false}; {1000 * np.median(t[1:] or t):.0f} ms a frame")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["capture", "label", "train", "check"])
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--every", type=float, default=0.5, help="capture: seconds between saved frames")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--init", default=os.path.join(HERE, "..", "lift_and_place", "yolo11n-pose.pt"))
    args = p.parse_args()
    {"capture": capture, "label": label, "train": train, "check": check}[args.cmd](args)
