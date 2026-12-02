"""After a gripper change: how the jaws now sit on the wrist-roll horn, from the wall camera and hand-held touches.

    cd lift
    uv run python tip_board.py spots --camera 0                 # arm out of the way: camera pose + numbered spots
    uv run python tip_board.py read 3 --port COM10 --camera 0   # arm limp, closed jaw tips held on spot 3
    uv run python tip_board.py fit                              # where the jaw tip is on the gripper
    uv run python tip_board.py fit --save                       # ... saved to gripper_tip.json (the check uses it)
    uv run python tip_board.py clear                            # forget the readings (keeps the spots)

Why (2026-12-01, ledger session 19): the gripper was rebuilt (blue standard jaw) and the gripper check's corrections
jumped 3-4 cm. The wrist FidEx board sits on the wrist (body "wrist"); the check finds the jaw tip from it through the
model's tip (site gripperframe), which matched the old black jaw. The tip is close to the wrist-roll axis, so the
gripper going back on the horn at another angle moves it only mm (sim: 23 deg -> 3-5 mm); a jaw whose tip is
elsewhere moves it cm. So this measures the tip itself: its position in the gripper's frame (3 numbers), saved to
lift/gripper_tip.json, which real_place.seen_tip then uses. The servos' own tip (forward kinematics, the policy's)
is left as it is: the check corrects the aim by seen - believed, so only the seen tip has to be right.

How: `spots` solves the camera's pose at 1280x720 from the table board (lift/table_board.json) with nothing in the
way, keeps it for the session, and numbers the spots to touch: the base board's 4 outer corners, and the corners of
any other DICT_4X4_50 marker lying on the mat (e.g. aruco.png, id 0) found on the mat plane. `read N`: the arm limp
(torque off: this only reads), the jaws closed, the point between the jaw tips held on spot N; it reads the joints
(read-only bus) and the wall frame (the wrist board's markers). `fit`: for each reading, the wrist's pose from its
board (PnP), the gripper turned by the wrist-roll reading, and the tip point in the gripper's frame that puts every
reading's tip on its spot (linear least squares). It also prints the servos' own tip error (forward kinematics alone)
for comparison. Nothing here moves the arm.
"""
import argparse
import glob
import json
import os
import shutil
import sys
import time

import cv2
import mujoco
import numpy as np

import fidex_so101 as fidex
import real
import vision
from so101 import scene

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "tip_board")
SESSION, READINGS = os.path.join(OUT, "session.json"), os.path.join(OUT, "readings.json")
RES = (1280, 720)                       # the gripper check's resolution: FidEx markers ~30 px here
INTRINSICS = "wall_720.json"           # the C920's lens at 1280x720 (2026-11-23)
TABLE_IDS = {2, 3, 4, 5}               # the base board (table_board.json)
LOOSE = {0: scene.MAT_TOP, 1: scene.MAT_TOP + scene.RACK_H}   # loose markers: id -> the plane it lies on


def camera_at_720():
    return fidex.wall_camera(RES, INTRINSICS if os.path.exists(os.path.join(HERE, INTRINSICS)) else None)


def frames(camera, n):
    cap = vision.open_camera(camera, *RES)
    try:
        got = [vision.grab(cap) for _ in range(n)]
    finally:
        cap.release()
    if got[0].shape[1] != RES[0]:
        sys.exit(f"camera {camera} gave {got[0].shape[1]} px wide frames, not {RES[0]}: is it the wall camera?")
    return got


def on_plane(cam, pixel, z):
    """The world point on the horizontal plane at height z seen at this pixel."""
    ray = cv2.undistortPoints(np.array([[pixel]], float), cam["K"], cam["dist"]).ravel()
    R, t = np.asarray(cam["R"]), np.ravel(cam["t"])
    origin, direction = -R.T @ t, R.T @ np.r_[ray, 1.0]
    return origin + direction * (z - origin[2]) / direction[2]


def describe(xyz):
    fwd, left = 100 * (np.asarray(xyz)[:2] - real.PAN_XY)
    return f"{fwd:5.1f} fwd {left:+5.1f} left {100 * xyz[2]:+4.1f} up (cm)"


def cmd_spots(args):
    os.makedirs(OUT, exist_ok=True)
    base = camera_at_720()
    imgs = frames(args.camera, 20)
    poses = [p for p in (vision.table_pose(img, base) for img in imgs) if p is not None]
    if not poses:
        sys.exit("the table board (beside the robot's base) isn't seen: uncover it, arm out of the way, try again")
    R = np.median([p["R"] for p in poses], axis=0)
    u, _, vt = np.linalg.svd(R)
    cam = {**base, "R": u @ vt, "t": np.median([np.ravel(p["t"]) for p in poses], axis=0)}
    board = {int(k): np.array(v) for k, v in json.load(open(vision.TABLE_JSON))["corners"].items()}
    allc = np.concatenate(list(board.values()))
    spots = []                                           # the board's 4 outer corners: extremes of fwd +- left
    for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
        spots.append(("base board corner", allc[np.argmax(sx * allc[:, 0] + sy * allc[:, 1])]))
    corners, ids, _ = vision.DETECTOR.detectMarkers(cv2.cvtColor(imgs[-1], cv2.COLOR_BGR2GRAY))
    for i, c in ([] if ids is None else zip(ids.ravel(), corners)):
        if int(i) in LOOSE:
            for k, pixel in enumerate(c.reshape(4, 2)):
                spots.append((f"marker {int(i)} corner {k + 1}", on_plane(cam, pixel, LOOSE[int(i)])))
    picture = imgs[-1].copy()
    for n, (name, xyz) in enumerate(spots, 1):
        p = tuple(vision.project(cam, [xyz])[0].astype(int))
        cv2.circle(picture, p, 7, (0, 0, 255), 2)
        cv2.putText(picture, str(n), (p[0] + 8, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
    cv2.imwrite(os.path.join(OUT, "spots.jpg"), picture)
    json.dump({"when": time.strftime("%Y-%m-%d %H:%M"), "frames": len(poses), "R": cam["R"].tolist(),
               "t": cam["t"].tolist(), "K": np.asarray(cam["K"]).tolist(), "dist": np.ravel(cam["dist"]).tolist(),
               "spots": [{"n": n, "name": name, "xyz": np.asarray(xyz).tolist()} for n, (name, xyz) in enumerate(spots, 1)]},
              open(SESSION, "w"), indent=1)
    print(f"camera pose from the table board ({len(poses)}/20 frames); spots (picture: {os.path.join(OUT, 'spots.jpg')}):")
    for n, (name, xyz) in enumerate(spots, 1):
        print(f"  {n}: {name:22s} {describe(xyz)}")


def session():
    if not os.path.exists(SESSION):
        sys.exit("no session: run `tip_board.py spots --camera N` first (arm out of the way)")
    s = json.load(open(SESSION))
    cam = {"R": np.array(s["R"]), "t": np.array(s["t"]), "K": np.array(s["K"]), "dist": np.array(s["dist"])}
    return s, cam


def wrist_markers(img, rig):
    found = fidex.detect(img, rig)
    return {i: px for i, px in found.items() if rig["markers"][i][0] == "wrist"}


def cmd_read(args):
    from touch_cam import read_joints
    s, cam = session()
    spot = next((sp for sp in s["spots"] if sp["n"] == args.spot), None)
    if spot is None:
        sys.exit(f"no spot {args.spot}: the spots are 1-{len(s['spots'])} (tip_board/spots.jpg)")
    raw, q = read_joints(args.port, args.id)            # read-only; exits if torque is on
    rig = fidex.make_rig()
    imgs = frames(args.camera, 5)
    best = max(imgs, key=lambda img: len(wrist_markers(img, rig)))
    seen = wrist_markers(best, rig)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    cv2.imwrite(os.path.join(OUT, f"{stamp}_spot{args.spot}.jpg"), best)
    print(f"spot {args.spot} ({spot['name']}, {describe(spot['xyz'])}): wrist board {len(seen)} markers")
    if len(seen) < 2:
        print("  too few wrist-board markers: turn the wrist so its board faces the wall camera, then read again")
        return
    readings = json.load(open(READINGS)) if os.path.exists(READINGS) else []
    readings.append({"spot": args.spot, "xyz": spot["xyz"], "time": stamp, "raw": raw.tolist(), "q": q.tolist(),
                     "pixels": {str(i): px.tolist() for i, px in seen.items()}})
    json.dump(readings, open(READINGS, "w"), indent=1)
    servo_tip = real.Kin()(q)[0]
    board_tip, rms = tip_from_board(q, seen, cam, rig)
    print(f"  servos' tip - spot: {offset(servo_tip, spot['xyz'])}")
    print(f"  board's tip - spot (the model's tip, as the old black jaw): {offset(board_tip, spot['xyz'])}  "
          f"(board fit {rms:.1f} px)")
    print(f"  saved: {len(readings)} readings")


def offset(a, b):
    d = 100 * (np.asarray(a) - np.asarray(b))
    return f"{np.linalg.norm(d):4.1f} cm ({d[0]:+.1f} fwd {d[1]:+.1f} left {d[2]:+.1f} up)"


_DATA = {}
TIP_JSON = os.path.join(HERE, "gripper_tip.json")     # the fitted tip (gripper frame); real_place.seen_tip reads it


def model_tip():
    """The model's jaw tip (site gripperframe) in the gripper body's frame: what the old black jaw matched."""
    model = real.MODEL
    data = _DATA.setdefault("d", mujoco.MjData(model))
    mujoco.mj_kinematics(model, data)
    g = model.body("gripper").id
    return (data.site_xpos[model.site("gripperframe").id] - data.xpos[g]) @ data.xmat[g].reshape(3, 3)


def gripper_in_wrist(q):
    """(R, o): the gripper body's frame in the wrist body's frame at wrist roll q[4]."""
    model = real.MODEL
    data = _DATA.setdefault("d", mujoco.MjData(model))
    data.qpos[:6] = q[:6]
    mujoco.mj_kinematics(model, data)
    w, g = model.body("wrist").id, model.body("gripper").id
    Rw = data.xmat[w].reshape(3, 3)
    return Rw.T @ data.xmat[g].reshape(3, 3), Rw.T @ (data.xpos[g] - data.xpos[w])


def wrist_pose(seen, cam, rig):
    """(R, o, rms px): the wrist body's pose in the world from its board's markers in one frame (PnP)."""
    ids = sorted(seen, key=int)
    local = np.concatenate([rig["markers"][int(i)][2] for i in ids])          # corners in the wrist body's frame
    pixels = np.concatenate([np.asarray(seen[i], float) for i in ids])
    ok, rvec, tvec = cv2.solvePnP(local, pixels, cam["K"], cam["dist"], flags=cv2.SOLVEPNP_SQPNP)
    rvec, tvec = cv2.solvePnPRefineLM(local, pixels, cam["K"], cam["dist"], rvec, tvec)
    err = cv2.projectPoints(local, rvec, tvec, cam["K"], cam["dist"])[0].reshape(-1, 2) - pixels
    R_cam, t_cam = np.asarray(cam["R"]), np.ravel(cam["t"])
    return (R_cam.T @ cv2.Rodrigues(rvec)[0], R_cam.T @ (tvec.ravel() - t_cam),
            float(np.sqrt(np.mean(np.sum(err ** 2, axis=1)))))


def tip_from_board(q, seen, cam, rig, tip=None):
    """(The jaw tip in the world from the wrist board's pose in this frame, the board fit's rms in px). tip: the tip
    in the gripper's frame (default: the model's)."""
    Rw, ow, rms = wrist_pose(seen, cam, rig)
    Rg, og = gripper_in_wrist(q)
    return Rw @ (Rg @ (model_tip() if tip is None else tip) + og) + ow, rms


def cmd_fit(args):
    s, cam = session()
    readings = json.load(open(READINGS)) if os.path.exists(READINGS) else []
    if len(readings) < 2:
        sys.exit(f"{len(readings)} readings: take at least 2 (better 4+, different spots)")
    rig = fidex.make_rig()
    rows = [(np.array(r["q"]), {int(k): np.array(v) for k, v in r["pixels"].items()}, np.array(r["xyz"]), r["spot"])
            for r in readings]

    # tip_world = Rw (Rg tip + og) + ow is linear in the tip (gripper frame): least squares over every reading
    A, b = [], []
    for q, seen, xyz, _ in rows:
        Rw, ow, _ = wrist_pose(seen, cam, rig)
        Rg, og = gripper_in_wrist(q)
        A.append(Rw @ Rg)
        b.append(xyz - Rw @ og - ow)
    tip = np.linalg.lstsq(np.concatenate(A), np.concatenate(b), rcond=None)[0]
    before = np.array([tip_from_board(q, seen, cam, rig)[0] - xyz for q, seen, xyz, _ in rows])
    after = np.array([tip_from_board(q, seen, cam, rig, tip)[0] - xyz for q, seen, xyz, _ in rows])
    servo = np.array([real.Kin()(q)[0] - xyz for q, _, xyz, _ in rows])
    rms = lambda e: 100 * float(np.sqrt(np.mean(np.sum(e ** 2, axis=1))))
    print(f"{len(rows)} readings. Tip - spot, cm (fwd, left, up):")
    print(f"  {'spot':>4s}  {'servos alone':>20s}  {'board, model tip':>20s}  {'board, fitted tip':>20s}")
    for (_, _, _, n), a, c, d in zip(rows, servo, before, after):
        fmt = lambda e: "{:+5.1f} {:+5.1f} {:+5.1f}".format(*(100 * e))
        print(f"  {n:4d}  {fmt(a):>20s}  {fmt(c):>20s}  {fmt(d):>20s}")
    print(f"  rms   servos {rms(servo):.1f} cm | board + model tip {rms(before):.1f} cm | board + fitted tip "
          f"{rms(after):.1f} cm")
    moved = 100 * (tip - model_tip())
    print(f"the jaw tip sits {np.linalg.norm(moved):.1f} cm from the model's, in the gripper's frame "
          f"({moved[0]:+.1f}, {moved[1]:+.1f}, {moved[2]:+.1f} cm)")
    if len(rows) < 4:
        print("fewer than 4 readings: take more (different spots, different wrist turns) before saving")
    if args.save:
        if os.path.exists(TIP_JSON):
            shutil.copy(TIP_JSON, TIP_JSON.replace(".json", f".before-{time.strftime('%Y%m%d-%H%M%S')}.json"))
        json.dump({"tip_in_gripper": tip.tolist(), "model_tip": model_tip().tolist(), "when": time.strftime("%Y-%m-%d %H:%M"),
                   "readings": len(rows), "rms_cm": round(rms(after), 2), "rms_model_cm": round(rms(before), 2),
                   "why": "gripper rebuilt 2026-12-01 (blue standard jaw): the tip the wrist board predicts moved"},
                  open(TIP_JSON, "w"), indent=1)
        print(f"saved {TIP_JSON}: the gripper check (real_place.seen_tip) now uses this tip")


def cmd_clear(args):
    for path in [READINGS] + glob.glob(os.path.join(OUT, "*_spot*.jpg")):
        if os.path.exists(path):
            os.remove(path)
    print("readings cleared (the session's camera pose and spots are kept)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("spots")
    p.add_argument("--camera", type=int, default=0)
    p = sub.add_parser("read")
    p.add_argument("spot", type=int)
    p.add_argument("--port", required=True)
    p.add_argument("--id", default="lab_follower")
    p.add_argument("--camera", type=int, default=0)
    p = sub.add_parser("fit")
    p.add_argument("--save", action="store_true")
    sub.add_parser("clear")
    args = parser.parse_args()
    {"spots": cmd_spots, "read": cmd_read, "fit": cmd_fit, "clear": cmd_clear}[args.cmd](args)


if __name__ == "__main__":
    main()
