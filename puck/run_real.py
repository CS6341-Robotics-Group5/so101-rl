"""Sling-puck on the real arm: the sim policy (train.py) with the closed jaw tip as the tool.

The policy moves a tool point in board coordinates (sim.py's frame) at 20 Hz. Here that point is the measured jaw
tip (lift/gripper_tip.json). IK keeps the jaw blade square to the board (hinge along the board's width, as sim.py's
flat tool) and as near vertical as the 5 joints allow. The puck comes from the wall camera (Hough circles).

Setup: the board lengthwise in front of the robot, near inside wall ~10 cm from the base centre (--check says how far
off is fine). The marker strip (board_markers.pdf, --print-markers) cut to 206 mm and pushed into the FAR end, flat on
the floor: its two markers give the board's position and angle, so nothing is measured but --board-floor (once).
Divider in (stock, 34 mm gap). One puck on the robot's half, in front of the band; the other pucks off the board.
The table ArUco board in the camera's view.

    cd puck
    uv run --no-sync python run_real.py --print-markers            # writes board_markers.pdf (print at 100 %)
    uv run --no-sync python run_real.py --check                    # IK over the whole play area, no hardware
    uv run --no-sync python run_real.py --camera-only              # live puck position in board coords, no arm
    uv run --no-sync python run_real.py --port /dev/tty.usbmodem5B901033001
Each shot: Enter -> arm over the board -> up to 6 s of policy -> up and parked. Ctrl-C holds and parks.
"""
import argparse
import json
import os
import sys
import threading
import time

import mujoco
import numpy as np
from PIL import Image
from stable_baselines3 import PPO

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "..", "lift"))
import fidex_so101 as fidex  # noqa: E402
import real  # noqa: E402
import vision  # noqa: E402

import sim  # noqa: E402
import yolo_puck  # noqa: E402
sys.path.append(os.path.join(HERE, "..", "lift_and_place"))
import real_place  # noqa: E402  (seen_tip: the vial's gripper check)

cv2 = vision.cv2
M = real.MODEL
G = M.body("gripper").id
with open(os.path.join(HERE, "..", "lift", "gripper_tip.json")) as f:
    TIP = np.array(json.load(f)["tip_in_gripper"])   # measured jaw tip, gripper body frame (m)
GRIP_CLOSED = 0.0                                     # jaws together: one flat blade
LO_REAL = np.array([0.015, -0.09, 0.002])             # sim.LO, but x kept off the end wall (sim's tool passes walls)
CLEAR = 0.05                                          # tool height for the moves on / off the board (m)
# marker strip: 206 x 50 mm (the board's inside width), pushed into the far end; DICT_4X4_50 ids 6 and 7, 40 mm, centred 25 mm from the far wall and 70 mm either side of the centre line (ids 0, 2-5, 10-47 are
# taken by the table board and the vial markers)
STRIP = (0.050, 2 * sim.HALF_W)
MARKER, MARKER_IDS, MARKER_Y = 0.040, (6, 7), 0.070


class Board:
    """Board frame (sim.py: x along the length from the robot's end wall, y across, z = 0 the board floor) <-> robot."""

    def __init__(self, x, y, yaw_deg, top):
        c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
        self.R, self.o = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]), np.array([x, y, top])

    def to_robot(self, p):
        return self.o + self.R @ p

    def to_board(self, p):
        return self.R.T @ (np.asarray(p) - self.o)


_d = mujoco.MjData(M)


def tip(q):
    """Joint angles -> (jaw tip position, gripper rotation), robot frame."""
    _d.qpos[:6] = q
    mujoco.mj_kinematics(M, _d)
    R = _d.xmat[G].reshape(3, 3)
    return _d.xpos[G] + R @ TIP, R


def ik(q, goal, width_axis, iters=40):
    """q (6) with the jaw tip at goal, the hinge (gripper y) along width_axis, jaw (gripper -z) as near down as it
    can. Returns (q, position error m, blade error deg, jaw tilt from vertical deg). Weights: 1 cm ~ 6 deg ~ 60 deg."""
    q = np.array(q, float)
    jp, jr = np.zeros((3, M.nv)), np.zeros((3, M.nv))
    for _ in range(iters):
        p, R = tip(q)
        mujoco.mj_comPos(M, _d)
        axis = width_axis if R[:, 1] @ width_axis > 0 else -width_axis
        e = np.r_[goal - p, 0.1 * np.cross(R[:, 1], axis), 0.01 * np.cross(-R[:, 2], [0, 0, -1])]
        mujoco.mj_jac(M, _d, jp, jr, p, G)
        J = np.vstack([jp[:, :5], 0.1 * jr[:, :5], 0.01 * jr[:, :5]])
        q[:5] = np.clip(q[:5] + J.T @ np.linalg.solve(J @ J.T + 1e-5 * np.eye(9), e), real.LO[:5], real.HI[:5])
    p, R = tip(q)
    blade = np.degrees(np.arcsin(min(1, abs(R[:, 1] @ np.cross([0, 0, 1], width_axis)))))
    return q, float(np.linalg.norm(goal - p)), blade, float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))


def print_markers(path=os.path.join(HERE, "board_markers.pdf"), dpi=300):
    px = lambda m: round(m / 0.0254 * dpi)
    page = np.full((3300, 2550), 255, np.uint8)                  # US letter, portrait
    x0, y0, w, h = px(0.005), px(0.02), px(STRIP[1]), px(STRIP[0])
    cv2.rectangle(page, (x0, y0), (x0 + w, y0 + h), 150, 2)      # cut line: exactly the board's inside width
    for marker_id, y in zip(MARKER_IDS, (MARKER_Y, -MARKER_Y)):
        cx, cy, s = x0 + w // 2 - px(y), y0 + h // 2, px(MARKER)
        page[cy - s // 2:cy - s // 2 + s, cx - s // 2:cx - s // 2 + s] = cv2.aruco.generateImageMarker(vision.ARUCO, marker_id, s)
    cv2.putText(page, "cut on the grey line (206 x 50 mm); lay it flat in the FAR end, against the far wall, either way round",
                (x0, y0 + h + px(0.008)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2)
    bar = y0 + h + px(0.025)
    page[bar:bar + 12, x0:x0 + px(0.1)] = 0
    cv2.putText(page, "100 mm: measure after printing (print at 100 % / actual size)", (x0, bar + px(0.01)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2)
    # a PDF carries its page size, so it prints at true size (a bare PNG gets scaled to fit, ~88 %)
    Image.fromarray(page).save(path, resolution=dpi)
    print(f"wrote {path}")


def find_board(img, cam, floor, scale=1.0):
    """Board pose from the strip's two markers (corners put on the floor plane, so the centres are exact); None
    unless both are seen."""
    corners, ids, _ = vision.DETECTOR.detectMarkers(img)
    seen = {int(i): c.reshape(4, 2) for i, c in zip(np.ravel(ids) if ids is not None else [], corners)}
    if not all(i in seen for i in MARKER_IDS):
        return None
    # either way round: the board is in front of the robot, so its left marker is the one further to the robot's left
    left, right = sorted((on_plane(cam, seen[i], floor).mean(0) for i in MARKER_IDS), key=lambda p: -p[1])
    y = (left - right)[:2] / np.linalg.norm((left - right)[:2])     # board +y in the robot frame
    yaw = np.degrees(np.arctan2(-y[0], y[1]))                         # board x = y turned -90 deg
    board = Board(0, 0, yaw, floor)
    o = (left + right)[:2] / 2 - (board.R @ [sim.LENGTH - scale * STRIP[0] / 2, 0, 0])[:2]
    return Board(o[0], o[1], yaw, floor)


def on_plane(cam, pixels, z):
    """Pixels -> robot-frame points on the horizontal plane at height z (as lift_and_place/yolo_vial.py)."""
    rays = cv2.undistortPoints(np.asarray(pixels, float).reshape(-1, 1, 2), cam["K"], cam["dist"]).reshape(-1, 2)
    centre = -cam["R"].T @ np.ravel(cam["t"])
    d = (cam["R"].T @ np.c_[rays, np.ones(len(rays))].T).T
    return centre + (z - centre[2]) / d[:, 2:] * d


def find_puck(img, cam, board, prev):
    """Puck centre (board x, y) and every puck-sized white blob (pixels x, y, r, for the live view). A WHITE puck: white
    and unsaturated (S < 45, V > 185) inside the board floor, opened to drop the printed letters' thin outlines (plain
    circle finding locks onto the board's printed circles). Blobs on the robot's half win (nearest the last puck); only
    when that half is empty does one past the divider count (the shot went through)."""
    top = board.o[2] + 2 * sim.HALF_H                         # the blob seen is the puck's top face
    c = board.to_robot([0.1, 0, 2 * sim.HALF_H])
    r_px = np.linalg.norm(np.diff(vision.project(cam, [c, c + board.R @ [sim.R, 0, 0]]), axis=0))
    if os.path.exists(yolo_puck.WEIGHTS):  # trained detector: puck-top pixels straight from YOLO
        found = [(u, v, 1.3 * r_px) for u, v, _ in yolo_puck.points(img)]
        xy = [board.to_board(p)[:2] for p in on_plane(cam, [f[:2] for f in found], top)] if found else []
        keep = [i for i, p in enumerate(xy) if 0 < p[0] < sim.LENGTH and abs(p[1]) < sim.HALF_W]
        return pick([xy[i] for i in keep], prev), np.array([found[i] for i in keep]).reshape(-1, 3)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = ((hsv[..., 1] < 45) & (hsv[..., 2] > 185)).astype(np.uint8)
    floor = [[0.02, -sim.HALF_W], [sim.LENGTH - 0.05, -sim.HALF_W], [sim.LENGTH - 0.05, sim.HALF_W], [0.02, sim.HALF_W]]
    roi = np.zeros_like(mask)                                  # x < LENGTH - 5 cm: the marker strip is white too
    cv2.fillPoly(roi, [vision.project(cam, [board.to_robot([x, y, 0]) for x, y in floor]).astype(np.int32)], 1)
    k = max(3, int(r_px / 3)) | 1
    mask = cv2.morphologyEx(mask & roi, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    blobs, xy = [], []
    for cnt in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        (u, v), r = cv2.minEnclosingCircle(cnt)
        if r < 3 or cv2.contourArea(cnt) < 0.4 * np.pi * r ** 2:          # not round (a wall edge, a letter)
            continue
        p = board.to_board(on_plane(cam, [[u, v]], top)[0])[:2]
        at = board.to_robot([*p, 2 * sim.HALF_H])                        # puck size expected at that spot
        r_exp = np.linalg.norm(np.diff(vision.project(cam, [at, at + board.R @ [sim.R, 0, 0]]), axis=0))
        if 0.6 * r_exp < r < 1.6 * r_exp and abs(p[1]) < sim.HALF_W:
            blobs.append((u, v, r))
            xy.append(p)
    if not blobs:
        return None, np.zeros((0, 3))
    blobs = np.array(blobs)
    return pick(xy, prev), blobs


def pick(xy, prev):
    """The robot's half first (nearest the last puck); past the divider only when that half is empty (it went through)."""
    ours = [p for p in xy if p[0] < sim.DIV_X]
    if ours:
        ref = prev if prev is not None and prev[0] < sim.DIV_X else np.array([0.1, 0.0])
        return min(ours, key=lambda p: np.linalg.norm(p - ref))
    return min(xy, key=lambda p: p[0]) if xy else None


def show(img, cam, board, puck, circles, tool=None, target=None, text=""):
    """Live view: every candidate found (grey), the puck picked (green), the board outline (blue); in a shot also the
    jaw tip (red) and the policy's target (yellow). s saves the raw frame. Returns (False if q, annotated frame)."""
    raw, img = img, img.copy()
    for xyz, colour in ((tool, (0, 0, 255)), (target, (0, 220, 255))):
        if xyz is not None:
            p = vision.project(cam, [board.to_robot(xyz)])[0].astype(int)
            cv2.drawMarker(img, tuple(p), colour, cv2.MARKER_CROSS, 18, 3)
    if text:
        cv2.putText(img, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    for x, y, r in circles:
        cv2.circle(img, (int(x), int(y)), int(r), (160, 160, 160), 2)
    corners = [[0, -sim.HALF_W], [sim.LENGTH, -sim.HALF_W], [sim.LENGTH, sim.HALF_W], [0, sim.HALF_W]]
    poly = vision.project(cam, [board.to_robot([x, y, 0]) for x, y in corners]).astype(int)
    cv2.polylines(img, [poly], True, (255, 120, 0), 2)
    if puck is not None:
        p = vision.project(cam, [board.to_robot([*puck, 2 * sim.HALF_H])])[0].astype(int)
        cv2.circle(img, tuple(p), 8, (0, 220, 0), -1)
        cv2.putText(img, f"{puck[0] * 1000:.0f}, {puck[1] * 1000:.0f} mm", tuple(p + 12), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 220, 0), 2)
    cv2.imshow("puck", img)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("s"):  # a raw frame, to tune the detector on
        cv2.imwrite(os.path.join(HERE, "camera_view.jpg"), raw)
        print("saved puck/camera_view.jpg")
    return key != ord("q"), img


class Latest:
    """The newest camera frame, read on a thread (vision.grab drops 5 frames per call: too slow for 20 Hz)."""

    def __init__(self, cap):
        self.cap, self.img = cap, cap.read()[1]
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            ok, img = self.cap.read()
            if ok:
                self.img = img


def check(board):
    """IK over the tool's whole range (sim LO..HI) at the push height and the lift height."""
    q, worst = real.HOME.copy(), (0, 0, 0)
    for x in np.linspace(LO_REAL[0], sim.HI[0], 8):
        for y in np.linspace(LO_REAL[1], sim.HI[1], 7):
            for z in (sim.LO[2], sim.HI[2]):
                # from the last good answer and from HOME, keep the better: one bad point must not drag the rest
                sols = [ik(s, board.to_robot([x, y, z]), board.R[:, 1], 200) for s in (q, real.HOME)]
                sol = min(sols, key=lambda r: r[1] + r[2] / 600)
                q, err, blade, tilt = sol if sol[1] < 0.003 else (q, *sol[1:])
                worst = np.maximum(worst, (err * 1000, blade, tilt))
                if err > 0.003 or blade > 10:
                    print(f"  board ({x:.3f}, {y:.3f}, {z:.3f}): off by {err * 1000:.1f} mm, blade {blade:.0f} deg")
    print(f"worst over the play area: tip {worst[0]:.1f} mm, blade {worst[1]:.1f} deg off square, "
          f"jaw {worst[2]:.0f} deg from vertical")


def tip_fix(frames, arm, cam, tries=10):
    """Seen jaw tip (wrist/fixed-jaw FidEx boards, as the vial's --gripper-check) minus the servos' tip, robot frame.
    The servos put the tip ~2-3 cm off (12-03 vial check: 2.6 cm left, 1.7 cm low; 12-04 puck shots circled beside
    the puck). Read once per shot, with the arm still over the board; zero if the boards aren't read."""
    for _ in range(tries):
        time.sleep(0.1)
        q = arm.read()
        seen, note = real_place.seen_tip(frames.img, q, cam)
        if seen is not None and np.linalg.norm(seen - tip(q)[0]) < 0.05:   # farther: a flipped PnP, not the servos
            fix = seen - tip(q)[0]
            print(f"  tip fix {np.round(fix * 100, 1)} cm ({note})")
            return fix
    print(f"  tip fix: boards not read ({note}): servo tip used as is")
    return np.zeros(3)


def shot(arm, policy, frames, cam, board, clearance, rec):
    """One shot; rec = path stem: rec.mp4 (the live view, 20 fps) and rec.jsonl (one line per step)."""
    lift = np.array([0, 0, clearance])
    seen = find_puck(frames.img, cam, board, None)[0]             # arm parked: nothing in the way
    if seen is None:
        cv2.imwrite(os.path.join(HERE, "camera_view.jpg"), frames.img)
        print("  no puck seen with the arm parked: frame saved to puck/camera_view.jpg")
        return False, None
    target = np.array([0.12, 0.0, CLEAR])
    q_cmd, *_ = min((ik(s, board.to_robot(target), board.R[:, 1], 300) for s in (arm.read(), real.HOME)),
                    key=lambda r: r[1])  # parked pose can seed a bad branch; HOME is the fallback
    real.move(arm, [*q_cmd[:5], GRIP_CLOSED], 2.5)
    q_cmd = arm.read()
    fix = tip_fix(frames, arm, cam)
    target[2] = 0.025                                          # sim's start height
    puck, prev, win, blind = None, seen, False, 0                           # hidden by the arm later: last seen is used
    video = cv2.VideoWriter(rec + ".mp4", cv2.VideoWriter_fourcc(*"mp4v"), 20, frames.img.shape[1::-1])
    log = open(rec + ".jsonl", "w")
    try:
        for t in range(sim.PuckEnv.T):
            t0 = time.perf_counter()
            img = frames.img
            puck, blobs = find_puck(img, cam, board, prev)
            fresh = puck is not None
            puck = puck if fresh else prev
            blind = 0 if fresh else blind + 1
            if blind > 60:  # hidden under the jaw is normal (puck_v2 is trained for it); 3 s means it's lost
                print("  puck not seen for 3 s: stopped")
                break
            v = np.zeros(2) if prev is None else np.clip((puck - prev) / 0.05, -3, 3)
            prev = puck
            if puck[0] > sim.WIN_X:
                win = True
                break
            q = arm.read()
            tool = board.to_board(tip(q)[0] + fix)
            a = policy.predict(np.r_[tool / 0.1, puck / 0.1, v].astype(np.float32), deterministic=True)[0]
            target = np.clip(target + np.clip(a, -1, 1) * sim.STEP, LO_REAL, sim.HI)
            q_new, err, *_ = ik(q_cmd, board.to_robot(target + lift) - fix, board.R[:, 1])
            hold = bool(real.TOUCH(q_new))
            if hold:
                q_new = q_cmd                                   # would touch itself: hold
            ok, view = show(img, cam, board, puck, blobs, tool, target,
                            f"step {t}  puck {'seen' if fresh else 'NOT SEEN (last)'}  ik {err * 1000:.0f} mm{'  HOLD' if hold else ''}")
            video.write(view)
            log.write(json.dumps({"t": t, "puck": puck.tolist(), "seen": fresh, "v": v.tolist(), "tool": tool.tolist(),
                                  "action": np.asarray(a).tolist(), "target": target.tolist(), "ik_mm": err * 1000,
                                  "hold": hold, "q": np.asarray(q).tolist(), "fix": fix.tolist()}) + "\n")
            if not ok:
                raise KeyboardInterrupt
            for f in (1 / 3, 2 / 3, 1):                         # 60 Hz writes between the 20 Hz targets
                arm.write(np.r_[q_cmd[:5] + f * (q_new[:5] - q_cmd[:5]), GRIP_CLOSED])
                time.sleep(max(0, t0 + f * 0.05 - time.perf_counter()))
            q_cmd = q_new
    except KeyboardInterrupt:
        print("\n  stopped")
    finally:
        video.release()
        log.close()
    up = board.to_robot([*board.to_board(tip(arm.read())[0])[:2], CLEAR])
    real.move(arm, [*ik(arm.read(), up, board.R[:, 1], 200)[0][:5], GRIP_CLOSED], 1.0)
    real.swing(arm, [*real.PARK[:5], GRIP_CLOSED])
    return win, puck


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default=os.path.join(HERE, "runs", "puck_v2", "latest.zip"))
    p.add_argument("--board-x", type=float, default=0.10, help="--check only: near inside wall, m from the base centre")
    p.add_argument("--board-y", type=float, default=0.0, help="--check only")
    p.add_argument("--board-yaw", type=float, default=0.0, help="--check only: deg, board length vs the robot's x")
    p.add_argument("--print-markers", action="store_true")
    p.add_argument("--board-floor", type=float, default=0.005, help="board floor height above the mat (m): MEASURE")
    p.add_argument("--strip-scale", type=float, default=1.0,
                   help="printed size / true size (scale bar mm / 100); a scaled strip must sit centred across the board")
    p.add_argument("--clearance", type=float, default=0.002, help="extra tip height (m): the tip fit is ~5 mm rms")
    p.add_argument("--check", action="store_true")
    p.add_argument("--camera-only", action="store_true")
    p.add_argument("--tip-check", action="store_true", help="torque off: move the jaw by hand, red + = computed tip")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--port", default="/dev/tty.usbmodem5B901033001")
    p.add_argument("--id", default="lab_follower")
    args = p.parse_args()
    board = Board(args.board_x, args.board_y, args.board_yaw, real.scene.MAT_TOP + args.board_floor)
    if args.print_markers:
        print_markers()
        raise SystemExit
    if args.check:
        check(board)
        raise SystemExit
    cap = vision.open_camera(args.camera, 1280, 720)
    frames = Latest(cap)
    pose_file = os.path.join(HERE, "camera_pose.json")
    for _ in range(30):  # ~3 s: the first frames can be dark while the camera's auto exposure settles
        cam = fidex.wall_camera((1280, 720), "wall_720.json", frames.img)
        if "table" in cam:
            break
        time.sleep(0.1)
    if "table" in cam:  # saved, so the puck board can cover the table board afterwards (camera must not move)
        with open(pose_file, "w") as f:
            json.dump({"R": np.asarray(cam["R"]).tolist(), "t": np.ravel(cam["t"]).tolist()}, f)
    elif os.path.exists(pose_file):
        with open(pose_file) as f:
            saved = json.load(f)
        cam = fidex.wall_camera((1280, 720), "wall_720.json", pose=(np.array(saved["R"]), np.array(saved["t"])))
        print("table board not seen: using the camera pose saved in puck/camera_pose.json (camera must not have moved)")
    else:
        cv2.imwrite(os.path.join(HERE, "camera_view.jpg"), frames.img)
        ids = vision.DETECTOR.detectMarkers(frames.img)[1]
        raise SystemExit(f"table board not seen (need >= 2 of markers 2-5) and no saved camera pose; saw ids "
                         f"{sorted(np.ravel(ids).tolist()) if ids is not None else []}. Get the arm off the taped "
                         f"2x2 marker sheet by the base once and rerun (frame saved to puck/camera_view.jpg)")
    board = find_board(frames.img, cam, board.o[2], args.strip_scale)
    if board is None:
        raise SystemExit(f"board markers {MARKER_IDS} not both seen: strip in the far end, markers up, arm out of view")
    print(f"board: near inside wall at ({board.o[0] * 100:.1f}, {board.o[1] * 100:.1f}) cm, {np.degrees(np.arctan2(board.R[1, 0], board.R[0, 0])):.1f} deg")
    check(board)
    if args.camera_only or args.tip_check:
        puck, arm = None, real.RealArm(args.port, args.id, limp=True) if args.tip_check else None
        while True:
            img = frames.img
            puck, circles = find_puck(img, cam, board, puck)
            text = ""
            if arm:   # red: where the code thinks the jaw tip is; tilt 0 = jaw straight down, z = mm above the board
                q = arm.read()
                (p, R), seen = tip(q), real_place.seen_tip(img, q, cam)[0]   # seen: the shot's tip fix applied
                tool = board.to_board(p if seen is None else seen)
                text = ("servo tip (boards not read)  " if seen is None else
                        f"fix {' '.join(f'{c:+.1f}' for c in (seen - p) * 100)} cm  ") + (f"tilt {np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))):.0f} deg  z {tool[2] * 1000:.0f} mm  "
                        f"q {' '.join(f'{np.degrees(a):.0f}' for a in q[:5])}")
                print("\r" + text + "   ", end="", flush=True)
            if not show(img, cam, board, puck, circles, tool if arm else None, text=text)[0]:
                raise SystemExit
            time.sleep(0.05)
    policy, arm = PPO.load(args.policy, device="cpu"), real.RealArm(args.port, args.id)
    wins = shots = 0
    run = os.path.join(HERE, "real_runs", time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(run)
    with open(os.path.join(run, "setup.json"), "w") as f:
        json.dump({"policy": args.policy, "board": [*board.o.tolist(), float(np.degrees(np.arctan2(board.R[1, 0], board.R[0, 0])))],
                   "board_floor": args.board_floor, "strip_scale": args.strip_scale, "clearance": args.clearance,
                   "detector": "yolo" if os.path.exists(yolo_puck.WEIGHTS) else "colour"}, f, indent=1)
    print(f"recording to {run}")
    try:
        while input("puck on the robot's half, in front of the band? Enter to shoot, q to quit: ").strip() != "q":
            win, puck = shot(arm, policy, frames, cam, board, args.clearance, os.path.join(run, f"shot{shots:03d}"))
            wins, shots = wins + win, shots + 1
            print(f"  {'THROUGH' if win else 'missed'} (last seen at {np.round(puck * 1000) if puck is not None else '-'} mm)"
                  f" | {wins}/{shots}")
            with open(os.path.join(run, "results.txt"), "a") as f:
                f.write(f"shot{shots - 1:03d} {'through' if win else 'missed'}\n")
    finally:
        arm.close()
