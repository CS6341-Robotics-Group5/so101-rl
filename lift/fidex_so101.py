"""FidEx on the SO-101: joint angles and the wall camera's pose from ArUco boards stuck on printed shells.

  uv run python fidex_so101.py sim                                   # rendered check: known angles + camera recovered?
  uv run python fidex_so101.py check --port PORT --camera 0          # limp arm, Enter = one capture: vision vs servos
  uv run python fidex_so101.py check --port PORT --camera 0 --touch  # jaw tip on real.py touch's 6 spots: error vs truth
  uv run python fidex_so101.py replay real_runs/fidex-TIME            # re-solve saved captures (no arm, no camera)

FidEx (Fiducial Exoskeletons, github.com/cameronosmith/FiducialExoskeletons) glues a small ArUco board to each arm link. Each board
has known corners in its link's frame, so one image gives, by least squares, the camera pose and the joint angles
that best explain where all the corners appear (reprojection error, in pixels). Nothing of FidEx's code is used here:
only its board layout (DICT_6X6_250, 3x3 markers on 45 mm boards, 6x6 on the 95 mm base board) and where each board
sits on its shell (FidEx's so100_adhesive config, in the SO-100 link frames). The SO-100 shells were re-fitted onto
the SO-101 links (servo-matched, then re-seated on the link surface); the last entry of each BOARDS row is that fit.

Installed shells: base, upper arm, lower arm, wrist (FidEx "roll"), fixed jaw. No shoulder, no moving jaw. Joints
whose links carry no visible board keep the servo reading. The camera is solved when the base board is seen (else
camera.json is used as is). The jaw opening always comes from the servo.

Which boards the wall camera sees (sim, 2026-11-23): the upper- and lower-arm boards face the robot's right, the wrist
board its left, the fixed-jaw board mostly down. From where the wall camera is now (robot's left) it sees the wrist
board (and the fixed jaw in some poses) and only a few base markers, so the camera comes from camera.json and the
joints from the wrist board alone: good to ~1 deg if camera.json is exact, but 1 cm / 1 deg of camera error becomes
4-9 deg of joint error. Mirrored to the robot's right it would see the base board (camera solved to ~1 mm) and the
upper arm, but rarely the lower arm or wrist (pan and lift only). `sim --mirror-camera` shows that case.

Wall camera: camera.json was calibrated at 640x480. At 1280x720 (default here: markers twice as many pixels) the
intrinsics are scaled assuming the C920 crops 4:3 from the middle of its 16:9 view; better: calibrate at 720p once with
`vision.py intrinsics --camera 0 --res 1280 720 --out wall_720.json` and pass --intrinsics wall_720.json.
"""
import argparse
import json
import os
import time

import cv2
import mujoco
import numpy as np

import real
import vision
from so101 import scene

HERE = os.path.dirname(os.path.abspath(__file__))
JOINTS = ["pan", "lift", "elbow", "wrist_flex", "wrist_roll"]
DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
_params = cv2.aruco.DetectorParameters()
_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX   # sub-pixel corners: the whole method rests on them
DETECTOR = cv2.aruco.ArucoDetector(DICT, _params)

# FidEx board -> (SO-101 body, first marker id, markers per side, printed side (m),
#                 board centre in the shell frame (mm) and its xyz Euler angles (rad), from FidEx's so100_adhesive,
#                 shell frame -> SO-101 body frame (3x4 [R | t], m), from our fit of the SO-100 shells onto the SO-101)
# Marker ids run row by row from the board's top-left corner (as printed: markers_print_on_sticker_paper.pdf).
BOARDS = {
    "base": ("base", 136, 6, 0.095, [-107, -30.5, 4], [0, 0, np.pi / 2],
             [[0.00564, -0.99997, -0.00444, -0.00609], [0.99998, 0.00564, -0.00068, 0.00002],
              [0.00071, -0.00443, 0.99999, -0.00096]]),
    "upper_arm": ("upper_arm", 82, 3, 0.045, [-38.91, 16.20, -12.00], [0, -np.pi / 2, 0],
                  [[0.00314, -0.99999, 0.00149, 0.00008], [-0.00549, -0.00151, -0.99998, -0.00014],
                   [0.99998, 0.00313, -0.00549, 0.02146]]),
    "lower_arm": ("lower_arm", 91, 3, 0.045, [-36.6, 12.02, 11.71], [0, -np.pi / 2, 0],
                  [[0.00371, 0.0009, -0.99999, 0.00008], [-0.00081, 1.0, 0.00089, -0.00005],
                   [0.99999, 0.00081, 0.00371, 0.02299]]),
    "wrist": ("wrist", 100, 3, 0.045, [-37.0, -37.89, 6.88], [0, -np.pi / 2, 0],
              [[-0.00497, -0.00669, 0.99997, -0.00048], [0.02189, 0.99974, 0.0068, 0.00108],
               [-0.99975, 0.02192, -0.00482, 0.01915]]),
    "fixed_jaw": ("gripper", 109, 3, 0.045, [35.7, -30.9, 0], [0, np.pi / 2, 0],
                  [[-0.99998, -0.00655, 0.00173, -0.00005], [0.00173, -0.00034, 1.0, -0.00025],
                   [-0.00655, 0.99998, 0.00036, 0.00117]]),
}
SHELL_STL = {"base": "1_base.stl", "upper_arm": "2_upper_arm.stl", "lower_arm": "3_lower_arm.stl",
             "wrist": "4_wrist_roll.stl", "fixed_jaw": "5_fixed_jaw.stl"}   # the printed shells (mm, shell frame)
PRIOR = np.radians(20)   # seen joints are pulled toward the reading by 1 px per 20 deg: only decides barely-seen cases
MIN_BASE = 8             # base-board markers needed to solve the camera (sim: 4-7 small ones did worse than camera.json)
MIN_ARM = 2              # markers an arm board needs to count (one small marker alone gives a shaky pose)
MODEL = real.MODEL       # the sim scene (geometry only): the same kinematics real.Kin uses


def euler_xyz(angles):
    """Rotation matrix for extrinsic x, then y, then z rotations (scipy's 'xyz')."""
    (ca, cb, cc), (sa, sb, sc) = np.cos(angles), np.sin(angles)
    rx = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
    ry = np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])
    rz = np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]])
    return rz @ ry @ rx


def homogeneous(rows):
    T = np.eye(4)
    T[:3] = rows
    return T


def board_in_body(link):
    """4x4: board-centre frame -> body frame. Board frame as OpenCV's: x along the printed rows, y down the page,
    z into the paper (so the printed face looks along -z)."""
    _, _, _, _, pos_mm, euler, shell = BOARDS[link]
    shell_to_board = np.eye(4)
    shell_to_board[:3, :3], shell_to_board[:3, 3] = euler_xyz(euler), np.array(pos_mm) / 1000
    # FidEx's board frame has y up and z out of the paper: flip both to get OpenCV's
    return homogeneous(shell) @ shell_to_board @ np.diag([1, -1, -1, 1])


def marker_corners(link, scale=1.0):
    """{marker id: (4, 3) corners in the board-centre frame (m)}, ArUco order (TL, TR, BR, BL as printed).
    scale: measured board side / nominal (a printer that shrank the page)."""
    _, first, n, side, *_ = BOARDS[link]
    marker = side / (n + (n - 1) / 10)                  # FidEx: gaps are a tenth of a marker
    square = np.array([[0, 0, 0], [marker, 0, 0], [marker, marker, 0], [0, marker, 0]])
    out = {}
    for k in range(n * n):
        row, col = divmod(k, n)
        out[first + k] = scale * (square + [col * 1.1 * marker - side / 2, row * 1.1 * marker - side / 2, 0])
    return out


def make_rig(model=MODEL, boards=None, scale=1.0):
    """Everything the solver needs about the arm: per marker id (link, body id, (4, 3) corners in the body frame)."""
    boards = boards or {link: board_in_body(link) for link in BOARDS}
    rig = {"model": model, "data": mujoco.MjData(model), "markers": {}}
    for link, T in boards.items():
        body = model.body(BOARDS[link][0]).id
        for marker_id, corners in marker_corners(link, scale).items():
            rig["markers"][marker_id] = (link, body, corners @ T[:3, :3].T + T[:3, 3])
    return rig


def detect(img, rig):
    """{marker id: (4, 2) pixel corners} for every board marker seen (BGR image)."""
    corners, ids, _ = DETECTOR.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners) if int(i) in rig["markers"]}


def side_px(pixels):
    """Mean side length of a marker in the image (px)."""
    return float(np.mean(np.linalg.norm(pixels - np.roll(pixels, 1, 0), axis=1)))


def world_points(rig, q, ids):
    """Corners of the given markers in the world (sim) frame at joint angles q: (4 * len(ids), 3)."""
    data = rig["data"]
    data.qpos[:5] = q[:5]
    mujoco.mj_kinematics(rig["model"], data)
    out = []
    for i in ids:
        _, body, corners = rig["markers"][i]
        out.append(corners @ data.xmat[body].reshape(3, 3).T + data.xpos[body])
    return np.concatenate(out)


def project(cam, points, focal=1.0):
    K = cam["K"].copy()
    K[:2, :2] *= focal
    return cv2.projectPoints(np.asarray(points, float), cv2.Rodrigues(np.asarray(cam["R"], float))[0], np.ravel(cam["t"]).astype(float),
                             K, cam["dist"])[0].reshape(-1, 2)


def levenberg_marquardt(residuals, x, iters=100):
    """Damped Gauss-Newton with a numerical Jacobian (as real.fit_camcal)."""
    r = residuals(x)
    damping = 1e-3
    for _ in range(iters):
        J = np.column_stack([(residuals(x + 1e-7 * e) - r) / 1e-7 for e in np.eye(len(x))])
        with np.errstate(all="ignore"):
            normal, gradient = J.T @ J, J.T @ r
        while True:
            step = np.linalg.solve(normal + damping * np.diag(np.diag(normal)) + 1e-12 * np.eye(len(x)), gradient)
            r_new = residuals(x - step)
            if r_new @ r_new < r @ r:
                x, r, damping = x - step, r_new, damping / 3
                break
            damping *= 5
            if damping > 1e10:
                return x
        if np.abs(step).max() < 1e-9:
            break
    return x


def observed_joints(rig, links):
    """Which of the 5 arm joints move at least one seen board (bool, 5)."""
    model = rig["model"]
    seen_bodies = {model.body(BOARDS[link][0]).id for link in links}
    out = np.zeros(5, bool)
    for j in range(5):
        for body in seen_bodies:
            while body > 0 and body != model.jnt_bodyid[j]:
                body = model.body_parentid[body]
            out[j] |= body == model.jnt_bodyid[j]
    return out


def solve(found, cam, q_read, rig, free_camera=None, fit_focal=False):
    """Joint angles and camera pose that best explain the seen markers.

    found: {id: (4, 2) px}; cam: camera dict (K, dist, R, t) used for intrinsics and as the camera if it isn't
    solved; q_read: 6 servo angles (sim rad): the start, and the answer for joints no seen board depends on.
    free_camera: solve the camera too (default: if >= MIN_BASE base markers are seen). Returns a dict."""
    count = lambda link: sum(rig["markers"][i][0] == link for i in found)
    ids = sorted(i for i in found if rig["markers"][i][0] == "base" or count(rig["markers"][i][0]) >= MIN_ARM)
    links = sorted({rig["markers"][i][0] for i in ids})
    n_base = sum(rig["markers"][i][0] == "base" for i in ids)
    free_camera = n_base >= MIN_BASE if free_camera is None else free_camera
    q_read = np.asarray(q_read, float)
    out = {"q": q_read.copy(), "cam": cam, "camera_solved": False, "observed": np.zeros(5, bool), "ids": ids,
           "dropped": [], "focal": 1.0}
    if not ids:
        return out
    cam = {**cam, "R": np.asarray(cam["R"], float), "t": np.ravel(cam["t"]).astype(float)}
    if free_camera and n_base >= MIN_BASE:      # start from the base board alone (it doesn't move)
        base_ids = [i for i in ids if rig["markers"][i][0] == "base"]
        ok, rvec, tvec = cv2.solvePnP(world_points(rig, q_read, base_ids),
                                      np.concatenate([found[i] for i in base_ids]), cam["K"], cam["dist"],
                                      flags=cv2.SOLVEPNP_SQPNP)
        if ok:
            cam["R"], cam["t"] = cv2.Rodrigues(rvec)[0], tvec.ravel()
    for attempt in range(2):
        observed = observed_joints(rig, {rig["markers"][i][0] for i in ids})
        pixels = np.concatenate([found[i] for i in ids])
        n_cam = 6 if free_camera else 0

        def unpack(x):
            q = q_read.copy()
            q[:5][observed] = x[n_cam:n_cam + observed.sum()]
            c = dict(cam)
            if free_camera:
                c["R"], c["t"] = cv2.Rodrigues(x[:3])[0], x[3:6]
            return q, c, (x[-1] if fit_focal else 1.0)

        def residuals(x):
            q, c, focal = unpack(x)
            reproj = project(c, world_points(rig, q, ids), focal) - pixels
            return np.r_[reproj.ravel(), (q[:5][observed] - q_read[:5][observed]) / PRIOR]

        x0 = np.r_[cv2.Rodrigues(cam["R"])[0].ravel() if free_camera else [], cam["t"] if free_camera else [],
                   q_read[:5][observed], [1.0] if fit_focal else []]
        x = levenberg_marquardt(residuals, x0) if len(x0) else x0
        q, c, focal = unpack(x)
        err = np.linalg.norm((project(c, world_points(rig, q, ids), focal) - pixels).reshape(-1, 4, 2), axis=2).max(1)
        bad = err > max(3.0, 4 * np.median(err))     # a misread marker, or a board stuck on wrong
        if attempt or not bad.any() or bad.all():
            break
        out["dropped"] += [i for i, b in zip(ids, bad) if b]
        ids = [i for i, b in zip(ids, bad) if not b]
        found = {i: found[i] for i in ids}
    per_board = {}
    for link in BOARDS:
        sel = [k for k, i in enumerate(ids) if rig["markers"][i][0] == link]
        if sel:
            per_board[link] = (len(sel), np.median([side_px(found[ids[k]]) for k in sel]),
                               float(np.sqrt(np.mean(err[sel] ** 2))))
    K = c["K"].copy()
    K[:2, :2] *= focal
    out.update(q=q, cam={**c, "K": K}, camera_solved=free_camera, observed=observed, ids=ids, focal=focal,
               per_board=per_board, rms=float(np.sqrt(np.mean(err ** 2))), found=found)
    return out


def board_vs_model(rig, fit, link):
    """The board's own pose (PnP on its markers alone) vs where the fit puts it: (angle deg, distance mm).
    Tens of degrees off = stuck rotated (or on the wrong link)."""
    ids = [i for i in fit["ids"] if rig["markers"][i][0] == link]
    if len(ids) < 2:
        return None
    model_pts = world_points(rig, fit["q"], ids)
    cam_pts = model_pts @ fit["cam"]["R"].T + fit["cam"]["t"]          # the fit's corners in the camera frame
    _, body, _ = rig["markers"][ids[0]]
    local = np.concatenate([rig["markers"][i][2] for i in ids])          # corners in the body frame
    ok, rvec, tvec = cv2.solvePnP(local, np.concatenate([fit["found"][i] for i in ids]), fit["cam"]["K"],
                                  fit["cam"]["dist"], flags=cv2.SOLVEPNP_SQPNP)
    seen_pts = local @ cv2.Rodrigues(rvec)[0].T + tvec.ravel()
    # rotation between the two placements of the same points (Kabsch)
    a, b = seen_pts - seen_pts.mean(0), cam_pts - cam_pts.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    rot = vt.T @ np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    angle = np.degrees(np.arccos(np.clip((np.trace(rot) - 1) / 2, -1, 1)))
    return float(angle), float(1000 * np.linalg.norm(seen_pts.mean(0) - cam_pts.mean(0)))


# ---------- camera ----------

def wall_camera(size, intrinsics=None, img=None, pose=None):
    """camera.json (R, t) with intrinsics for this resolution: from --intrinsics, or camera.json's scaled.
    pose: (R, t) to use instead of camera.json's (camera_from_arm). With img (a frame at size): R, t from the table
    board instead of either, when it is recorded and seen."""
    cam = vision.load_camera()
    if pose is not None:
        cam["R"], cam["t"] = pose
    if intrinsics:
        with open(os.path.join(HERE, intrinsics)) as f:
            cal = json.load(f)
        cam["K"], cam["dist"] = np.array(cal["K"]), np.array(cal["dist"])
    elif tuple(cam["size"]) != tuple(size):
        # assume the 4:3 mode is the middle of the 16:9 one at the same height: scale, then shift cx
        s = size[1] / cam["size"][1]
        cam["K"] = cam["K"] * [[s], [s], [1]]
        cam["K"][0, 2] += (size[0] - cam["size"][0] * s) / 2
        print(f"intrinsics: camera.json's {cam['size'][0]}x{cam['size'][1]} scaled to {size[0]}x{size[1]} (an "
              f"assumption: focal {cam['K'][0, 0]:.0f} px). Calibrate at this size for a real check (--intrinsics).")
    cam["size"] = list(size)
    return (img is not None and vision.table_pose(img, cam)) or cam


# Arm poses for camera_from_arm (5 joints, the jaw stays as it is): postures near HOME, the jaw tip 16-28 cm above
# the table (clear of the 7.9 cm rack), spread over the mat; wrist roll -1 turns both gripper boards to the wall
# camera on the robot's left: 9-11 markers each (sim, camera.json's pose, 2026-11-29).
SHOW_POSES = np.array([[-0.5, -1.0, 0.6, 0.3, -1.0], [0.0, -1.0, 0.6, 1.0, -1.0], [0.5, -1.3, 1.2, 0.3, -1.0],
                       [-0.25, -0.7, 0.6, 0.3, -1.0], [0.0, -1.3, 0.6, 1.4, -1.0]])


def camera_from_arm(frames, cam, rig, boards=("wrist", "fixed_jaw")):
    """The wall camera's pose from the gripper boards seen at several arm poses, their corners placed by the servo
    angles (forward kinematics): no corner-drag. One board at one pose is 45 mm wide, too small to pin the camera's
    angle; corners from poses spread over the mat are. Servo error moves the answer by about that error (~2 cm), which
    the gripper check cancels (tip and target go through the same camera).
    frames: [(BGR frame, 6 joint angles)]; cam: intrinsics (K, dist). Returns ({**cam, R, t}, rms px, markers) or None."""
    world, pixels = [], []
    for img, q in frames:
        found = detect(img, rig)
        ids = [i for i in found if rig["markers"][i][0] in boards]
        if len(ids) >= MIN_ARM:
            world.append(world_points(rig, q, ids))
            pixels.append(np.concatenate([found[i] for i in ids]))
    if sum(len(w) for w in world) < 4 * 6 or len(world) < 2:   # ponytail: 6 markers over 2 poses, else too shaky
        return None
    world, pixels = np.concatenate(world), np.concatenate(pixels).astype(float)
    ok, rvec, tvec = cv2.solvePnP(world, pixels, cam["K"], cam["dist"], flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(world, pixels, cam["K"], cam["dist"], rvec, tvec)
    err = cv2.projectPoints(world, rvec, tvec, cam["K"], cam["dist"])[0].reshape(-1, 2) - pixels
    return ({**cam, "R": cv2.Rodrigues(rvec)[0], "t": tvec.ravel()},
            float(np.sqrt(np.mean(np.sum(err ** 2, axis=1)))), len(world) // 4)


def camera_difference(a, b):
    """(distance between camera positions in cm, angle between their orientations in deg)."""
    pos = lambda c: -np.asarray(c["R"]).T @ np.ravel(c["t"])
    rot = np.asarray(a["R"]) @ np.asarray(b["R"]).T
    return 100 * np.linalg.norm(pos(a) - pos(b)), np.degrees(np.arccos(np.clip((np.trace(rot) - 1) / 2, -1, 1)))


# ---------- report and overlay ----------

def report(rig, fit, q_read, cam_json, kin, spot=None):
    """Print one capture's comparison; returns (tip from vision, tip from servos) in the sim frame."""
    if not fit["ids"]:
        print("  no FidEx marker seen")
        return None
    print("  boards: " + ", ".join(f"{link} {n} markers {px:.0f} px ({rms:.1f} px rms)"
                                    for link, (n, px, rms) in fit["per_board"].items())
          + (f"; dropped ids {fit['dropped']}" if fit["dropped"] else ""))
    for link in fit["per_board"]:
        diff = board_vs_model(rig, fit, link)
        if diff and diff[0] > 10:
            print(f"  ! {link} board alone sits {diff[0]:.0f} deg / {diff[1]:.0f} mm from the fit: stuck rotated?")
    if fit["camera_solved"]:
        dist, ang = camera_difference(fit["cam"], cam_json)
        print(f"  camera (from the base board) vs camera.json: {dist:.1f} cm, {ang:.1f} deg"
              + (f"; focal x{fit['focal']:.3f}" if fit["focal"] != 1.0 else ""))
    else:
        print(f"  camera: base board not seen (< {MIN_BASE} markers): camera.json used as is")
    diffs = np.degrees(fit["q"][:5] - q_read[:5])
    print("  joints vision - servo (deg): " + "  ".join(
        f"{name} {d:+.1f}" if seen else f"{name} --" for name, d, seen in zip(JOINTS, diffs, fit["observed"])))
    tip_v, tip_s = kin(fit["q"])[0], kin(q_read)[0]
    d = 100 * (tip_v - tip_s)
    print(f"  tip: vision - servo {np.linalg.norm(d):.1f} cm ({d[0]:+.1f} fwd {d[1]:+.1f} left {d[2]:+.1f} up)")
    if spot is not None:
        print(f"  tip vs the true spot: vision {100 * np.linalg.norm(tip_v - spot):.1f} cm "
              f"({', '.join(f'{v:+.1f}' for v in 100 * (tip_v - spot))}), servo {100 * np.linalg.norm(tip_s - spot):.1f}"
              f" cm ({', '.join(f'{v:+.1f}' for v in 100 * (tip_s - spot))})  [fwd, left, up]")
    return tip_v, tip_s


def skeleton(rig, q, kin):
    """Body origins base -> gripper, then the tip (world frame)."""
    data = rig["data"]
    data.qpos[:5] = q[:5]
    mujoco.mj_kinematics(rig["model"], data)
    pts = [data.xpos[rig["model"].body(b).id].copy() for b in ("base", "shoulder", "upper_arm", "lower_arm", "wrist",
                                                                 "gripper")]
    return np.array(pts + [kin(q)[0]])


def overlay(img, rig, fit, q_read, cam_json, kin):
    """Seen markers (blue), board outlines + skeleton from the fit (green) and from servos + camera.json (red)."""
    img = img.copy()
    for i, px in fit.get("found", {}).items():
        cv2.polylines(img, [px.astype(np.int32)], True, (255, 0, 0), 1)
    for q, cam, colour in ((q_read, cam_json, (0, 0, 255)), (fit["q"], fit["cam"], (0, 200, 0))):
        for link, (_, first, n, *_rest) in BOARDS.items():
            # board outline: TL of the first marker, TR of the row's last, BR of the last, BL of the last row's first
            corner_ids = [first, first + n - 1, first + n * n - 1, first + n * (n - 1)]
            pts = world_points(rig, q, corner_ids).reshape(4, 4, 3)[[0, 1, 2, 3], [0, 1, 2, 3]]
            cv2.polylines(img, [project(cam, pts).astype(np.int32)], True, colour, 1)
        cv2.polylines(img, [project(cam, skeleton(rig, q, kin)).astype(np.int32)], False, colour, 2)
        cv2.circle(img, tuple(project(cam, [kin(q)[0]])[0].astype(int)), 5, colour, -1)
    return img


# ---------- lab check ----------

def cmd_check(args):
    """Limp arm, Enter per capture: what the boards say vs what the servos say."""
    rig, kin = make_rig(scale=args.board_scale), real.Kin()
    cam_json = wall_camera(args.res, args.intrinsics)
    arm = real.RealArm(args.port, args.id, limp=True)
    capture = vision.open_camera(args.camera, *args.res)
    folder = os.path.join(HERE, "real_runs", time.strftime("fidex-%Y%m%d-%H%M%S"))
    os.makedirs(folder, exist_ok=True)
    os.makedirs(os.path.join(HERE, "outputs"), exist_ok=True)
    spots = [np.array([real.MAT_EDGE + f / 100, l / 100, scene.MAT_TOP]) for f, l in real.TOUCH_SPOTS]
    print(f"Arm limp: move it by hand. Captures + readings go to {folder}; latest overlay: outputs/fidex_check.jpg\n"
          "(green = vision, red = servos + camera.json, blue = markers seen)")
    if args.touch:
        print("Touch mode: close the jaw, rest the point between the jaw tips on each spot (as real.py touch).")
    k = 0
    try:
        while not args.touch or k < len(spots):
            label = (f"spot {real.TOUCH_SPOTS[k][0]:+.0f} fwd {real.TOUCH_SPOTS[k][1]:+.0f} left: touch it, hold "
                     f"still, Enter" if args.touch else "hold still, Enter (q + Enter to stop)")
            if input(f"capture {k}: {label} ").strip().lower() == "q":
                break
            q_before = arm.read()
            img = vision.grab(capture)
            q_read = (q_before + arm.read()) / 2
            if np.abs(np.degrees(q_before - q_read)[:5]).max() > 0.5:
                print("  (the arm moved during the capture: hold it still)")
            spot = spots[k] if args.touch else None
            cv2.imwrite(os.path.join(folder, f"cap{k:02d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            with open(os.path.join(folder, f"cap{k:02d}.json"), "w") as f:
                json.dump({"q_read": q_read.tolist(), "spot": None if spot is None else spot.tolist(),
                           "res": list(args.res), "intrinsics": args.intrinsics, "board_scale": args.board_scale}, f)
            fit = solve(detect(img, rig), cam_json, q_read, rig, fit_focal=args.fit_focal)
            report(rig, fit, q_read, cam_json, kin, spot)
            if fit["ids"]:
                cv2.imwrite(os.path.join(HERE, "outputs", "fidex_check.jpg"),
                            overlay(img, rig, fit, q_read, cam_json, kin))
            k += 1
    finally:
        arm.close()


def cmd_replay(args):
    """Re-solve saved captures (e.g. with new intrinsics or board scale)."""
    rig, kin = make_rig(scale=args.board_scale), real.Kin()
    for name in sorted(f for f in os.listdir(args.folder) if f.endswith(".json")):
        with open(os.path.join(args.folder, name)) as f:
            saved = json.load(f)
        cam_json = wall_camera(saved["res"], args.intrinsics or saved["intrinsics"])
        img = cv2.imread(os.path.join(args.folder, name.replace(".json", ".jpg")))
        print(name)
        q_read = np.array(saved["q_read"])
        fit = solve(detect(img, rig), cam_json, q_read, rig, fit_focal=args.fit_focal)
        report(rig, fit, q_read, cam_json, kin, None if saved["spot"] is None else np.array(saved["spot"]))


# ---------- sim check ----------

def sim_model(shell_dir):
    """The sim scene with the boards (textured, on their links), the shells if their STLs are found, and a camera
    'fidex_wall' (placed later). Returns (model, list of links with a shell)."""
    import tempfile
    spec = mujoco.MjSpec.from_file(scene.SCENE_XML)
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1920, 1080
    tmp = tempfile.mkdtemp()
    # the sim's lightbox floor reaches under the robot and would bury the base shell (it sits on the table, flush
    # with the robot's base): start the floor in front of the shell
    floor = spec.geom("lightbox_floor")
    floor.size[0], floor.pos[0] = (0.458 - 0.09) / 2, (0.458 + 0.09) / 2
    for wall in ("wall_back", "wall_left", "wall_right"):   # taken down in the lab (2026-11-25); the wall camera sits outside them
        spec.geom(wall).rgba = [0, 0, 0, 0]
    spec.add_material(name="fx_shell", rgba=[0.85, 0.85, 0.82, 1])
    shells = []
    for link, (body_name, first, n, side, *_rest) in BOARDS.items():
        body = spec.body(body_name)
        board = cv2.aruco.GridBoard((n, n), 1.0, 0.1, DICT, np.arange(first, first + n * n).reshape(-1, 1))
        path = os.path.join(tmp, f"{link}.png")
        cv2.imwrite(path, cv2.cvtColor(board.generateImage((150 * n, 150 * n), marginSize=0), cv2.COLOR_GRAY2BGR))
        spec.add_texture(name=f"fx_{link}", type=mujoco.mjtTexture.mjTEXTURE_2D, file=path)
        material = spec.add_material(name=f"fx_{link}")
        material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"fx_{link}"
        T = board_in_body(link)
        half = side / 2
        local = np.array([[-half, -half, 0], [half, -half, 0], [half, half, 0], [-half, half, 0]])   # TL TR BR BL
        mesh = spec.add_mesh(name=f"fx_{link}", uservert=(local @ T[:3, :3].T + T[:3, 3]).ravel(),
                             userface=[0, 3, 2, 0, 2, 1], usertexcoord=[0, 0, 1, 0, 1, 1, 0, 1])
        mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"fx_{link}", material=f"fx_{link}",
                      contype=0, conaffinity=0, mass=0)
        stl = os.path.join(shell_dir, SHELL_STL[link])
        if os.path.exists(stl):
            spec.add_mesh(name=f"fx_shell_{link}", file=stl, scale=[0.001] * 3,
                          inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
            shell = homogeneous(BOARDS[link][6])     # (set 0.3 mm back, so it can't render over the board)
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, shell[:3, :3].ravel())
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"fx_shell_{link}", pos=shell[:3, 3] + 0.0003 * T[:3, 2], quat=quat,
                          material="fx_shell", contype=0, conaffinity=0, mass=0)
            shells.append(link)
    # the rack marker (id 1, 4 cm, white margin) taped flat on the rack top over slot 3, as in the lab
    marker = cv2.aruco.generateImageMarker(vision.ARUCO, 1, 400)
    path = os.path.join(tmp, "rack_marker.png")
    cv2.imwrite(path, cv2.cvtColor(cv2.copyMakeBorder(marker, 50, 50, 50, 50, cv2.BORDER_CONSTANT, value=255),
                                   cv2.COLOR_GRAY2BGR))
    spec.add_texture(name="fx_rack_marker", type=mujoco.mjtTexture.mjTEXTURE_2D, file=path)
    spec.add_material(name="fx_rack_marker").textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "fx_rack_marker"
    half = 0.025                                   # 4 cm marker + 5 mm margin each side
    spec.add_mesh(name="fx_rack_marker", uservert=[-half, -half, 0, half, -half, 0, half, half, 0, -half, half, 0],
                  userface=[0, 1, 2, 0, 2, 3], usertexcoord=[0, 1, 1, 1, 1, 0, 0, 0],
                  inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
    spec.body("rack").add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="fx_rack_marker", material="fx_rack_marker",
                               pos=[0.09, 0.09, scene.RACK_H + 0.0005], contype=0, conaffinity=0, mass=0)
    spec.worldbody.add_camera(name="fidex_wall")
    return spec.compile(), shells


def sim_poses(model):
    """~10 arm poses (6 joint angles): grasps above the mat, a carry, places over the rack."""
    from so101 import lift, place
    down = np.array([0.0, 0.0, -1.0])
    poses = []
    for fwd, left, yaw in [(6, 0, 90), (16, 0, 60), (6, -12, 120), (16, -12, 90), (11, -6, 30), (11, 6, 150),
                           (14, 10, 90)]:
        axis = np.array([np.cos(np.radians(yaw)), np.sin(np.radians(yaw)), 0.0])
        rotation = np.column_stack([down, axis, np.cross(down, axis)])
        goal = [real.MAT_EDGE + fwd / 100, left / 100, scene.MAT_TOP + 0.03]
        poses.append(lift.ik(model, goal, rotation, [0, -0.5, 0.5, 1.2, 0, 0])[0])
    poses.append(np.array([0.3, -0.9, 0.6, 0.4, 0.5, 0.0]))                       # carry, vial held up
    for slot in ((0.26, 0.11), (0.32, 0.17)):                                    # over rack slots, vial upright
        poses.append(place.ik_axis(model, [*slot, scene.MAT_TOP + scene.RACK_H + 0.09], place.UP,
                                   [0.4, -0.6, 0.6, 0.5, 0, 0])[0])
    for q in poses:
        q[5] = 0.4                                                               # jaw part open
    return poses


def degrade(img, rng):
    """Blur, sensor noise and JPEG, roughly a C920 frame."""
    img = cv2.GaussianBlur(img, (0, 0), 0.8)
    img = np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1], cv2.IMREAD_COLOR)


def sim_wall(res, shells="~/Downloads/fidex_so101", mirror=False):
    """The board scene rendered from camera.json's pose: (model, data, renderer, the render's exact camera model)."""
    model, shells = sim_model(os.path.expanduser(shells))
    print(f"shells rendered: {shells or 'none (STLs not found: boards float on the links)'}")
    data = mujoco.MjData(model)
    cam_json = wall_camera(res)
    if mirror:     # the wall camera moved to the robot's right (mirrored in y): where the arm boards face
        flip = np.diag([1, -1, 1])
        cam_json["R"] = np.diag([-1, 1, 1]) @ np.asarray(cam_json["R"]) @ flip   # keep it right-handed
        cam_json["t"] = np.diag([-1, 1, 1]) @ np.ravel(cam_json["t"])
    # the render's own camera: camera.json's pose, the scaled focal, centred, no distortion
    width, height = res
    f = cam_json["K"][1, 1]
    # (OpenCV puts pixel centres on integers, OpenGL on half-integers: the image centre is at W/2 - 0.5)
    truth_cam = {**cam_json, "K": np.array([[f, 0, width / 2 - 0.5], [0, f, height / 2 - 0.5], [0, 0, 1]]),
                 "dist": np.zeros(5)}
    cam_id = model.camera("fidex_wall").id
    world_to_cam = np.asarray(cam_json["R"])
    model.cam_pos[cam_id] = -world_to_cam.T @ np.ravel(cam_json["t"])
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, (world_to_cam.T @ np.diag([1, -1, -1])).ravel())   # OpenCV -> MuJoCo camera axes
    model.cam_quat[cam_id] = quat
    model.cam_fovy[cam_id] = np.degrees(2 * np.arctan(height / 2 / f))
    return model, data, mujoco.Renderer(model, height, width), truth_cam


def sim_frame(model, data, renderer, q):
    """The wall camera's BGR frame of the board scene at joint angles q."""
    data.qpos[:6] = q
    mujoco.mj_forward(model, data)
    renderer.update_scene(data, "fidex_wall")
    return cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)


def cmd_sim(args):
    """Render the boards from the wall camera's pose at known joint angles; does the pipeline recover them?"""
    model, data, renderer, truth_cam = sim_wall(args.res, args.shells, args.mirror_camera)
    rig, kin, rng = make_rig(), real.Kin(), np.random.default_rng(0)
    out_dir = os.path.join(HERE, "outputs", "fidex_sim")
    os.makedirs(out_dir, exist_ok=True)
    # perturbed: servo offsets on 3 joints, camera.json 1 cm / 1 deg off, degraded image
    offsets = np.radians([0, 3, -2.5, 2, 0, 0])
    bumped = {**truth_cam, "t": np.ravel(truth_cam["t"]) + [0.01, 0, 0],
              "R": cv2.Rodrigues(np.radians([1, 0, 0]))[0] @ truth_cam["R"]}
    cases = {"clean": "readings = truth, exact camera.json, clean render",
             "servo off": "servo readings off by lift +3, elbow -2.5, wrist_flex +2 deg; exact camera.json; "
                          "blur + noise + JPEG",
             "servo + camera off": "as 'servo off', and camera.json 1 cm / 1 deg off"}
    rows = {case: [] for case in cases}
    false_4x4 = 0
    for k, q_true in enumerate(sim_poses(model)):
        img = sim_frame(model, data, renderer, q_true)
        false_4x4 += len(vision.marker_ids(img))       # our 4x4 detector must not read the 6x6 boards
        degraded = degrade(img, rng)
        for case, frame, q_read, cam_in in (("clean", img, q_true, truth_cam),
                                            ("servo off", degraded, q_true + offsets, truth_cam),
                                            ("servo + camera off", degraded, q_true + offsets, bumped)):
            fit = solve(detect(frame, rig), cam_in, q_read, rig)
            cam_err = camera_difference(fit["cam"], truth_cam)
            q_err = np.where(fit["observed"], np.degrees(fit["q"][:5] - q_true[:5]), np.nan)
            tip_err = 1000 * np.linalg.norm(kin(fit["q"])[0] - kin(q_true)[0])
            tip_servo = 1000 * np.linalg.norm(kin(q_read)[0] - kin(q_true)[0])
            rows[case].append((k, fit.get("per_board", {}), q_err, cam_err, tip_err, tip_servo, fit.get("rms", np.nan),
                               fit["camera_solved"]))
            if case == "clean":
                cv2.imwrite(os.path.join(out_dir, f"pose{k:02d}.jpg"), overlay(frame, rig, fit, q_read, truth_cam, kin))
    print(f"4x4 (our markers' dictionary) ids read off the FidEx boards: {false_4x4} over all poses")
    for case, table in rows.items():
        print(f"\n{case}: {cases[case]}")
        print("pose | markers seen per board (px side)                       | joint err (deg) pan lift elb wfx wro | "
              "cam err cm/deg | tip err mm (servo) | rms px")
        for k, boards, q_err, (cd, ca), tip, tip_servo, rms, solved in table:
            seen = " ".join(f"{link[:5]}:{n}({px:.0f})" for link, (n, px, _) in boards.items())
            errs = " ".join("  --" if np.isnan(e) else f"{e:+5.2f}" for e in q_err)
            print(f"{k:4d} | {seen:55s} | {errs} | {cd:4.2f} / {ca:4.2f}{'' if solved else ' (fixed)'} | "
                  f"{tip:5.1f} ({tip_servo:4.1f}) | {rms:.2f}")
        tips = np.array([r[4] for r in table])
        print(f"tip error: mean {tips.mean():.1f} mm, max {tips.max():.1f} mm")
    print(f"\noverlays: {out_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    check = sub.add_parser("check")
    check.add_argument("--port", required=True, help="e.g. /dev/tty.usbmodem5A7A0563651")
    check.add_argument("--id", default="lab_follower")
    check.add_argument("--camera", type=int, default=0)
    check.add_argument("--touch", action="store_true", help="capture on real.py touch's 6 mat spots, error vs truth")
    replay = sub.add_parser("replay")
    replay.add_argument("folder")
    sim = sub.add_parser("sim")
    sim.add_argument("--shells", default="~/Downloads/fidex_so101", help="folder with the printed shells' STLs")
    sim.add_argument("--mirror-camera", action="store_true",
                     help="the wall camera mirrored to the robot's right side (the side the arm boards face)")
    for p in (check, replay, sim):
        p.add_argument("--res", type=int, nargs=2, default=(1280, 720), metavar=("W", "H"))
    for p in (check, replay):
        p.add_argument("--intrinsics", help="lens calibration at --res (vision.py intrinsics --res W H --out FILE)")
        p.add_argument("--board-scale", type=float, default=1.0,
                       help="measured board side / nominal (45 mm small, 95 mm base) if the print came out scaled")
        p.add_argument("--fit-focal", action="store_true", help="also fit the focal length (needs the base board)")
    args = parser.parse_args()
    {"check": cmd_check, "replay": cmd_replay, "sim": cmd_sim}[args.cmd](args)


if __name__ == "__main__":
    main()
