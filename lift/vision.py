"""C920 -> vial pose on the mat, in the robot's frame.

  uv run python vision.py targets                         # checkerboard, aruco, vial_markers, vial_cap_strips .png: print at 100 %
  uv run python vision.py intrinsics --camera 0           # move the checkerboard around in view: lens calibration
  uv run python vision.py extrinsics --camera 0 --marker 20 15   # ArUco flat on the mat, centre 20 cm forward of
                                                          # the base axis and 15 cm left of it, top edge facing away
  uv run python vision.py detect --camera 0               # find the vial: prints its pose, writes detect.jpg + mask.jpg
  uv run python vision.py live --camera 0                 # live.jpg ~5x/s with the mat outline: realign the camera

The calibration lands in camera.json. Pictures are written to files (opencv here has no windows): open them in VS Code,
which reloads them when they change. Positions typed by hand are measured from the centre of the rotating base (the
shoulder-pan axis); the code adds PAN_XY to get the sim frame (origin at the robot base, x forward, y left, z up).

How this fits: camera (here) -> vial pose -> VialTracker (tracked.py) -> policy observation -> joint targets -> LeRobot
(real.py). The policy needs the vial's centre and axis in metres, in the robot's frame; this file turns one C920
picture into exactly that. Key ideas:
- Intrinsics vs extrinsics: intrinsics (K, dist) describe the lens itself (focal length, image centre, distortion)
  and are found once with a checkerboard. Extrinsics (R, t) say where the camera sits relative to the robot; they
  come from one ArUco marker (a printed square barcode OpenCV can locate) placed at a known spot on the mat.
- Reprojection error: project known 3D points through the fitted camera model and measure, in pixels, how far they
  land from where they were seen. Small = the model fits; it is the main sanity check for both calibrations.
- Top-down warp (homography, a 3x3 plane-to-plane mapping): since the vial lies on a flat mat, the image can be
  re-mapped into a bird's-eye map at 1 mm per pixel. Finding the vial there is plain 2D blob analysis, and a pixel
  converts straight to metres.
"""
import argparse
import json
import os
import time

import cv2
import numpy as np

from so101 import scene
from so101.lift import PAN_XY

HERE = os.path.dirname(os.path.abspath(__file__))
CAMERA_JSON = os.path.join(HERE, "camera.json")
LYING_Z = scene.MAT_TOP + 0.0158      # centre height of a vial lying on the mat (sim: 2.68 cm above the base)
# (Warping at the vial's centre height, not the mat's, keeps its axis in place: a 45 deg view shifts higher points.)
BOARD, SQUARE = (9, 6), 0.020         # checkerboard inner corners, square size (m)
MARKER = 0.10                         # ArUco side (m), DICT_4X4_50 id 0
# the printed sizes: 2026-11-19 the printer scaled to 90 % (20 -> 18 mm), so these are 0.9 x the design (12 / 20 mm).
# The detector needs the real black-square size; `targets` also prints at these, so a reprint at 100 % stays consistent.
CAP_STRIP_MARKER = 0.0108             # ArUco side (m) on the cap-side strips (vial_cap_strips.png), ids 20+
VIAL_MARKER = 0.018                   # ArUco side (m) for the vial cap's flat end (3.4 cm across), DICT_4X4_50 ids 10+
ARUCO = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
_params = cv2.aruco.DetectorParameters()
_params.adaptiveThreshWinSizeMax, _params.adaptiveThreshConstant = 73, 3   # washed-out prints (wrist cam over the rack)
DETECTOR = cv2.aruco.ArucoDetector(ARUCO, _params)
# looser: markers seen small, steeply or washed out (the rack marker from the wrist; the cap markers, ~15 px, from the
# wall camera at 2x). Not for whole-image id reads near the cap: with contrast boosting it read false ids (2026-11-22)
_loose = cv2.aruco.DetectorParameters()
_loose.adaptiveThreshWinSizeMax, _loose.minMarkerPerimeterRate = 53, 0.01
_loose.polygonalApproxAccuracyRate, _loose.perspectiveRemovePixelPerCell = 0.06, 8
_loose.perspectiveRemoveIgnoredMarginPerCell, _loose.maxErroneousBitsInBorderRate = 0.2, 0.6
_loose.errorCorrectionRate = 1.0
LOOSE_DETECTOR = cv2.aruco.ArucoDetector(ARUCO, _loose)
# Table board: 2x2 markers (ids 2-5, free: 0 extrinsics, 1 rack, 10+ cap) taped flat to the table beside the mat. Its
# corners in the robot frame are recorded once (`vision.py table`); after that every wall frame that sees it gives the
# camera's pose, so the camera can move between (or during) sessions without a new corner-drag.
TABLE_IDS, TABLE_MARKER, TABLE_GAP = (2, 3, 4, 5), 0.08, 0.02    # design marker side, gap between markers (m)
TABLE_JSON = os.path.join(HERE, "table_board.json")
MM = 0.001                            # top-down image: 1 pixel = 1 mm
# Top-down view covers the mat, 1.5 cm in from its edges (the white lightbox floor around it would look like a vial)
X0, X1 = scene.MAT_CENTER[0] - scene.MAT_HALF[0] + 0.015, scene.MAT_CENTER[0] + scene.MAT_HALF[0] - 0.015
Y0, Y1 = scene.MAT_CENTER[1] - scene.MAT_HALF[1] + 0.015, scene.MAT_CENTER[1] + scene.MAT_HALF[1] - 0.015
TOP = np.array([[0, -MM, X1], [-MM, 0, Y1], [0, 0, 1]])   # top-down pixel (u, v, 1) -> world (x, y, 1); far edge at the top
TOP_SIZE = (round((Y1 - Y0) / MM), round((X1 - X0) / MM))  # (width, height)
# Colour thresholds (OpenCV HSV: H 0-180). Cap: blue. Body: bright and grey (clear plastic lit by the white box).
# HSV (hue, saturation, value) separates colour from brightness, so "blue" stays one hue range under uneven light.
CAP_LO, CAP_HI = (95, 80, 50), (130, 255, 255)
BODY_V, BODY_S = 110, 60                  # body pixel: value > BODY_V and saturation < BODY_S  # TODO: tune on real frames
AREA = (800, 9000)                         # vial footprint in top-down pixels (mm^2): ~30 x 117 mm
# The blob's centre sits 12 mm toward the cap from the sim's vial centre (the middle of the body, cap excluded):
# 8 mm because the cap is part of the blob, the rest from the 45 deg view stretching the cap end. Measured in sim
# (60 poses, spread 6 mm). Check against a ruler on the real vial.
CAP_SHIFT = 0.012
# The vial rack (place task): yellow, 12 x 12 x 7.9 cm. Measured in the top-down map at its top face's height.
RACK_LO, RACK_HI = (15, 80, 80), (40, 255, 255)   # yellow in HSV
RACK_SIDE, RACK_H, RACK_FLOOR = 0.12, 0.079, 0.004
PLACED_AREA = 1000                          # mm^2: a standing vial's cap in detect_placed
PLACED_TOL = 0.025                          # m: cap within this of the slot centre = placed (leans in a 45 mm hole)


# ---------- camera model: K, dist (OpenCV) + R, t (world -> camera) ----------
# A world point X lands at pixel ~ K @ (R @ X + t), then lens distortion (dist) bends it. K: 3x3 focal length and
# image centre in pixels (intrinsics). R, t: rotation and translation from robot frame to camera frame (extrinsics).
# Step by step (the pinhole model): R @ X + t moves X into the camera's frame (z = straight out of the lens).
# K = [[f, 0, cx], [0, f, cy], [0, 0, 1]] then gives (f*x + cx*z, f*y + cy*z, z); dividing by z gives the pixel
# (u, v). f is the focal length in pixels; (cx, cy) is where the lens axis hits the image. dist holds the lens's
# radial / tangential distortion coefficients (OpenCV's k1, k2, p1, p2, k3), which bend straight lines near the edges.
# "~" above means "equal up to that final divide by z". The camera dict also holds "size" ([width, height]) and,
# after a real-camera check, an optional "shift" (m) correcting the detected vial position.

def save_camera(cam):
    """Write the camera dict (K, dist, R, t, size, ...) to camera.json (arrays as plain lists)."""
    with open(CAMERA_JSON, "w") as file:
        json.dump({key: np.asarray(value).tolist() for key, value in cam.items()}, file, indent=1)


def load_camera():
    """Read camera.json back into a dict of numpy arrays."""
    with open(CAMERA_JSON) as file:
        return {key: np.array(value) for key, value in json.load(file).items()}


def sim_camera(model, data, name="c920", width=640, height=480):
    """The exact camera model of a MuJoCo camera (for tests: what calibration should recover)."""
    import mujoco
    mujoco.mj_forward(model, data)
    cam = model.camera(name)
    # focal length in pixels from the vertical FOV
    focal_px = (height / 2) / np.tan(np.radians(model.cam_fovy[cam.id]) / 2)
    K = np.array([[focal_px, 0, width / 2], [0, focal_px, height / 2], [0, 0, 1]])   # image centre = middle pixel
    # MuJoCo looks down -z with y up; OpenCV: +z, y down
    cam_to_world = data.cam_xmat[cam.id].reshape(3, 3) @ np.diag([1, -1, -1])
    world_to_cam = cam_to_world.T                  # a rotation's inverse is its transpose
    # t = -R @ (camera position): then R @ X + t = R @ (X - camera position), i.e. X relative to the camera
    return {"K": K, "dist": np.zeros(5), "R": world_to_cam, "t": -world_to_cam @ data.cam_xpos[cam.id],
            "size": [width, height]}


def project(cam, points):
    """World points (n, 3) -> pixels (n, 2), through the full model above (lens distortion included)."""
    rotation_vector = cv2.Rodrigues(cam["R"])[0]   # OpenCV wants rotations as a 3-vector (axis * angle), not a matrix
    return cv2.projectPoints(np.asarray(points, float), rotation_vector, cam["t"], cam["K"],
                             cam["dist"])[0].reshape(-1, 2)


def topdown(img, cam, z=LYING_Z):
    """Warp the (undistorted) image onto the horizontal plane at height z: a 1 mm/pixel map of the mat."""
    img = cv2.undistort(img, cam["K"], cam["dist"])     # straighten lens bending first: a homography maps lines only
    rotation, translation = cam["R"], cam["t"]
    # For points with fixed z, K @ (R @ X + t) is linear in (x, y, 1): that 3x3 matrix is the plane's homography
    # (R @ X = x * R[:, 0] + y * R[:, 1] + z * R[:, 2], and the z term is a constant that joins t)
    homography = cam["K"] @ np.column_stack([rotation[:, 0], rotation[:, 1], rotation[:, 2] * z + translation])
    # (homography: plane (x, y, 1) -> pixel; this is how a pixel maps back onto the mat plane, run in reverse)
    # H @ TOP: top-down pixel -> world -> camera pixel. WARP_INVERSE_MAP: for each output pixel, sample the input there
    return cv2.warpPerspective(img, homography @ TOP, TOP_SIZE, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


# ---------- vial detection ----------

VIAL_AREA, VIAL_RATIO = 3100, 3.5     # a lying vial in the top-down map (1 mm/px): ~11 x 2.8 cm (run 151308: 3284, 3.5)


def elongation(blob):
    """Length / width of a boolean blob (square root of its pixel cloud's eigenvalue ratio)."""
    r, c = np.nonzero(blob)
    ev = np.linalg.eigvalsh(np.cov(np.c_[c, r].T.astype(float)))
    return float(np.sqrt(ev[1] / max(ev[0], 1e-6)))


def detect_vial(img, cam, z=LYING_Z):
    """Vial lying on the mat -> (centre xyz, unit axis pointing to the cap, debug picture), or None.

    Works on the top-down map: vial pixels = blue cap + bright grey body. The blob's long axis is the vial axis, and
    the cap end decides its direction. Points on the vial's axis land exactly; the silhouette spreads about evenly
    around it, so the blob's centre is close to the axis centre."""
    top = topdown(img, cam, z)                                # 1 mm/pixel bird's-eye map of the mat
    hsv = cv2.cvtColor(top, cv2.COLOR_BGR2HSV)
    cap = cv2.inRange(hsv, CAP_LO, CAP_HI) > 0                # boolean mask: blue pixels
    body = (hsv[..., 2] > BODY_V) & (hsv[..., 1] < BODY_S)    # boolean mask: bright, nearly colourless pixels
    # morphological open (erode then dilate) wipes out specks smaller than 5x5 px (5 mm) of noise
    mask = cv2.morphologyEx((cap | body).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    # join cap and body: on the real vial the dark band where the cap screws on splits them into two blobs
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    # label each separate blob (0 = background); stats[i] holds blob i's bounding box and area (pixels)
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    debug = top.copy()
    debug[mask > 0] = (0.5 * debug[mask > 0] + (0, 100, 0)).astype(np.uint8)   # tint detected pixels green
    # blobs on or against the yellow rack are not the vial (2026-11-22: the no-blue fallback below took the rack's
    # ArUco or a lit edge for the vial about half the time): over 30 % of a blob within 2 cm of yellow
    yellow = (cv2.inRange(hsv, RACK_LO, RACK_HI) > 0).astype(np.uint8)
    near_rack = cv2.dilate(yellow, np.ones((41, 41), np.uint8)) > 0
    on_top = cv2.dilate(yellow, np.ones((21, 21), np.uint8)) > 0   # within 1 cm: a vial on the rack, not beside it
    on_rack = {label for label in range(1, n_labels)
               if np.count_nonzero(near_rack & (labels == label)) > 0.3 * stats[label, cv2.CC_STAT_AREA]}
    debug[near_rack & (mask == 0)] = (0.7 * debug[near_rack & (mask == 0)]).astype(np.uint8)   # darken the ignored zone
    # the blob holding the most cap pixels, within the size range of a vial
    best, best_cap = None, 0
    for label in range(1, n_labels):
        if AREA[0] <= stats[label, cv2.CC_STAT_AREA] <= AREA[1]:
            cap_count = np.count_nonzero(cap & (labels == label))
            # the near-rack rule is for the no-blue fallbacks; a blob with the blue cap is the vial even right beside
            # the rack (2026-12-02: a vial 0-2 cm from the rack was thrown out, 5 of 5 "no vial found")
            if label in on_rack and cap_count < 30:
                continue
            # ... but not a vial lying on the rack itself (a failed place, 2026-12-02): > 60 % of it within 1 cm of
            # yellow there, 25-35 % for vials beside the rack
            if np.count_nonzero(on_top & (labels == label)) > 0.6 * stats[label, cv2.CC_STAT_AREA]:
                continue
            if cap_count > best_cap:
                best, best_cap = label, cap_count
    marks = None                                              # cap-marker pixels on the map (no-blue case)
    if best is None or best_cap < 30:
        # no blue: the cap is wrapped in a white ArUco strip (2026-11-19). First choice: the blob holding the cap's
        # markers (ids 10-47), which the wall camera reads; tape strips on the mat look like a vial body otherwise
        # (2026-11-22: the elongated-blob pick took a tape strip 6 cm from the vial)
        best, marks = None, np.zeros(img.shape[:2], np.uint8)
        # the cap markers are ~15 px in the wall image: the default detector misses them; loose at 2x reads them
        big = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        m_corners, m_ids, _ = LOOSE_DETECTOR.detectMarkers(big)
        # only markers inside the mat's outline (2 cm in): the loose detector also reads false ids on the robot by
        # the mat's far edge (id 37 in 9 of 15 runs' frames, 2026-11-22)
        c, h = np.array(scene.MAT_CENTER[:2]), np.array(scene.MAT_HALF[:2]) - 0.02
        mat = project(cam, [[*(c + h * sx), z] for sx in ([1, 1], [1, -1], [-1, -1], [-1, 1])]).astype(np.float32)
        for four, marker_id in zip(m_corners, [] if m_ids is None else m_ids.ravel()):
            four = four.reshape(4, 2) / 2
            if 10 <= marker_id <= 47 and cv2.pointPolygonTest(mat, tuple(map(float, four.mean(0))), False) > 0:
                cv2.fillConvexPoly(marks, four.astype(np.int32), 255)
        if marks.any():
            marks = topdown(cv2.dilate(marks, np.ones((15, 15), np.uint8))[..., None].repeat(3, 2), cam, z)[..., 0] > 0
            overlap = {label: np.count_nonzero(marks & (labels == label)) for label in range(1, n_labels)
                       if AREA[0] <= stats[label, cv2.CC_STAT_AREA] <= AREA[1] and label not in on_rack
                       and elongation(labels == label) > 2.0}       # vial-shaped: long and thin
            best = max(overlap, key=overlap.get) if overlap and max(overlap.values()) > 0 else None
        if best is None:
            # no markers either: the most elongated vial-sized blob
            # the most vial-like blob: area and length/width closest to a lying vial's (~3100 mm2, ~3.5). Not the
            # most elongated: that was a thin bright line along the mat's edge (ratio 22; 2026-11-22, run 151308)
            unlike = {label: abs(np.log(stats[label, cv2.CC_STAT_AREA] / VIAL_AREA)) + abs(np.log(elongation(labels == label) / VIAL_RATIO))
                      for label in range(1, n_labels)
                      if AREA[0] <= stats[label, cv2.CC_STAT_AREA] <= AREA[1] and label not in on_rack}
            unlike = {k: v for k, v in unlike.items() if v < 1.0}      # roughly vial-sized and vial-shaped only
            best = min(unlike, key=unlike.get) if unlike else None
        best_cap = 0
        if best is None:
            return None
    rows, cols = np.nonzero(labels == best)                   # pixel coordinates (v = row, u = column)
    pixels = np.column_stack([cols, rows]).astype(float)      # as (u, v) points
    centre = pixels.mean(0)
    # principal axes of the pixel cloud: the eigenvector with the larger eigenvalue points along the vial
    # (eigh returns eigenvalues in ascending order, so column 1 is the long axis, column 0 the short one)
    eigenvalues, eigenvectors = np.linalg.eigh(np.cov((pixels - centre).T))
    long_axis = eigenvectors[:, 1]                            # long axis (pixels)
    on_vial = None if marks is None or marks.dtype != bool else marks & (labels == best)
    # cue: what told the cap end apart, for the log (the centre's CAP_SHIFT was measured on the blue-cap vial)
    if best_cap >= 30:
        cue = "blue cap"
        cap_rows, cap_cols = np.nonzero(cap & (labels == best))
        cap_side = (np.array([cap_cols.mean(), cap_rows.mean()]) - centre) @ long_axis
    elif on_vial is not None and np.count_nonzero(on_vial) > 20:   # the cap markers sit on the cap end
        cue = "cap markers"
        cap_rows, cap_cols = np.nonzero(on_vial)
        cap_side = (np.array([cap_cols.mean(), cap_rows.mean()]) - centre) @ long_axis
    else:   # no blue cap (wrapped in an ArUco strip): the cap end is the one with black marker squares inside the
            # vial's outline; the clear conical end has none. (Width failed: the black squares drop out of the mask.)
        grid = np.indices(hsv.shape[:2])[::-1].reshape(2, -1).T.astype(float)        # every top-down pixel (u, v)
        g = grid - centre
        along = g[:, 0] * long_axis[0] + g[:, 1] * long_axis[1]
        across = np.abs(g[:, 0] * eigenvectors[0, 0] + g[:, 1] * eigenvectors[1, 0])
        d = pixels - centre
        half = np.ptp(d[:, 0] * long_axis[0] + d[:, 1] * long_axis[1]) / 2       # (no matmul: numpy's macOS warnings)
        dark = hsv[..., 2].reshape(-1) < 70
        inside = (across < 12) & (np.abs(along) < half)                                # 12 mm: within the body's radius
        cap_side = np.count_nonzero(dark & inside & (along > half / 2)) - np.count_nonzero(dark & inside & (along < -half / 2))
        cue = "dark squares"
    if cap_side < 0:
        long_axis = -long_axis                                # point it at the cap
    x, y, _ = TOP @ [*centre, 1]                              # top-down pixel -> robot-frame metres
    axis = TOP[:2, :2] @ long_axis                            # a direction: rotate/scale only, no offset
    axis /= np.linalg.norm(axis)
    x, y = np.array([x, y]) - CAP_SHIFT * axis + cam.get("shift", np.zeros(2))   # measured real-camera offset (m)
    # ~ extent (mm) of a uniform bar (its length is sqrt(12) ~ 3.5, rounded to 4, times the std along it)
    length, width = 4 * np.sqrt(eigenvalues[1]) * MM * 1000, 4 * np.sqrt(eigenvalues[0]) * MM * 1000
    cv2.line(debug, tuple(int(c) for c in centre), tuple(int(c) for c in centre + 60 * long_axis), (0, 0, 255), 2)
    cv2.circle(debug, tuple(int(c) for c in centre), 4, (0, 0, 255), -1)
    return np.array([x, y, z]), np.array([*axis, 0.0]), {"debug": debug, "length_mm": length, "width_mm": width,
                                                         "cue": cue}


# ---------- calibration ----------

def marker_corners(fwd, left, z=scene.MAT_TOP, size=MARKER):
    """World corners of the printed marker, flat at (fwd, left) from the base axis with its top edge facing away
    from the robot (+x), in ArUco's order: top-left, top-right, bottom-right, bottom-left."""
    centre_x, centre_y, half = fwd + PAN_XY[0], left + PAN_XY[1], size / 2
    return np.array([[centre_x + half, centre_y + half, z], [centre_x + half, centre_y - half, z],
                     [centre_x - half, centre_y - half, z], [centre_x - half, centre_y + half, z]])


def find_marker(img, marker_id=0):
    """Pixel corners (4, 2) of ArUco marker marker_id in the image, or None if it isn't seen."""
    corners, ids, _ = DETECTOR.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    if ids is None or marker_id not in ids.ravel():
        return None
    return corners[list(ids.ravel()).index(marker_id)].reshape(4, 2)


def marker_ids(img):
    """Ids of every ArUco marker (DICT_4X4_50) seen in the image."""
    _, ids, _ = DETECTOR.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    return [] if ids is None else sorted(ids.ravel().tolist())


def extrinsics(img, cam, fwd, left, size=MARKER, marker_id=0, pixel_corners=None):
    """Camera pose from the marker: returns cam with R, t filled in, and the reprojection error (pixels)."""
    if pixel_corners is None:
        pixel_corners = find_marker(img, marker_id)
    if pixel_corners is None:
        return None, None
    world = marker_corners(fwd, left, size=size)
    # solvePnP: given 3D points and where they appear in the image, find the camera pose (R, t) that explains it.
    # IPPE is the fast, accurate variant for points that all lie on one plane, like a marker's four corners.
    centre = world.mean(0)     # IPPE wants the points at z = 0: solve around the marker centre, then shift back
    # a flat marker has two mirror-image solutions; keep the one with the camera above the mat
    _, rvecs, tvecs, _ = cv2.solvePnPGeneric(world - centre, pixel_corners, cam["K"], cam["dist"],
                                             flags=cv2.SOLVEPNP_IPPE)
    for rvec, tvec in zip(rvecs, tvecs):    # rvec: rotation as axis * angle (Rodrigues), tvec: translation
        rotation = cv2.Rodrigues(rvec)[0]
        # the solve used points shifted by -centre: R @ (X - c) + tvec = R @ X + (tvec - R @ c)
        translation = tvec.ravel() - rotation @ centre
        if (-rotation.T @ translation)[2] > centre[2]:   # -R.T @ t is the camera's position in the robot frame
            break
    cam = {**cam, "R": rotation, "t": translation}
    # reprojection error: worst pixel distance between the detected corners and the model's prediction of them
    return cam, float(np.abs(project(cam, world) - pixel_corners).max())


def table_layout(size):
    """{id: (4, 3) corners} of the table board's 2x2 markers in the board's own frame (z = 0), for a marker side size (m).
    The gap scales with the marker, so a print scaled by the printer keeps its layout."""
    pitch = size * (1 + TABLE_GAP / TABLE_MARKER)
    square = np.array([[0, 0, 0], [size, 0, 0], [size, -size, 0], [0, -size, 0]])   # ArUco order: TL, TR, BR, BL
    return {marker_id: square + [k % 2 * pitch, -(k // 2) * pitch, 0] for k, marker_id in enumerate(TABLE_IDS)}


def table_pose(img, cam):
    """The camera's pose from the table board (FidEx's base-board idea): cam with R, t from this frame, or None if
    table_board.json is missing, fewer than 2 of its markers are seen or the fit is off by more than 2 px rms.
    Uses cam's K / dist, so it works at any resolution."""
    if not os.path.exists(TABLE_JSON):
        return None
    with open(TABLE_JSON) as f:
        world = {int(k): np.array(v) for k, v in json.load(f)["corners"].items()}
    corners, ids, _ = DETECTOR.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    seen = [] if ids is None else [(i, c.reshape(4, 2)) for i, c in zip(ids.ravel(), corners) if i in world]
    if len(seen) < 2:
        return None
    points = np.concatenate([world[i] for i, _ in seen])
    pixels = np.concatenate([c for _, c in seen]).astype(float)
    # a small flat board seen from afar has two poses that both fit within ~1 px (the mirror ambiguity): 2026-12-02 the
    # pick flipped between frames and put the board's corners on the rack. IPPE gives both; keep the one whose
    # orientation is closest to cam's own (camera.json / camera_arm.json: right to a few degrees), then refine
    ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(points, pixels, cam["K"], cam["dist"], flags=cv2.SOLVEPNP_IPPE)
    if not ok or not len(rvecs):
        return None
    prior = np.asarray(cam["R"], float)
    turn = [np.degrees(np.arccos(np.clip((np.trace(prior.T @ cv2.Rodrigues(r)[0]) - 1) / 2, -1, 1))) for r in rvecs]
    best = int(np.argmin(turn))
    rvec, tvec = cv2.solvePnPRefineLM(points, pixels, cam["K"], cam["dist"], rvecs[best].copy(), tvecs[best].copy())
    rms = np.sqrt(np.mean(np.sum((cv2.projectPoints(points, rvec, tvec, cam["K"], cam["dist"])[0].reshape(-1, 2)
                                  - pixels) ** 2, axis=1)))
    if rms > 2.0:
        return None
    return {**cam, "R": cv2.Rodrigues(rvec)[0], "t": tvec.ravel(), "table": f"{len(seen)} markers, {rms:.1f} px rms"}


def draw_mat(img, cam):
    """The sim's mat outline and the robot frame axes drawn on the image: they should sit on the real ones."""
    centre, half = scene.MAT_CENTER, scene.MAT_HALF
    mat = [[centre[0] + sx * half[0], centre[1] + sy * half[1], scene.MAT_TOP]
           for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))]   # the mat's 4 corners (sx, sy: which side)
    cv2.polylines(img, [project(cam, mat).astype(np.int32)], True, (0, 255, 255), 2)
    origin = [PAN_XY[0], PAN_XY[1], scene.MAT_TOP]      # the base axis, at mat height
    for axis, colour in (((0.1, 0, 0), (0, 0, 255)), ((0, 0.1, 0), (0, 255, 0))):   # x red, y green
        ends = project(cam, [origin, np.add(origin, axis)]).astype(int)   # 10 cm arrow, as pixels
        cv2.arrowedLine(img, tuple(ends[0]), tuple(ends[1]), colour, 2)
    return img


# ---------- capture ----------

def open_camera(index, width=640, height=480):
    """Open an OpenCV camera (e.g. the C920) at the given resolution."""
    cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        raise SystemExit(f"camera {index} didn't open (macOS: allow camera access for the terminal / VS Code)")
    # auto-exposure needs ~1 s after opening: 2026-12-02 every batch's first scene frame came out half as bright (52 vs
    # ~107) and found no vial. Read frames until the brightness settles (at most ~3 s)
    last = None
    for _ in range(90):
        ok, img = cap.read()
        if not ok:
            continue
        level = float(img.mean())
        if last is not None and abs(level - last) < 0.5 and level > 20:
            break
        last = level
    return cap


_VIEW = {}                     # show(): which window kind works here, and the matplotlib window's parts


def show(title, img):
    """Show a BGR frame in a window; returns the key pressed ("" if none), or None once the window is closed.
    cv2.imshow where OpenCV has a GUI (macOS); else a matplotlib window (Windows laptop, 2026-12-02: the project's
    opencv-python-headless has no imshow). In the matplotlib window q closes it, as everywhere."""
    if _VIEW.get("cv2", True):
        try:
            cv2.imshow(title, img)
            key = cv2.waitKey(30) & 0xFF
            _VIEW["cv2"] = True
            return "" if key == 255 else chr(key)
        except cv2.error:                     # headless build: no window support
            _VIEW["cv2"] = False
    import matplotlib.pyplot as plt
    if "fig" not in _VIEW:
        plt.ion()
        fig, ax = plt.subplots(figsize=(img.shape[1] / 100, img.shape[0] / 100))
        ax.axis("off")
        fig.subplots_adjust(0, 0, 1, 1)
        keys = []
        fig.canvas.mpl_connect("key_press_event", lambda event: keys.append(event.key or ""))
        fig.canvas.manager.set_window_title(title)
        _VIEW.update(fig=fig, artist=ax.imshow(img[:, :, ::-1]), keys=keys)
    if not plt.fignum_exists(_VIEW["fig"].number):    # closed (q, or the window's close button)
        return None
    _VIEW["artist"].set_data(img[:, :, ::-1])         # BGR -> RGB
    plt.pause(0.03)
    return _VIEW["keys"].pop(0) if _VIEW["keys"] else ""


def close_windows():
    """Close what show() opened."""
    if _VIEW.get("cv2"):
        cv2.destroyAllWindows()
    if "fig" in _VIEW:
        import matplotlib.pyplot as plt
        plt.close(_VIEW.pop("fig"))


def grab(cap):
    """One fresh BGR frame (OpenCV's channel order: blue, green, red)."""
    for _ in range(5):            # drop stale buffered frames
        cap.grab()
    ok, img = cap.read()
    if not ok:
        raise SystemExit("camera read failed")
    return img


def cmd_targets(args):
    """Write printable calibration targets: a checkerboard (intrinsics) and an ArUco marker (extrinsics)."""
    dpi = 300
    to_pixels = lambda metres: round(metres / 0.0254 * dpi)    # length on paper -> printer pixels (1 in = 2.54 cm)
    square_px = to_pixels(SQUARE)
    # (row + column) % 2 alternates 0 / 1 like a chessboard; np.kron blows each cell up to a square_px block
    board = np.kron((np.indices((BOARD[1] + 1, BOARD[0] + 1)).sum(0) % 2) * 255,
                    np.ones((square_px, square_px))).astype(np.uint8)
    cv2.imwrite(os.path.join(HERE, "checkerboard.png"),
                cv2.copyMakeBorder(board, square_px, square_px, square_px, square_px, cv2.BORDER_CONSTANT, value=255))
    marker = cv2.aruco.generateImageMarker(ARUCO, 0, to_pixels(MARKER))
    border = to_pixels(0.01)                                  # 1 cm white margin: ArUco needs a light border
    cv2.imwrite(os.path.join(HERE, "aruco.png"),
                cv2.copyMakeBorder(marker, border, border, border, border, cv2.BORDER_CONSTANT, value=255))
    # vial cap markers: a letter page (300 dpi) of 20 mm and 16 mm markers, each in a 34 mm circle (the cap's end)
    page = np.full((3300, 2550), 255, np.uint8)
    cell = to_pixels(0.045)
    for row, (side, ids) in enumerate([(VIAL_MARKER, range(10, 14)), (VIAL_MARKER, range(14, 18)),
                                       (0.016, range(10, 14)), (0.016, range(14, 18))]):
        for col, marker_id in enumerate(ids):
            cx, cy = to_pixels(0.02) + col * cell + cell // 2, to_pixels(0.025) + row * (cell + to_pixels(0.008)) + cell // 2
            cv2.circle(page, (cx, cy), to_pixels(0.017), 170, 2)          # cut line: the cap's end, 34 mm
            m = cv2.aruco.generateImageMarker(ARUCO, marker_id, to_pixels(side))
            page[cy - m.shape[0] // 2:cy - m.shape[0] // 2 + m.shape[0], cx - m.shape[1] // 2:cx - m.shape[1] // 2 + m.shape[1]] = m
            cv2.putText(page, f"{marker_id} / {side * 1000:.0f}mm", (cx - to_pixels(0.016), cy + to_pixels(0.022)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, 0, 2)
    bar_y = page.shape[0] - to_pixels(0.03)                               # 5 cm scale bar: check the print size
    page[bar_y:bar_y + 12, to_pixels(0.02):to_pixels(0.07)] = 0
    cv2.putText(page, "50 mm: measure this after printing (must be exactly 50 mm)", (to_pixels(0.08), bar_y + 12),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 2)
    cv2.imwrite(os.path.join(HERE, "vial_markers.png"), page)
    # cap side strips: wrap one around the cap's side (10.7 cm around, 16.6 mm tall); 4 markers, 1/4 turn apart, so
    # one faces the wrist camera whatever way the vial lies (sim: readable 40-57 % of approach steps, every scene)
    page = np.full((3300, 2550), 255, np.uint8)
    length, height, side = to_pixels(2 * np.pi * 0.017), to_pixels(0.0166), to_pixels(CAP_STRIP_MARKER)
    for strip in range(7):                                  # ids 20-47 (DICT_4X4_50 stops at 49)
        x0, y0 = to_pixels(0.02), to_pixels(0.02) + strip * to_pixels(0.03)
        cv2.rectangle(page, (x0, y0), (x0 + length, y0 + height), 170, 2)          # cut line: the strip
        for k in range(4):
            m = cv2.aruco.generateImageMarker(ARUCO, 20 + 4 * strip + k, side)
            cx = x0 + (2 * k + 1) * length // 8
            page[y0 + (height - side) // 2:y0 + (height - side) // 2 + side, cx - side // 2:cx - side // 2 + side] = m
        cv2.putText(page, f"ids {20 + 4 * strip}-{23 + 4 * strip}", (x0 + length + to_pixels(0.005), y0 + height // 2 + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, 0, 2)
    bar_y = page.shape[0] - to_pixels(0.03)
    page[bar_y:bar_y + 12, to_pixels(0.02):to_pixels(0.07)] = 0
    cv2.putText(page, "50 mm: measure this after printing (must be exactly 50 mm)", (to_pixels(0.08), bar_y + 12),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 2)
    cv2.imwrite(os.path.join(HERE, "vial_cap_strips.png"), page)
    # table board: 2x2 markers, ids 2-5, 8 cm with 2 cm gaps (table_layout), on one letter page with a scale bar
    page = np.full((3300, 2550), 255, np.uint8)
    side, pitch, x0 = to_pixels(TABLE_MARKER), to_pixels(TABLE_MARKER + TABLE_GAP), to_pixels(0.02)
    for k, marker_id in enumerate(TABLE_IDS):
        y, x = x0 + k // 2 * pitch, x0 + k % 2 * pitch
        page[y:y + side, x:x + side] = cv2.aruco.generateImageMarker(ARUCO, marker_id, side)
    bar_y = x0 + 2 * pitch + to_pixels(0.02)
    page[bar_y:bar_y + 12, x0:x0 + to_pixels(0.05)] = 0
    cv2.putText(page, "50 mm: check the print. Then measure one black square (vision.py table --size CM)",
                (x0, bar_y + 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 2)
    cv2.imwrite(os.path.join(HERE, "table_board.png"), page)
    print(f"wrote checkerboard.png ({SQUARE * 1000:.0f} mm squares) and aruco.png ({MARKER * 100:.0f} cm marker) at {dpi} dpi.\n"
          "Print at 100 % ('actual size'), then measure: if a square or the marker came out a different size, "
          "change SQUARE / MARKER at the top of vision.py.")


def cmd_intrinsics(args):
    """Lens calibration: collect still checkerboard views, fit K and dist, save them to camera.json."""
    cap = open_camera(args.camera, *args.res)
    board, square = tuple(args.board), args.square / 1000
    # the board's inner corners in its own frame (flat, z = 0, square apart): the known 3D points of every view
    board_points = np.zeros((board[0] * board[1], 3), np.float32)
    board_points[:, :2] = np.indices(board).T.reshape(-1, 2) * square
    # object_points / image_points: per kept view, the board's 3D corners and where they were seen (pixels)
    object_points, image_points, last, prev = [], [], 0, None
    print(f"Hold the checkerboard in view at different distances and tilts, pausing still at each. Collecting "
          f"{args.frames} views (preview: calib.jpg)...")
    while len(image_points) < args.frames:
        img = grab(cap)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ok, corners = cv2.findChessboardCorners(gray, board)
        # only views where the board is held still: a moving board blurs and was the main source of error
        still = ok and prev is not None and np.abs(corners - prev).max() < 3.0
        prev = corners if ok else None
        if still and time.time() - last > 1.0:
            # refine corner positions to a fraction of a pixel
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                       (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
            object_points.append(board_points)
            image_points.append(corners)
            last = time.time()
            print(f"  view {len(image_points)}/{args.frames}")
        cv2.drawChessboardCorners(img, board, corners, ok)
        cv2.imwrite(os.path.join(HERE, "calib.jpg"), img)
    height, width = gray.shape
    # square pixels and a plain lens model: with free fx/fy and k3, few views fit a wrong answer at low RMS
    # (session 2: fy = 2.1 fx, k3 = 25, vial off by 2 cm)
    flags = cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_ZERO_TANGENT_DIST
    if not args.wide:                  # the 120 deg wrist lens bends too much for k1, k2 alone: --wide frees k3
        flags |= cv2.CALIB_FIX_K3
    # starting guess for K: focal length = image width (roughly a 53 deg view), centre = middle of the image
    calib = lambda objects, images: cv2.calibrateCamera(
        objects, images, (width, height), np.array([[width, 0, width / 2], [0, width, height / 2], [0, 0, 1.0]]), None,
        flags=flags)
    # one fit finds K and dist shared by all views, plus each view's board pose (rv, tv), minimising reprojection error
    rms, K, dist, rvecs, tvecs = calib(object_points, image_points)
    # each view's RMS reprojection error under the shared fit
    view_errors = [np.sqrt(np.mean((cv2.projectPoints(obj, rvec, tvec, K, dist)[0] - seen) ** 2) * 2)
                   for obj, rvec, tvec, seen in zip(object_points, rvecs, tvecs, image_points)]
    # drop the worst fifth (blurred or curled-paper views)
    keep = np.argsort(view_errors)[:int(0.8 * len(view_errors))]
    rms, K, dist, _, _ = calib([object_points[i] for i in keep], [image_points[i] for i in keep])
    print(f"{width}x{height}, focal {K[0, 0]:.0f} px, kept {len(keep)}/{len(view_errors)} views. "
          f"RMS reprojection error {rms:.2f} px (under 0.5 is good, over 1 means redo it)")
    if args.out:                       # e.g. the wrist camera: its own file, camera.json untouched
        with open(os.path.join(HERE, args.out), "w") as f:
            json.dump({"K": K.tolist(), "dist": dist.ravel().tolist(), "size": [width, height], "rms": rms}, f, indent=1)
        print(f"saved {args.out}")
        return
    cam = load_camera() if os.path.exists(CAMERA_JSON) else {}
    save_camera({**cam, "K": K, "dist": dist.ravel(), "size": [width, height]})
    print(f"saved {CAMERA_JSON}; next: extrinsics")


def cmd_extrinsics(args):
    """Camera pose from one photo of the ArUco marker at a measured spot; saved to camera.json."""
    cam, img = load_camera(), grab(open_camera(args.camera))
    new_cam, err = extrinsics(img, cam, args.marker[0] / 100, args.marker[1] / 100, args.size / 100)
    if new_cam is None:
        raise SystemExit("marker not found (aruco.png, id 0): is it flat, lit and fully in view?")
    new_cam.pop("shift", None)              # an offset measured against the old pose no longer applies
    save_camera(new_cam)
    cv2.imwrite(os.path.join(HERE, "extrinsics.jpg"), draw_mat(img, new_cam))
    pos = -new_cam["R"].T @ new_cam["t"]    # camera centre in the robot frame (should match where it's mounted)
    print(f"camera at x {100 * pos[0]:.1f}, y {100 * pos[1]:.1f}, z {100 * pos[2]:.1f} cm (robot frame); "
          f"marker reprojection error {err:.1f} px.\nCheck extrinsics.jpg: the yellow outline should sit on the mat "
          "edges (if the mat is where the sim puts it) and the red arrow should point forward from the base axis.")


def cmd_table(args):
    """Record the table board's corners in the robot frame, through camera.json's pose (fresh corner-drag first).
    Each later wall frame that sees the board then solves the camera pose by itself (table_pose)."""
    cam = load_camera()
    cap = open_camera(args.camera, *cam["size"].astype(int))
    layout = table_layout(args.size / 100)
    found = {}                                           # id -> list of (4, 3) robot-frame corners, one per frame
    for _ in range(10):
        corners, ids, _ = DETECTOR.detectMarkers(cv2.cvtColor(grab(cap), cv2.COLOR_BGR2GRAY))
        seen = [] if ids is None else [(i, c.reshape(4, 2)) for i, c in zip(ids.ravel(), corners) if i in layout]
        if len(seen) < 2:
            continue
        ok, rvec, tvec = cv2.solvePnP(np.concatenate([layout[i] for i, _ in seen]),
                                      np.concatenate([c for _, c in seen]).astype(float), cam["K"], cam["dist"],
                                      flags=cv2.SOLVEPNP_SQPNP)
        board_R = cv2.Rodrigues(rvec)[0]
        for i, _ in seen:                                # board frame -> camera frame -> robot frame
            found.setdefault(int(i), []).append((layout[i] @ board_R.T + tvec.ravel() - cam["t"]) @ cam["R"])
    if len(found) < 2:
        raise SystemExit(f"table board not found (ids {TABLE_IDS}): is it flat, lit and in view?")
    corners = {i: np.median(v, axis=0) for i, v in found.items()}
    with open(TABLE_JSON, "w") as f:
        json.dump({"corners": {str(i): c.tolist() for i, c in corners.items()}, "size_cm": args.size}, f, indent=1)
    centre = np.concatenate(list(corners.values())).mean(0)
    print(f"saved {TABLE_JSON}: markers {sorted(corners)}, board centre {100 * (centre[0] - PAN_XY[0]):.1f} fwd "
          f"{100 * (centre[1] - PAN_XY[1]):.1f} left, height {100 * (centre[2] - scene.MAT_TOP):+.1f} cm vs the mat "
          "top (a board on the table should read about minus the mat's thickness; far off = redo the corner-drag)")


def detect_rack(img, cam):
    """Yellow rack on the mat -> (near-right corner xy, yaw in rad, debug picture), or None.

    Works on the top-down map at the height of the rack's top face, where the top face is drawn true to size. The
    wall facing the camera smears into the map on the camera's side (+y), so only the clean edges are used: the
    rows (x) it spans, and the edge farthest from the camera (-y), whose slope gives the yaw.
    ponytail: within 1 mm / 0.1 deg up to 6 deg of turn (sim renders), 4 mm / 3 deg at 10 deg; bigger turns need a
    proper rectangle fit (e.g. on the hole centres)."""
    z = scene.MAT_TOP + RACK_H
    top = topdown(img, cam, z)
    mask = cv2.inRange(cv2.cvtColor(top, cv2.COLOR_BGR2HSV), RACK_LO, RACK_HI)   # yellow pixels (255) vs the rest (0)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))   # drop specks (as in detect_vial)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n_labels < 2:                    # only the background: nothing yellow
        return None
    best = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])                  # the biggest yellow blob
    if stats[best, cv2.CC_STAT_AREA] < 0.5 * (RACK_SIDE / MM) ** 2:     # not even half a top face: not the rack
        return None
    blob = labels == best
    rows = np.where(blob.sum(1) > 0)[0]                                 # image rows the blob touches
    span = rows.max() - rows.min()
    mid = rows[(rows > rows.min() + 0.1 * span) & (rows < rows.max() - 0.1 * span)]   # skip the ragged ends
    far = np.array([[v, np.where(blob[v])[0].max()] for v in mid])      # (row, rightmost column) = the -y edge
    slope, intercept = np.polyfit(far[:, 0], far[:, 1], 1)             # column = slope * row + intercept
    v_mid = (rows.min() + rows.max()) / 2   # the square's row span is symmetric about its centre, turned or not
    x_mid, y_far, _ = TOP @ [slope * v_mid + intercept, v_mid, 1]          # the far edge, level with the centre
    yaw = np.arctan(slope)            # rows run along -x and columns along -y, so the edge's turn is atan(slope)
    cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
    centre = np.array([x_mid, y_far + RACK_SIDE / 2 / cos_yaw])   # half a side in from the far edge, measured along y
    # back to the near-right corner: centre minus half a side along both of the rack's turned edges
    corner = centre - RACK_SIDE / 2 * np.array([cos_yaw - sin_yaw, sin_yaw + cos_yaw])
    debug = top.copy()
    debug[blob] = (0.5 * debug[blob] + (0, 0, 120)).astype(np.uint8)
    return corner, float(yaw), debug


def rack_slot(corner, yaw, k):
    """Centre (x, y) of slot k (0 near-right, 1 far-right, 2 near-left, 3 far-left) of a rack at (corner, yaw)."""
    offset = np.array([[0.03, 0.03], [0.09, 0.03], [0.03, 0.09], [0.09, 0.09]])[k]   # in the rack's own frame (m)
    cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
    # rotate the offset by yaw (2D rotation matrix), then add the corner
    return np.asarray(corner) + [cos_yaw * offset[0] - sin_yaw * offset[1], sin_yaw * offset[0] + cos_yaw * offset[1]]


def detect_placed(img, cam, slot):
    """After a place attempt (arm swung aside): (distance in m from slot centre to the cap of a vial standing in the
    rack, debug picture), or (None, debug) if no standing vial's cap is seen. Looks for the blue cap in the top-down
    map at the height of a standing vial's cap top, where a standing cap is drawn round and true to size."""
    z = scene.MAT_TOP + RACK_FLOOR + scene.VIAL_L + 0.0166      # cap top of a vial standing on the slot floor
    top = topdown(img, cam, z)
    cap = cv2.morphologyEx(cv2.inRange(cv2.cvtColor(top, cv2.COLOR_BGR2HSV), CAP_LO, CAP_HI),
                           cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(cap)
    debug = top.copy()
    debug[cap > 0] = (0.5 * debug[cap > 0] + (0, 120, 0)).astype(np.uint8)
    best = None                         # smallest cap-to-slot distance seen so far (m)
    for label in range(1, n_labels):
        # a standing cap shows its top and part of its side: >= 1000 mm^2 (sim 1190, real 1321). A lying cap seen
        # from the side lands elsewhere in this map and smaller (sim 430-790, real failures 250-410)
        if stats[label, cv2.CC_STAT_AREA] >= PLACED_AREA:
            dist = np.linalg.norm(np.array(TOP @ [*centroids[label], 1])[:2] - slot)
            best = dist if best is None or dist < best else best
    return best, debug


def cmd_detect(args):
    """One frame: find the rack and the vial, print their poses, write annotated pictures."""
    cam, img = load_camera(), grab(open_camera(args.camera))
    cv2.imwrite(os.path.join(HERE, "frame.jpg"), img)
    rack = detect_rack(img, cam)
    if rack:
        corner, yaw, _ = rack
        z = scene.MAT_TOP + RACK_H
        slot_centres = [rack_slot(corner, yaw, k) for k in range(4)]
        # the rack's top face outline: its 4 corners rotated by yaw about the near-right corner
        outline = [[*(np.asarray(corner) + [np.cos(yaw) * dx - np.sin(yaw) * dy, np.sin(yaw) * dx + np.cos(yaw) * dy]),
                    z] for dx, dy in ((0, 0), (RACK_SIDE, 0), (RACK_SIDE, RACK_SIDE), (0, RACK_SIDE))]
        cv2.polylines(img, [project(cam, outline).astype(int)], True, (255, 0, 255), 2)
        for pixel in project(cam, [[*slot, z] for slot in slot_centres]).astype(int):
            cv2.drawMarker(img, tuple(pixel), (255, 0, 255), cv2.MARKER_CROSS, 12, 2)
        rack_fwd, rack_left = 100 * (np.asarray(corner) - PAN_XY)
        print(f"rack: near-right corner {rack_fwd:.1f} cm forward, {rack_left:.1f} cm left of the base axis, "
              f"turned {np.degrees(yaw):.1f} deg")
    found = detect_vial(img, cam)
    if found is None:
        cv2.imwrite(os.path.join(HERE, "mask.jpg"), topdown(img, cam))
        raise SystemExit("no vial found. mask.jpg shows the top-down map; tune CAP_* / BODY_* in vision.py")
    pos, axis, info = found
    cv2.imwrite(os.path.join(HERE, "mask.jpg"), info["debug"])
    ends = project(cam, [pos, pos + 0.06 * axis]).astype(int)   # a 6 cm arrow from the centre toward the cap
    cv2.arrowedLine(img, tuple(ends[0]), tuple(ends[1]), (0, 0, 255), 2)
    cv2.imwrite(os.path.join(HERE, "detect.jpg"), draw_mat(img, cam))
    fwd, left = 100 * (pos[:2] - PAN_XY)
    print(f"vial centre {fwd:.1f} cm forward, {left:.1f} cm left of the base axis; cap pointing "
          f"{np.degrees(np.arctan2(axis[1], axis[0])):.0f} deg (0 = away from the robot, 90 = left). "
          f"Blob {info['length_mm']:.0f} x {info['width_mm']:.0f} mm.")


def cmd_live(args):
    """Rewrite live.jpg ~5 times a second with the sim's mat outline drawn on: open it in VS Code (it reloads on
    change) and move the camera until the yellow outline sits on the mat edges. Ctrl-C to stop."""
    cam, cap = load_camera(), open_camera(args.camera)
    print("writing live.jpg (open it in VS Code); Ctrl-C to stop")
    try:
        while True:
            cv2.imwrite(os.path.join(HERE, "live.jpg"), draw_mat(grab(cap), cam))
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass


def main():
    """Command line: vision.py targets | intrinsics | extrinsics | detect | live (see the module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="cmd", required=True)
    subparsers.add_parser("targets")
    for name in ("intrinsics", "extrinsics", "detect", "live", "table"):
        subparser = subparsers.add_parser(name)
        subparser.add_argument("--camera", type=int, default=0, help="OpenCV camera index (try 0, 1, 2)")
    subparsers.choices["intrinsics"].add_argument("--frames", type=int, default=20)
    subparsers.choices["intrinsics"].add_argument("--res", type=int, nargs=2, default=(640, 480), metavar=("W", "H"))
    subparsers.choices["intrinsics"].add_argument("--board", type=int, nargs=2, default=BOARD, metavar=("COLS", "ROWS"),
                                                  help="inner corners (squares minus one) each way")
    subparsers.choices["intrinsics"].add_argument("--square", type=float, default=1000 * SQUARE, help="square side, mm")
    subparsers.choices["intrinsics"].add_argument("--out", help="save here instead of camera.json (e.g. wrist_camera.json)")
    subparsers.choices["intrinsics"].add_argument("--wide", action="store_true", help="fit k3 too (wide-angle lens)")
    subparsers.choices["extrinsics"].add_argument("--marker", type=float, nargs=2, required=True,
                                                  metavar=("FWD_CM", "LEFT_CM"))
    subparsers.choices["extrinsics"].add_argument("--size", type=float, default=100 * MARKER,
                                                  help="measured side of the black square, cm (if it printed scaled)")
    subparsers.choices["table"].add_argument("--size", type=float, default=100 * TABLE_MARKER,
                                             help="measured side of one black square, cm (if it printed scaled)")
    args = parser.parse_args()
    {"targets": cmd_targets, "intrinsics": cmd_intrinsics, "extrinsics": cmd_extrinsics,
     "detect": cmd_detect, "live": cmd_live, "table": cmd_table}[args.cmd](args)


if __name__ == "__main__":
    main()
