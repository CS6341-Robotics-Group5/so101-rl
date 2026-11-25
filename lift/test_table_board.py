"""Table board round trip: draw the board into a synthetic frame from camera.json's pose, solve it back with table_pose
(also at a moved camera). uv run python test_table_board.py"""
import json
import os
import tempfile

import cv2
import numpy as np

import vision


def render(cam, world, size):
    """A white frame with each marker warped to where cam projects its robot-frame corners."""
    img = np.full((size[1], size[0], 3), 255, np.uint8)
    for marker_id, corners in world.items():
        side = 200
        marker = cv2.cvtColor(cv2.aruco.generateImageMarker(vision.ARUCO, marker_id, side), cv2.COLOR_GRAY2BGR)
        marker = cv2.copyMakeBorder(marker, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        src = np.float32([[40, 40], [240, 40], [240, 240], [40, 240]])
        H = cv2.getPerspectiveTransform(src, vision.project(cam, corners).astype(np.float32))
        warped = cv2.warpPerspective(marker, H, size, borderValue=(255, 255, 255))
        img = np.minimum(img, warped)
    return img


def main():
    cam = vision.load_camera()
    size = tuple(int(v) for v in cam["size"])
    # the board flat on the mat, all 4 markers in view
    layout = vision.table_layout(vision.TABLE_MARKER)
    world = {i: c + [0.15, 0.10, 0.0] for i, c in layout.items()}
    vision.TABLE_JSON = os.path.join(tempfile.mkdtemp(), "table_board.json")
    with open(vision.TABLE_JSON, "w") as f:
        json.dump({"corners": {str(i): c.tolist() for i, c in world.items()}}, f)
    for label, moved in (("camera.json pose", cam), ("camera turned 10 deg", {
            **cam, "R": cv2.Rodrigues(np.array([0, 0.17, 0.0]))[0] @ cam["R"]})):
        got = vision.table_pose(render(moved, world, size), {**cam, "R": np.eye(3), "t": np.zeros(3)})
        assert got is not None, f"{label}: board not solved"
        where = lambda c: -c["R"].T @ np.ravel(c["t"])           # camera centre in the robot frame
        err = np.linalg.norm(where(got) - where(moved))
        print(f"{label}: camera centre off by {1000 * err:.1f} mm ({got['table']})")
        assert err < 0.005


if __name__ == "__main__":
    main()
