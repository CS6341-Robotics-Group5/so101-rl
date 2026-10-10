"""SO-101 arm in the lightbox workspace, in MuJoCo: a starting point for your own RL environment.

    pip install mujoco
    python so101_lightbox.py               # opens the interactive viewer
    python so101_lightbox.py --save        # also writes robotstudio_so101/so101_lightbox.xml
    python so101_lightbox.py --no-viewer   # build and check the scene only (e.g. on a headless machine)

The first run downloads the SO-101 model (~18 MB) from MuJoCo Menagerie into ./robotstudio_so101/.

Frame: origin at the robot base, on the floor it stands on. x forward (away from the robot), y the robot's
left, z up. Meters. Measurements are from our real setup (NVIDIA's Sim-to-Real SO-101 lightbox).
"""
import argparse
import json
import os
import ssl
import subprocess
import urllib.error
import urllib.request

import mujoco
import mujoco.viewer

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "robotstudio_so101")
REPO, FOLDER = "google-deepmind/mujoco_menagerie", "robotstudio_so101"

# Lightbox: white foam board, 76.2 wide x 50.8 deep x 50.8 high (cm), open at the front.
BOARD = 0.0048                    # 3/16" foam board
FLOOR_X = (-0.031, 0.477)         # the robot's back edge is flush with the floor's front (open) edge
FLOOR_Y = 0.381                   # half of the 76.2 cm width; the robot is centered
WALL_H = 0.508
# Black EVA mat, 45.7 wide x 30.5 deep x 0.5 thick (cm), on an extra foam board; centered left to right.
BASE_AXIS_X = 0.0388              # the arm's turning axis is 3.88 cm in front of the base origin
MAT_X = (BASE_AXIS_X + 0.079, BASE_AXIS_X + 0.079 + 0.305)   # near edge 7.9 cm in front of the turning axis
MAT_Y = 0.2285
MAT_T = 0.005
MAT_TOP = BOARD + MAT_T           # ~1 cm above the floor the robot stands on
# Logitech C920: through the left wall, 27 cm in front of the back wall, 40 cm up, aimed at the mat (~45 deg down).
CAM_POS = (FLOOR_X[1] - BOARD - 0.27, FLOOR_Y - BOARD - 0.01, 0.40)
CAM_FOVY = 52                     # degrees, vertical, at 4:3 (the C920's 78 deg is diagonal)
HOME = [0.0, -1.3, 1.2, 0.6, 0.0, 0.0]   # start pose (rad): tip ~10 cm above the mat


def fetch(url):
    """Bytes at url. Python from python.org on macOS often can't verify certificates until its
    'Install Certificates' step is run, so fall back to certifi, then to the system's curl."""
    req = urllib.request.Request(url, headers={"User-Agent": "so101-lightbox"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.read()
    except urllib.error.URLError as e:
        if not isinstance(e.reason, ssl.SSLError):
            raise
    try:
        import certifi
        with urllib.request.urlopen(req, context=ssl.create_default_context(cafile=certifi.where())) as r:
            return r.read()
    except ImportError:
        return subprocess.run(["curl", "-sSfL", url], check=True, capture_output=True).stdout


def download_model():
    """Fetch Menagerie's robotstudio_so101 folder (so101.xml + meshes) once."""
    if os.path.exists(os.path.join(MODEL_DIR, "so101.xml")):
        return
    print(f"Downloading the SO-101 model from {REPO} ...")
    for sub in ("/assets", ""):                 # so101.xml last: its presence means the download finished
        listing = json.loads(fetch(f"https://api.github.com/repos/{REPO}/contents/{FOLDER}{sub}"))
        os.makedirs(MODEL_DIR + sub, exist_ok=True)
        for f in listing:
            if f["type"] == "file":
                with open(os.path.join(MODEL_DIR + sub, f["name"]), "wb") as out:
                    out.write(fetch(f["download_url"]))
    print(f"  saved to {MODEL_DIR}")


def box(body, name, x, y, z, rgba):
    """Box from its extents: x, y, z are (min, max) pairs in meters."""
    body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, rgba=rgba,
                  size=[(x[1] - x[0]) / 2, (y[1] - y[0]) / 2, (z[1] - z[0]) / 2],
                  pos=[(x[0] + x[1]) / 2, (y[0] + y[1]) / 2, (z[0] + z[1]) / 2])


def build():
    spec = mujoco.MjSpec.from_file(os.path.join(MODEL_DIR, "so101.xml"))
    w = spec.worldbody
    white, black = [1, 1, 1, 1], [0.05, 0.05, 0.05, 1]
    w.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.01], pos=[0, 0, -BOARD],
               rgba=[0.55, 0.47, 0.38, 1])
    box(w, "floor", FLOOR_X, (-FLOOR_Y, FLOOR_Y), (-BOARD, 0), white)
    box(w, "wall_back", (FLOOR_X[1] - BOARD, FLOOR_X[1]), (-FLOOR_Y, FLOOR_Y), (0, WALL_H), white)
    box(w, "wall_left", FLOOR_X, (FLOOR_Y - BOARD, FLOOR_Y), (0, WALL_H), white)
    box(w, "wall_right", FLOOR_X, (-FLOOR_Y, -FLOOR_Y + BOARD), (0, WALL_H), white)
    box(w, "mat_board", MAT_X, (-MAT_Y, MAT_Y), (0, BOARD), white)
    box(w, "mat", MAT_X, (-MAT_Y, MAT_Y), (BOARD, MAT_TOP), black)
    w.add_light(name="overhead", pos=[0.25, 0, 0.5], dir=[0, 0, -1], diffuse=[0.8, 0.8, 0.8])
    w.add_body(name="mat_center", pos=[(MAT_X[0] + MAT_X[1]) / 2, 0, MAT_TOP])
    w.add_camera(name="c920", pos=list(CAM_POS), fovy=CAM_FOVY,
                 mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY, targetbody="mat_center")
    spec.add_key(name="home", qpos=HOME, ctrl=HOME)
    spec.visual.global_.azimuth, spec.visual.global_.elevation = 20, -30   # viewer starts looking in the open front
    return spec


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--save", action="store_true", help="write robotstudio_so101/so101_lightbox.xml")
    p.add_argument("--no-viewer", action="store_true", help="build and check the scene without opening a window")
    a = p.parse_args()
    download_model()
    spec = build()
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)        # arm in the HOME pose
    mujoco.mj_forward(model, data)
    tip = data.site("gripperframe").xpos
    print(f"Scene ready: {model.nbody} bodies, {model.nu} actuators. Gripper tip at HOME: "
          f"{100 * tip[0]:.1f} cm forward, {100 * (tip[2] - MAT_TOP):.1f} cm above the mat.")
    if a.save:
        path = os.path.join(MODEL_DIR, "so101_lightbox.xml")   # next to so101.xml so the mesh paths resolve
        with open(path, "w") as f:
            f.write(spec.to_xml())
        print(f"Saved {path}")
    if not a.no_viewer:
        mujoco.viewer.launch(model, data)


if __name__ == "__main__":
    main()
