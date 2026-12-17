"""The photos and points paper_figures.py draws on -> results/figs/paper/ (saved there because the run videos are not in
git, so the figures can be redrawn without them). Needs lift_and_place/real_runs/*/ep*.mp4.

    uv run python lift_and_place/failure_loop/paper_photos.py

- frame_*.jpg: frames of one placement (20261207-172418) and one failure (20261202-135451 ep 0)
- replay_sim.png: that failure's scene replayed in sim with the run's own policy, its last state seen from the wall
  camera's pose (the table board in the photo gives the pose)
- check_scene.jpg (not made here): the deck's 3D picture of the gripper check, its large labels removed
- check_points.json: the gripper check's photo of 20261207-172418: board corners, the tip the camera sees (seen_tip) and
  the tip the servos believed (seen + the error printed during the run, real-ledger.md: 1.3 / -0.5 / 1.7 cm), in pixels
"""
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PLACE = os.path.dirname(HERE)
LIFT = os.path.join(os.path.dirname(PLACE), "lift")
sys.path[:0] = [HERE, PLACE, LIFT, os.path.dirname(PLACE)]

import cv2                                                         # noqa: E402
import mujoco                                                      # noqa: E402
import numpy as np                                                 # noqa: E402

import real_place                                                  # noqa: E402
import replay                                                      # noqa: E402
import vision                                                      # noqa: E402

OUT = os.path.join(HERE, "results", "figs", "paper")
RUNS = os.path.join(PLACE, "real_runs")
FRAMES = [("20261207-172418", 0, i) for i in (55, 80, 100, 224, 305, 345)] + [("20261202-135451", 0, -12)]
BELIEVED = np.array([1.3, -0.5, 1.7]) / 100


def frame(folder, ep, i):
    cap = cv2.VideoCapture(os.path.join(RUNS, folder, f"ep{ep:03d}.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, i if i >= 0 else cap.get(cv2.CAP_PROP_FRAME_COUNT) + i)
    ok, img = cap.read()
    assert ok, (folder, ep, i)
    return img


def replay_render(folder, ep, photo, scale=2):
    with open(os.path.join(RUNS, folder, "trials_v2.csv"), encoding="utf-8") as f:
        row = next(r for r in csv.DictReader(f) if int(r["episode"]) == ep)
    for k in ("vial_fwd_cm", "vial_left_cm", "cap_deg", "rack_fwd_cm", "rack_left_cm", "rack_deg"):
        row[k] = float(row[k])
    sims = []

    class Arm(replay.PlaceSimArm):                                 # keeps the sim, to render its last state
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            sims.append(self)

    original, replay.PlaceSimArm = replay.PlaceSimArm, Arm
    try:
        policy = os.path.join(PLACE, str(replay.options_of(row).get("policy", "policy-slow")))
        placed, label, _, _ = replay.replay_one((row, policy, None, None, None, {"told": True}))
    finally:
        replay.PlaceSimArm = original
    print(f"{folder} ep {ep}: real {row['label']!r}, sim {label!r}; nudged replays {row['sim_near']}")
    assert placed
    m, d = sims[-1].m, sims[-1].d
    cam = vision.load_camera()
    cam = vision.table_pose(photo, cam) or cam
    R, t, K = np.asarray(cam["R"]), np.ravel(cam["t"]), np.asarray(cam["K"])
    # looks only: no lightbox walls (they hide the arm from the wall camera), soft light, a neutral arm
    for name in ("wall_back", "wall_left", "wall_right"):
        m.geom_rgba[m.geom(name).id, 3] = 0
    m.geom_rgba[m.geom("table").id] = [0.86, 0.86, 0.87, 1]
    m.geom_rgba[m.geom("mat").id] = [0.13, 0.13, 0.14, 1]
    for i in range(m.nmat):
        if m.mat_rgba[i][0] > 0.6 and m.mat_rgba[i][2] < 0.4:
            m.mat_rgba[i] = [0.45, 0.50, 0.57, 1]
    m.vis.headlight.ambient[:], m.vis.headlight.diffuse[:], m.vis.headlight.specular[:] = 0.42, 0.30, 0.05
    m.light_diffuse[:], m.light_castshadow[:], m.mat_specular[:], m.mat_reflectance[:] = 0.45, 0, 0.1, 0
    h, w = photo.shape[:2]
    W, H = w * scale, h * scale
    m.vis.global_.offwidth, m.vis.global_.offheight, m.vis.quality.offsamples = W, H, 8
    c, quat = m.camera("c920").id, np.zeros(4)
    mujoco.mju_mat2Quat(quat, (R.T @ np.diag([1, -1, -1])).ravel())
    m.cam_mode[c], m.cam_bodyid[c] = mujoco.mjtCamLight.mjCAMLIGHT_FIXED, 0
    m.cam_pos[c], m.cam_quat[c], m.cam_fovy[c] = -R.T @ t, quat, np.degrees(2 * np.arctan(h / 2 / K[1, 1]))
    mujoco.mj_forward(m, d)
    with mujoco.Renderer(m, H, W) as r:
        r.update_scene(d, camera="c920")
        img = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)
    shift = np.float32([[1, 0, (K[0, 2] - w / 2) * scale], [0, 1, (K[1, 2] - h / 2) * scale]])
    return cv2.warpAffine(img, shift, (W, H), borderMode=cv2.BORDER_REPLICATE)


def check_points(folder, ep):
    img = cv2.imread(os.path.join(RUNS, folder, f"ep{ep:03d}_check_grasp.jpg"))
    cam = real_place.fidex.wall_camera((1280, 720), os.path.join(LIFT, "wall_720.json"), img, None)
    q = np.load(os.path.join(RUNS, folder, f"ep{ep:03d}.npz"))["q"][150]      # only the wrist roll matters here
    seen = real_place.seen_tip(img, q, cam)[0]
    pixels = vision.project(cam, [seen, seen + BELIEVED]).tolist()
    with open(vision.TABLE_JSON) as f:
        table = json.load(f)["corners"]
    corners, ids, _ = vision.DETECTOR.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    return {"S": pixels[0], "B": pixels[1],
            "wrist": [np.asarray(v).tolist() for v in real_place.fidex.detect(img, real_place._RIG).values()],
            "base": [c.reshape(4, 2).tolist() for c, i in zip(corners, ids.ravel()) if str(i) in table]}


if __name__ == "__main__":
    os.chdir(LIFT)
    for folder, ep, i in FRAMES:
        cv2.imwrite(os.path.join(OUT, f"frame_{folder}_{i}.jpg"), frame(folder, ep, i), [cv2.IMWRITE_JPEG_QUALITY, 96])
    folder, ep, i = FRAMES[-1]
    cv2.imwrite(os.path.join(OUT, "replay_sim.png"), replay_render(folder, ep, frame(folder, ep, i)))
    with open(os.path.join(OUT, "check_points.json"), "w") as f:
        json.dump(check_points("20261207-172418", 0), f)
