"""Camera pose from the arm, no corner-drag: render the gripper boards at SHOW_POSES from camera.json's pose (sim), solve
the camera back from the servo angles with camera_from_arm, with exact and with wrong servo readings.
What the gripper check needs is not the camera's pose but the tip-to-target gap it measures: printed and asserted.
uv run python test_camera_from_arm.py"""
import cv2
import numpy as np

import fidex_so101 as fidex
import real
import vision
from so101 import scene


def mat_point(cam, pixel, z):
    """Where a pixel's ray meets the level plane at height z (robot frame)."""
    ray = np.linalg.solve(cam["K"], [*pixel, 1.0])
    R, centre = np.asarray(cam["R"]), -np.asarray(cam["R"]).T @ np.ravel(cam["t"])
    d = R.T @ ray
    return centre + (z - centre[2]) / d[2] * d


def main():
    model, data, renderer, truth = fidex.sim_wall((1280, 720))
    rig, rng = fidex.make_rig(), np.random.default_rng(0)
    poses = [np.r_[q, 0.4] for q in fidex.SHOW_POSES]
    clean = [fidex.sim_frame(model, data, renderer, q) for q in poses]
    # vials lying on the mat and slot tops, and the jaw tip 2.5 cm above each (as at a gripper check)
    targets = [np.array([real.MAT_EDGE + f / 100, l / 100, z]) for f, l, z in
               [(6, 0, vision.LYING_Z), (14, -8, vision.LYING_Z), (12, 8, vision.LYING_Z),
                (14, 0, scene.MAT_TOP + scene.RACK_H), (18, -6, scene.MAT_TOP + scene.RACK_H)]]
    cases = {"exact servos": np.zeros(6),
             "servo off (lift +3, elbow -2.5, wrist_flex +2 deg), noisy frames": np.radians([0, 3, -2.5, 2, 0, 0]),
             "pan off +3 deg, noisy frames": np.radians([3, 0, 0, 0, 0, 0])}
    for k, (label, offset) in enumerate(cases.items()):
        frames = [(img if k == 0 else fidex.degrade(img, rng), q + offset) for img, q in zip(clean, poses)]
        got = fidex.camera_from_arm(frames, truth, rig)
        assert got is not None, f"{label}: camera not solved"
        cam, rms, n = got
        dist, ang = fidex.camera_difference(cam, truth)
        gap_err, abs_err = [], []
        for target in targets:
            tip = target + [0, 0, 0.025]
            seen_tip = np.asarray(cam["R"]).T @ (np.asarray(truth["R"]) @ tip + np.ravel(truth["t"]) - np.ravel(cam["t"]))
            seen = mat_point(cam, vision.project(truth, target[None])[0], target[2])
            gap_err.append(np.linalg.norm(((seen - seen_tip) - (target - tip))[:2]))
            abs_err.append(np.linalg.norm((seen - target)[:2]))
        print(f"{label}: {n} markers, {rms:.1f} px rms | camera {dist:.2f} cm / {ang:.2f} deg off | target alone "
              f"{100 * max(abs_err):.1f} cm | tip-to-target gap {100 * max(gap_err):.2f} cm (worst)")
        assert max(gap_err) < 0.015,f"{label}: gap off by {100 * max(gap_err):.1f} cm"
        if k == 0:
            assert dist < 0.5 and ang < 0.5, f"exact servos: camera {dist:.2f} cm / {ang:.2f} deg off"
    print("ok")


if __name__ == "__main__":
    main()
