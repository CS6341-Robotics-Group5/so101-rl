"""Checks for the real-arm code, all in sim (no hardware): `uv run python real_checks.py` (~2 min)."""
import cv2
import mujoco
import numpy as np

import real
import vision
from so101 import lift, render
from so101.lift import LiftEnv


def _parked_scene(seed):
    env = LiftEnv()
    env.reset(seed=seed)
    env.data.qpos[:6] = env.data.ctrl[:] = real.PARK
    mujoco.mj_step(env.model, env.data, nstep=60)
    img = cv2.cvtColor(render.render(env.model, env.data, "c920"), cv2.COLOR_RGB2BGR)
    return env, img, vision.sim_camera(env.model, env.data)


def check_units_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(50):
        cal = {"sign": list(rng.choice([-1, 1], 5)), "offset": list(rng.uniform(-0.5, 0.5, 5)),
               "grip_flip": bool(rng.integers(2))}
        q = rng.uniform(real.LO, real.HI)
        assert np.allclose(real.to_sim(real.to_real(q, cal), cal), q), "LeRobot <-> sim conversion doesn't round-trip"


def check_vial_detection(n=20):
    errs = []
    for seed in range(10_000, 10_000 + n):
        env, img, cam = _parked_scene(seed)
        found = vision.detect_vial(img, cam)
        assert found is not None, f"no vial found (seed {seed})"
        pos, axis = lift.vial_pose(env.model, env.data)
        assert found[1][:2] @ axis[:2] > 0.95, f"axis wrong or pointing at the wrong end (seed {seed})"
        errs.append(np.linalg.norm(found[0][:2] - pos[:2]))
    assert np.median(errs) < 0.008, f"median position error {1000 * np.median(errs):.1f} mm"


def check_marker_extrinsics():
    """Paste the printed marker (with its white paper margin) into a render at a known spot; recover the camera."""
    env, img, cam = _parked_scene(10_000)
    fwd, left, margin = 0.20, 0.15, 0.01
    marker = cv2.aruco.generateImageMarker(vision.ARUCO, 0, 200)
    m = round(200 * margin / vision.MARKER)
    paper = cv2.cvtColor(cv2.copyMakeBorder(marker, m, m, m, m, cv2.BORDER_CONSTANT, value=255), cv2.COLOR_GRAY2BGR)
    s = paper.shape[0]
    dst = vision.project(cam, vision.marker_corners(fwd, left, size=vision.MARKER + 2 * margin)).astype(np.float32)
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [s, 0], [s, s], [0, s]]), dst)
    warped = cv2.warpPerspective(paper, H, img.shape[1::-1])
    inside = cv2.warpPerspective(np.full((s, s), 255, np.uint8), H, img.shape[1::-1]) > 0
    img[inside] = warped[inside]
    est, err = vision.extrinsics(img, {**cam, "R": None, "t": None}, fwd, left)
    assert est is not None, "marker not found in the render"
    pos_err = np.linalg.norm(-est["R"].T @ est["t"] - (-cam["R"].T @ cam["t"]))
    ang_err = np.degrees(np.arccos(np.clip((np.trace(est["R"] @ cam["R"].T) - 1) / 2, -1, 1)))
    assert pos_err < 0.015 and ang_err < 1.5, f"camera pose off by {1000 * pos_err:.0f} mm, {ang_err:.2f} deg"
    found = vision.detect_vial(img, est)
    true_pos = lift.vial_pose(env.model, env.data)[0]
    assert found is not None and np.linalg.norm(found[0][:2] - true_pos[:2]) < 0.02, "vial off with the recovered camera"


def check_loop_with_true_vial(n=10):
    """real.py's loop (encoder rounding, speeds from differences, target clamps, PARK -> HOME) on a sim arm, with the
    true vial pose: should stay close to the policy's training score (84 % on 100 poses)."""
    policy, ok = real.load_policy(), 0
    for ep in range(n):
        arm = real.SimArm(seed=10_000 + ep)
        real.move(arm, real.PARK, 1.0)
        real.move(arm, [*real.HOME[:5], 0.0], 2.0)
        log = real.run_policy(arm, policy, lift.vial_pose(arm.m, arm.d), real.MAX_DELTA, None,
                              lambda: lift.vial_pose(arm.m, arm.d))
        assert log["q"].shape == (real.STEPS, 6)
        ok += arm.lifted()
    assert ok >= 0.6 * n, f"only {ok}/{n} lifted through the real-arm loop"


def run_all():
    for check in [check_units_roundtrip, check_vial_detection, check_marker_extrinsics, check_loop_with_true_vial]:
        check()
        print(f"ok  {check.__name__}")


if __name__ == "__main__":
    run_all()
