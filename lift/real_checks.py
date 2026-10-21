"""Checks for the real-arm code, all in sim (no hardware): `uv run python real_checks.py` (~2 min)."""
import cv2
import mujoco
import numpy as np

import real
import vision
from so101 import scene, lift, render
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


def check_touch_fit():
    """Offsets off by a few degrees -> touching known spots recovers them."""
    rng, kin = np.random.default_rng(1), real.Kin()
    true_c = np.radians([6, -3, 4, 8])
    qs = [np.r_[rng.uniform([-0.6, -0.3, 0.3, 0.6], [0.6, 0.4, 1.2, 1.4]), 0, 0] for _ in range(6)]
    targets = [kin(q)[0] for q in qs]
    c, _, after = real.fit_offsets([q - np.r_[true_c, 0, 0] for q in qs], targets)
    assert np.allclose(c, true_c, atol=np.radians(0.2)) and np.abs(after).max() < 1e-3, f"fit gave {np.degrees(c)}"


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


def check_rack_detection():
    """The yellow rack, placed at known poses (up to 2 cm / 6 deg off its usual spot) in a sim render: the detected
    corner within 6 mm and the turn within 2 deg."""
    for k, (dx, dy, deg) in enumerate([(0, 0, 0), (0.02, -0.01, 4), (-0.015, 0.01, -6)]):
        env, _, _ = _parked_scene(10_000 + k)
        corner, yaw = np.array([0.23 + dx, 0.08 + dy]), np.radians(deg)
        quat = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        scene.place_free_body(env.model, env.data, "rack", [*corner, scene.MAT_TOP], quat)
        mujoco.mj_forward(env.model, env.data)
        img = cv2.cvtColor(render.render(env.model, env.data, "c920"), cv2.COLOR_RGB2BGR)
        found = vision.detect_rack(img, vision.sim_camera(env.model, env.data))
        assert found is not None, f"no rack found (pose {k})"
        err, yerr = np.linalg.norm(found[0] - corner), abs(np.degrees(found[1] - yaw))
        assert err < 0.006 and yerr < 2, f"pose {k}: corner off {1000 * err:.1f} mm, turn off {yerr:.1f} deg"


def check_placed_detection():
    """After a place attempt: a vial standing in slot 0 (centred, 7 mm off, leaning 6 deg) is seen as placed, a vial
    lying on the mat next to the rack isn't."""
    corner = np.array([0.23, 0.08])
    slot = vision.rack_slot(corner, 0, 0)
    for k, (dx, lean, lying) in enumerate([(0, 0, False), (0.007, 0, False), (0.006, 6, False),
                                           (0, 0, True), (0, 0, True)]):
        env, _, _ = _parked_scene(10_000 + k)
        scene.place_free_body(env.model, env.data, "rack", [*corner, scene.MAT_TOP], [1, 0, 0, 0])
        if lying:
            scene.place_free_body(env.model, env.data, "vial0", [[0.24, -0.02], [0.30, -0.10]][k - 3] + [scene.MAT_TOP + 0.02],
                                  lift.lying_quat([0.5, 1.5][k - 3]))
        else:
            a = np.radians(lean)
            scene.place_free_body(env.model, env.data, "vial0", [slot[0] + dx, slot[1], scene.MAT_TOP + 0.06],
                                  [np.cos(a / 2), np.sin(a / 2), 0, 0])
        mujoco.mj_step(env.model, env.data, nstep=240)
        img = cv2.cvtColor(render.render(env.model, env.data, "c920"), cv2.COLOR_RGB2BGR)
        d, _ = vision.detect_placed(img, vision.sim_camera(env.model, env.data), slot)
        placed = d is not None and d < vision.PLACED_TOL
        assert placed != lying, f"case {k}: placed={placed}, cap-to-slot {d}"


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
    true vial pose, using the deployed policy-tracked. (lift-v1 in policy/ was trained on the fast sim jaw: since the
    gripper got the real 50 % torque limit it lifts ~4/10 here.)"""
    policy, ok = real.load_policy("policy-tracked"), 0
    for ep in range(n):
        arm = real.SimArm(seed=10_000 + ep)
        real.move(arm, real.PARK, 1.0)
        real.move(arm, [*real.HOME[:5], 0.0], 2.0)
        log = real.run_policy(arm, policy, lift.vial_pose(arm.m, arm.d), real.MAX_DELTA, None,
                              lambda: lift.vial_pose(arm.m, arm.d))
        assert log["q"].shape == (real.STEPS, 6)
        ok += arm.lifted()
    assert ok >= 0.5 * n, f"only {ok}/{n} lifted through the real-arm loop"


def check_no_self_contact(n=8):
    """The self-collision guard: the policy no longer folds the arm into itself (the real wrist camera mount broke)."""
    policy = real.load_policy("policy-tracked")
    for ep in range(n):
        arm = real.SimArm(seed=10_000 + ep)
        m, d, write = arm.m, arm.d, arm.write
        def checked_write(target, m=m, d=d, write=write):
            write(target)
            b = m.geom_bodyid[d.contact.geom[:d.ncon]]
            assert not any(x in real.ROBOT and y in real.ROBOT for x, y in b), f"arm touched itself (seed {10_000 + ep})"
        arm.write = checked_write
        real.move(arm, real.PARK, 1.0)
        real.move(arm, [*real.HOME[:5], 0.0], 2.0)
        real.run_policy(arm, policy, lift.vial_pose(m, d), real.MAX_DELTA, None)
        real.to_park(arm)


def run_all():
    for check in [check_units_roundtrip, check_touch_fit, check_vial_detection, check_rack_detection, check_placed_detection,
                  check_marker_extrinsics, check_loop_with_true_vial,
                  check_no_self_contact]:
        check()
        print(f"ok  {check.__name__}")


if __name__ == "__main__":
    run_all()
