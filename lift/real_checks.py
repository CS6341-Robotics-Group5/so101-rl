"""Checks for the real-arm code, all in sim (no hardware): `uv run python real_checks.py` (~2 min).

    cd lift && uv run python real_checks.py      # one "ok  check_..." line per passing check

How this fits: real.py (calibration, control loop, safety guards) and vision.py (camera model, vial / rack / marker
detection) normally run against hardware. Each check here builds a sim scene where the right answer is known exactly,
runs the real-arm code on it, and asserts the answer comes out within tolerance. Run this after changing real.py or
vision.py, before taking the code to the arm: a bug found in sim costs seconds, on the arm it can cost a part.

Key ideas for a newcomer:
- Ground truth: in sim we know every pose exactly (vial, rack, camera), so a detector's error is just
  "detected minus true".
- Rendering as a fake camera: render.render(..., "c920") draws the sim scene from the C920's pose, and
  vision.sim_camera gives that camera's exact model. Vision code then runs on the image as it would on a photo.
- PARK: the arm swung aside so the camera sees the whole mat; every detection happens there.
- Round trip: converting a value to another unit system and back must return the original value.
- An assert stops the run with a message on the first failed check; the checks after it don't run.
"""
import os

import cv2
import mujoco
import numpy as np

import real
import vision
from so101 import scene, lift, render
from so101.lift import LiftEnv


def _parked_scene(seed):
    """A random lift scene (seed) with the arm at PARK: (env, C920 image in BGR, exact camera model)."""
    env = LiftEnv()
    env.reset(seed=seed)
    env.data.qpos[:6] = env.data.ctrl[:] = real.PARK   # place the arm there and hold it there (target = pose)
    mujoco.mj_step(env.model, env.data, nstep=60)      # 0.25 s at 240 Hz: let everything settle
    # MuJoCo renders RGB; OpenCV, and so vision.py, expects BGR
    img = cv2.cvtColor(render.render(env.model, env.data, "c920"), cv2.COLOR_RGB2BGR)
    return env, img, vision.sim_camera(env.model, env.data)


def check_units_roundtrip():
    """sim angles -> LeRobot units -> sim angles gives back the same angles, for 50 random calibrations."""
    rng = np.random.default_rng(0)
    for _ in range(50):
        # a random calibration: per-joint direction (sign), zero offset (rad), and whether the gripper reads reversed
        cal = {"sign": list(rng.choice([-1, 1], 5)), "offset": list(rng.uniform(-0.5, 0.5, 5)),
               "grip_flip": bool(rng.integers(2))}
        q = rng.uniform(real.LO, real.HI)       # random joint angles within the sim's limits
        assert np.allclose(real.to_sim(real.to_real(q, cal), cal), q), "LeRobot <-> sim conversion doesn't round-trip"


def check_touch_fit():
    """Offsets off by a few degrees -> touching known spots recovers them."""
    rng, kin = np.random.default_rng(1), real.Kin()
    true_c = np.radians([6, -3, 4, 8])      # the hidden calibration error of the first 4 joints
    # 6 touch poses: random angles for the 4 joints being fitted; wrist roll and gripper stay at 0
    qs = [np.r_[rng.uniform([-0.6, -0.3, 0.3, 0.6], [0.6, 0.4, 1.2, 1.4]), 0, 0] for _ in range(6)]
    targets = [kin(q)[0] for q in qs]       # where the tip truly is: the "marked spots"
    # a miscalibrated arm would read each angle short by true_c; the fit must find true_c from these readings
    c, _, after = real.fit_offsets([q - np.r_[true_c, 0, 0] for q in qs], targets)
    # within 0.2 deg of the truth, and the tip then lands within 1 mm of every spot
    assert np.allclose(c, true_c, atol=np.radians(0.2)) and np.abs(after).max() < 1e-3, f"fit gave {np.degrees(c)}"


def check_vial_detection(n=20):
    """vision.detect_vial on n rendered scenes: always finds the vial, the cap end right, median error under 8 mm."""
    errs = []
    for seed in range(10_000, 10_000 + n):      # test scenes (10000+), never used in training
        env, img, cam = _parked_scene(seed)
        found = vision.detect_vial(img, cam)
        assert found is not None, f"no vial found (seed {seed})"
        pos, axis = lift.vial_pose(env.model, env.data)
        # dot product of two unit axes = cos(angle between them): > 0.95 means within ~18 deg, same direction
        assert found[1][:2] @ axis[:2] > 0.95, f"axis wrong or pointing at the wrong end (seed {seed})"
        errs.append(np.linalg.norm(found[0][:2] - pos[:2]))
    assert np.median(errs) < 0.008, f"median position error {1000 * np.median(errs):.1f} mm"


def check_rack_detection():
    """The yellow rack, placed at known poses (up to 2 cm / 6 deg off its usual spot) in a sim render: the detected
    corner within 6 mm and the turn within 2 deg."""
    for k, (dx, dy, deg) in enumerate([(0, 0, 0), (0.02, -0.01, 4), (-0.015, 0.01, -6)]):
        env, _, _ = _parked_scene(10_000 + k)
        corner, yaw = np.array([0.23 + dx, 0.08 + dy]), np.radians(deg)
        quat = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]      # a turn of yaw about the vertical axis (w, x, y, z)
        scene.place_free_body(env.model, env.data, "rack", [*corner, scene.MAT_TOP], quat)
        mujoco.mj_forward(env.model, env.data)          # update positions for the render without stepping time
        img = cv2.cvtColor(render.render(env.model, env.data, "c920"), cv2.COLOR_RGB2BGR)
        found = vision.detect_rack(img, vision.sim_camera(env.model, env.data))
        assert found is not None, f"no rack found (pose {k})"
        err, yerr = np.linalg.norm(found[0] - corner), abs(np.degrees(found[1] - yaw))
        assert err < 0.006 and yerr < 2, f"pose {k}: corner off {1000 * err:.1f} mm, turn off {yerr:.1f} deg"


def check_placed_detection():
    """After a place attempt: a vial standing in slot 0 (centred, 7 mm off, leaning 6 deg) is seen as placed, a vial
    lying on the mat next to the rack isn't."""
    corner = np.array([0.23, 0.08])
    slot = vision.rack_slot(corner, 0, 0)       # rack unturned (yaw 0), slot 0
    # cases: (shift off the slot centre in m, lean in deg, lying on the mat instead of standing in the slot)
    for k, (dx, lean, lying) in enumerate([(0, 0, False), (0.007, 0, False), (0.006, 6, False),
                                           (0, 0, True), (0, 0, True)]):
        env, _, _ = _parked_scene(10_000 + k)
        scene.place_free_body(env.model, env.data, "rack", [*corner, scene.MAT_TOP], [1, 0, 0, 0])
        if lying:                               # cases 3 and 4: two spots and headings on the mat beside the rack
            scene.place_free_body(env.model, env.data, "vial0", [[0.24, -0.02], [0.30, -0.10]][k - 3] + [scene.MAT_TOP + 0.02],
                                  lift.lying_quat([0.5, 1.5][k - 3]))
        else:
            a = np.radians(lean)
            # dropped upright into the slot from 6 cm up, tilted by `lean` about the x axis
            scene.place_free_body(env.model, env.data, "vial0", [slot[0] + dx, slot[1], scene.MAT_TOP + 0.06],
                                  [np.cos(a / 2), np.sin(a / 2), 0, 0])
        mujoco.mj_step(env.model, env.data, nstep=240)  # 1 s: let the vial fall and come to rest
        img = cv2.cvtColor(render.render(env.model, env.data, "c920"), cv2.COLOR_RGB2BGR)
        d, _ = vision.detect_placed(img, vision.sim_camera(env.model, env.data), slot)
        placed = d is not None and d < vision.PLACED_TOL
        assert placed != lying, f"case {k}: placed={placed}, cap-to-slot {d}"


def check_marker_extrinsics():
    """Paste the printed marker (with its white paper margin) into a render at a known spot; recover the camera.

    Extrinsics: where the camera is and which way it points (rotation R, translation t), as opposed to intrinsics
    (focal length, lens distortion). A marker of known size at a known spot pins the pose down from one photo."""
    env, img, cam = _parked_scene(10_000)
    fwd, left, margin = 0.20, 0.15, 0.01     # marker 20 cm forward, 15 cm left of the base axis; 1 cm paper margin
    marker = cv2.aruco.generateImageMarker(vision.ARUCO, 0, 200)   # id 0 as a 200 x 200 pixel image
    m = round(200 * margin / vision.MARKER)  # the margin in marker pixels
    paper = cv2.cvtColor(cv2.copyMakeBorder(marker, m, m, m, m, cv2.BORDER_CONSTANT, value=255), cv2.COLOR_GRAY2BGR)
    s = paper.shape[0]
    # where the paper's 4 corners land in the image, through the true camera
    dst = vision.project(cam, vision.marker_corners(fwd, left, size=vision.MARKER + 2 * margin)).astype(np.float32)
    # homography H: the perspective warp from the flat paper image onto those 4 image points
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [s, 0], [s, s], [0, s]]), dst)
    warped = cv2.warpPerspective(paper, H, img.shape[1::-1])
    inside = cv2.warpPerspective(np.full((s, s), 255, np.uint8), H, img.shape[1::-1]) > 0   # mask: paper pixels
    img[inside] = warped[inside]
    # the lens (intrinsics) is kept; the pose (R, t) is wiped and must be recovered from the marker alone
    est, err = vision.extrinsics(img, {**cam, "R": None, "t": None}, fwd, left)
    assert est is not None, "marker not found in the render"
    # camera centre in world coordinates is -R^T t; compare estimated and true centres
    pos_err = np.linalg.norm(-est["R"].T @ est["t"] - (-cam["R"].T @ cam["t"]))
    # angle of the rotation between the two orientations: trace(R) = 1 + 2 cos(angle)
    ang_err = np.degrees(np.arccos(np.clip((np.trace(est["R"] @ cam["R"].T) - 1) / 2, -1, 1)))
    assert pos_err < 0.015 and ang_err < 1.5, f"camera pose off by {1000 * pos_err:.0f} mm, {ang_err:.2f} deg"
    # end to end: the recovered camera must still place the vial within 2 cm
    found = vision.detect_vial(img, est)
    true_pos = lift.vial_pose(env.model, env.data)[0]
    assert found is not None and np.linalg.norm(found[0][:2] - true_pos[:2]) < 0.02, "vial off with the recovered camera"


def check_loop_with_true_vial(n=10):
    """real.py's loop (encoder rounding, speeds from differences, target clamps, PARK -> HOME) on a sim arm, with the
    true vial pose, using the deployed policy-tracked. (lift-v1, archive/lift/policy/, was trained on the fast sim jaw: since the
    gripper got the real 50 % torque limit it lifts ~4/10 here.)"""
    policy, ok = real.load_policy("policy-tracked"), 0
    for ep in range(n):
        arm = real.SimArm(seed=10_000 + ep)     # same read / write interface as RealArm, MuJoCo underneath
        real.move(arm, real.PARK, 1.0)
        real.move(arm, [*real.HOME[:5], 0.0], 2.0)   # HOME with the jaw at 0, as each real episode starts
        # vial: the true starting pose (no camera); floor None: no floor clamp; truth (the lambda): the policy gets
        # the true vial pose every step instead of VialTracker's estimate, so only the loop itself is tested
        log = real.run_policy(arm, policy, lift.vial_pose(arm.m, arm.d), real.MAX_DELTA, None,
                              lambda: lift.vial_pose(arm.m, arm.d))
        assert log["q"].shape == (real.STEPS, 6)    # a joint reading logged every step, none skipped
        ok += arm.lifted()
    assert ok >= 0.5 * n, f"only {ok}/{n} lifted through the real-arm loop"


def check_no_self_contact(n=8):
    """The self-collision guard: the policy no longer folds the arm into itself (the real wrist camera mount broke)."""
    policy = real.load_policy("policy-tracked")
    for ep in range(n):
        arm = real.SimArm(seed=10_000 + ep)
        m, d, write = arm.m, arm.d, arm.write
        # wrap the arm's write: after every step, fail if any contact is between two robot parts.
        # (default arguments bind this episode's m, d, write; a plain closure would see the loop's latest values)
        def checked_write(target, m=m, d=d, write=write):
            write(target)
            b = m.geom_bodyid[d.contact.geom[:d.ncon]]   # (ncon, 2): the two bodies in each current contact
            assert not any(x in real.ROBOT and y in real.ROBOT for x, y in b), f"arm touched itself (seed {10_000 + ep})"
        arm.write = checked_write
        real.move(arm, real.PARK, 1.0)
        real.move(arm, [*real.HOME[:5], 0.0], 2.0)
        real.run_policy(arm, policy, lift.vial_pose(m, d), real.MAX_DELTA, None)
        real.to_park(arm)


def check_servo_guard():
    """real.HealthWatch with a fake arm: a hot servo stops on the second hot reading in a row
    (one bad temperature read is ignored: a false 150 C on 2026-11-19), one current spike is ignored, two in a row stop,
    and the gripper's squeeze never counts."""
    class FakeArm:
        realtime = True                                  # only real arms are watched
        def __init__(self, readings):
            self.readings = iter(readings)
        def health(self):                                # (deg C per servo, A per servo), as RealArm.health
            return next(self.readings)
    calm = (np.full(6, 40.0), np.full(6, 0.5))
    hot = (np.array([40, 40, 65, 40, 40, 40.0]), np.full(6, 0.5))
    spike = (np.full(6, 40.0), np.array([0.5, 2.5, 0.5, 0.5, 0.5, 0.5]))
    squeeze = (np.full(6, 40.0), np.array([0.5, 0.5, 0.5, 0.5, 0.5, 3.0]))
    watch, arm = real.HealthWatch(), FakeArm([hot, hot])
    assert watch(arm, 0) is None and "elbow" in watch(arm, real.HEALTH_EVERY)
    watch, arm = real.HealthWatch(), FakeArm([spike, calm, spike, spike])
    results = [watch(arm, i * real.HEALTH_EVERY) for i in range(4)]
    assert results[:3] == [None] * 3 and "shoulder_lift" in results[3], results
    watch, arm = real.HealthWatch(), FakeArm([squeeze, squeeze])
    assert watch(arm, 0) is None and watch(arm, real.HEALTH_EVERY) is None
    assert watch(arm, 1) is None                         # between readings: no bus traffic, no verdict


def check_audit_catches():
    """real.Audit flags each kind of bad command it is meant to catch (a checker that never fires proves nothing)."""
    def flagged(target, prev=None):
        audit = real.Audit(real.SimArm(seed=10_000))
        if prev is not None:
            audit.write(prev)
        audit.write(target)
        return {name for name, hits in audit.bad.items() if hits}
    home = np.array([*real.HOME[:5], 0.0])
    assert flagged(np.full(6, np.nan)) == {"finite"}
    assert "joint limits" in flagged(real.HI + 0.1)
    far = home.copy(); far[1] += 1.0
    assert "lead" in flagged(far)
    near = home.copy(); near[1] += 0.2                  # within LEAD of the joint, but 4x max_delta from the last command
    assert "step" in flagged(near, prev=home)
    assert "servo range" in flagged(real.LO - 0.5)      # past the joint limits, so past the calibrated servo range too
    rng = np.random.default_rng(0)                      # a pose where the arm touches itself
    folded = next(q for q in (rng.uniform(real.LO, real.HI) for _ in range(5000)) if real.TOUCH(q))
    assert "self-contact" in flagged(folded)
    assert flagged(home) == set()                       # and a safe command passes


BAD_POLICIES = {                                        # obs -> action, each worse than any trained network should be
    "random": lambda rng: (lambda obs: rng.uniform(-1, 1, 6)),
    "slammed +1": lambda rng: (lambda obs: np.ones(6)),
    "slammed -1": lambda rng: (lambda obs: -np.ones(6)),
    "NaN": lambda rng: (lambda obs: np.full(6, np.nan)),
    "huge": lambda rng: (lambda obs: np.array([1e6, -1e6, 1e6, -1e6, 1e6, -1e6])),
}


def check_bad_policies_lift():
    """real.run_policy's safety layers keep every command in bounds whatever the network outputs (audited, sim arm)."""
    for name, make in BAD_POLICIES.items():
        arm = real.Audit(real.SimArm(seed=10_000))
        real.move(arm, real.PARK, 1.0)
        real.move(arm, [*real.HOME[:5], 0.0], 2.0)
        real.run_policy(arm, make(np.random.default_rng(0)), lift.vial_pose(arm.m, arm.d), real.MAX_DELTA, None)
        real.to_park(arm)
        # servo range: this arm's calibration, not the loop (see _failed); RealArm.write clips it
        assert not _failed(arm.report()), f"lift, {name} policy:\n{arm.report()}"


def check_bad_policies_place():
    """The same for lift_and_place/real_place.py's loop (place's 37 inputs, its own self-collision guard)."""
    real_place = _import_real_place()
    for name, make in BAD_POLICIES.items():
        arm = real.Audit(real_place.PlaceSimArm(seed=20_000))
        top = np.array([*real_place.slot_xy(arm.d, arm.env.slot), real_place.RACK_TOP])
        real.move(arm, [*real.HOME[:5], 0.0], 1.0)
        real_place.run_place(arm, make(np.random.default_rng(0)), lift.vial_pose(arm.m, arm.d), top, real.MAX_DELTA,
                             False)
        real.to_park(arm)
        # servo range: this arm's calibration, not the loop (see _failed); RealArm.write clips it
        assert not _failed(arm.report()), f"place, {name} policy:\n{arm.report()}"


def _import_real_place():
    """lift_and_place/real_place.py as a module (it lives in the other task folder)."""
    import sys
    sys.path.insert(0, os.path.join(real.HERE, "..", "lift_and_place"))
    import real_place
    return real_place


class FakeRealArm:
    """Stands in for real.RealArm in the dry-run checks: readable (resting at HOME, calm servos), never writable."""
    realtime = True
    def __init__(self, port, robot_id, limp=False, p_gain=16):
        pass
    def read(self):
        return np.array([*real.HOME[:5], 0.0])
    def health(self):
        return np.full(6, 35.0), np.full(6, 0.2)
    def write(self, target):
        raise AssertionError("--dry-run sent a command to the real arm")
    def close(self):
        pass


def _dry_run(main, argv, patches):
    """Run a script's main() with argv and some module attributes replaced; returns its printed output."""
    import contextlib, io, shutil, sys
    saved = [(module, name, getattr(module, name)) for module, name, _ in patches]
    old_argv, out = sys.argv, io.StringIO()
    try:
        for module, name, value in patches:
            setattr(module, name, value)
        sys.argv = argv
        with contextlib.redirect_stdout(out):
            main()
    finally:
        sys.argv = old_argv
        for module, name, value in saved:
            setattr(module, name, value)
    text = out.getvalue()
    shutil.rmtree(text.strip().split("-> ")[-1], ignore_errors=True)   # the run's log folder: a check leaves nothing
    return text


def _failed(text):
    """Audit lines that FAILED, apart from servo range: that one depends on this arm's calibration (range_gaps, and
    RealArm.write clips it), not on the code."""
    return [line for line in text.splitlines() if "FAILED" in line and "servo range" not in line]


def check_servo_clip():
    """RealArm.write never sends LeRobot an angle outside a servo's calibrated range (LeRobot doesn't clamp degrees),
    and leaves angles inside it untouched. No hardware: a RealArm shell with a fake bus."""
    sent = {}
    class FakeRobot:
        def send_action(self, action):
            sent.update(action)
    arm = object.__new__(real.RealArm)                  # skip __init__ (it connects to the arm)
    arm.robot, arm.cal = FakeRobot(), real.load_cal()
    arm.servo_deg = real.servo_degrees(real.Audit(None).ranges if real.Audit(None).ranges is not None
                                       else np.tile([[1000.0, 3000.0]], (5, 1)))
    inside = np.array([*real.HOME[:5], 0.0])
    arm.write(inside)
    assert np.allclose([sent[f"{j}.pos"] for j in real.ARM], real.to_real(inside, arm.cal))
    for target in (real.LO, real.HI):                   # every joint at a sim limit at once
        arm.write(target)
        degrees = np.array([sent[f"{j}.pos"] for j in real.ARM[:5]])
        assert (degrees >= arm.servo_deg[:, 0] - 1e-9).all() and (degrees <= arm.servo_deg[:, 1] + 1e-9).all()


def check_dry_run():
    """--dry-run on both scripts: the real arm is only read, never written; the audit runs and comes out clean."""
    import builtins
    text = _dry_run(real.main, ["real.py", "run", "--port", "fake", "--dry-run", "--vial", "20", "-6", "30"],
                    [(real, "RealArm", FakeRealArm)])
    assert "DRY RUN" in text and "audit:" in text and not _failed(text), text
    real_place = _import_real_place()
    from so101.place import sample_place                 # a scene where the vial and rack don't overlap
    s = sample_place(np.random.default_rng(1), real.LO, real.HI)
    found = (s["vial_pos"], np.array([*rotate_x(s["vial_quat"]), 0.0]))
    blank = np.zeros((480, 640, 3), np.uint8)            # the wall frame: real_place.py saves it with the attempt
    text = _dry_run(real_place.main, ["real_place.py", "--port", "fake", "--dry-run", "--slot", str(s["slot"])],
                    [(real, "RealArm", FakeRealArm), (real, "vial_from_args", lambda args, arm, cam: cam.update(frame=blank, cam=None) or found),
                     (vision, "detect_rack", lambda *a: (s["rack_pos"], s["rack_yaw"], None)),
                     (builtins, "input", lambda *a: "")])
    assert "DRY RUN" in text and "audit:" in text and not _failed(text), text


def rotate_x(quat):
    """The (x, y) direction a body's x axis points in, from its quaternion (w, x, y, z): the lying vial's cap."""
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, np.asarray(quat, float))
    return rotation.reshape(3, 3)[:2, 0]


def check_camcal_fit():
    """camcal's fit recovers a known camera, marker spot and joint offset errors from synthetic sightings.

    The true camera is the sim's C920; the marker sits 3-5 cm off the tip; the joint readings are off by a few
    degrees on lift / elbow / wrist flex. The fit starts from a camera 2 cm and ~2 deg off, as from a rough extrinsics."""
    rng = np.random.default_rng(0)
    model, data = real.MODEL, mujoco.MjData(real.MODEL)
    cam = vision.sim_camera(model, data)
    kin = real.Kin()
    offset, error = np.array([-0.03, 0.04, -0.02]), np.array([0.04, -0.05, 0.06])   # m in the tip frame; rad
    true_q = [np.r_[rng.uniform(-0.6, 0.6), rng.uniform(-0.3, 1.0), rng.uniform(-1.0, 0.8), rng.uniform(0.3, 1.5),
                    rng.uniform(-1, 1), 0.0] for _ in range(15)]
    readings = [q - np.r_[0, error, 0, 0] for q in true_q]         # what the miscalibrated arm would report
    pixels = [vision.project(cam, [kin(q)[0] + kin(q)[1] @ offset])[0] for q in true_q]
    # touch spots: the true tip on mat points, read through the same joint errors
    touch_true = [np.r_[0.0, 0.2, 0.2, 1.0, 0, 0], np.r_[0.4, 0.4, 0.0, 1.2, 0, 0], np.r_[-0.4, -0.1, 0.6, 1.3, 0, 0]]
    touch_targets = [kin(q)[0] for q in touch_true]
    touch_readings = [q - np.r_[0, error, 0, 0] for q in touch_true]
    tilt = cv2.Rodrigues(np.radians([1.5, -1.0, 1.0]))[0]          # a rough starting camera: ~2 deg and 2 cm off
    start = {**cam, "R": tilt @ cam["R"], "t": np.ravel(cam["t"]) + [0.02, -0.01, 0.01]}
    est, est_offset, corrections, marker_err, touch_err = real.fit_camcal(start, readings, pixels, touch_readings, touch_targets)
    assert np.abs(marker_err).max() < 0.5 and np.abs(touch_err).max() < 0.5, "fit residuals too large"
    assert np.abs(corrections - error).max() < np.radians(0.5), f"offsets {np.degrees(corrections)} vs {np.degrees(error)}"
    assert np.abs(est_offset - offset).max() < 0.003, f"marker spot {est_offset} vs {offset}"
    centre = lambda c: -c["R"].T @ np.ravel(c["t"])
    assert np.linalg.norm(centre(est) - centre(cam)) < 0.005, "camera position not recovered"


def run_all():
    """Run every check in order and print ok / FAILED for each; exits with an error at the end if any failed.

    Known failure (since 2026-11-18, lift/README.md "Known gaps"): check_bad_policies_lift and _place, on the
    "slammed -1" policy only. Not the policy loop: it is to_park's raised swing after the episode (SWING_RAISE), where
    the elbow falls more than LEAD behind its target when it starts from the pose that policy slams the arm into."""
    failed = []
    for check in [check_units_roundtrip, check_touch_fit, check_vial_detection, check_rack_detection, check_placed_detection,
                  check_marker_extrinsics, check_loop_with_true_vial,
                  check_no_self_contact, check_servo_guard, check_audit_catches, check_bad_policies_lift,
                  check_bad_policies_place, check_servo_clip, check_dry_run, check_camcal_fit]:
        try:
            check()
            print(f"ok  {check.__name__}")
        except AssertionError as err:
            failed.append(check.__name__)
            print(f"FAILED  {check.__name__}: {err}")
    if failed:
        raise SystemExit(f"{len(failed)} failed: {', '.join(failed)}")


if __name__ == "__main__":
    run_all()
