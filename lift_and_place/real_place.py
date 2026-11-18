"""Try the place policy on the real arm. Plain script; reuses lift/'s real-arm code (calibration, safe moves, camera).

    cd lift_and_place
    uv run python real_place.py --sim --episodes 20                      # whole loop on the sim arm first
    uv run python real_place.py --port PORT --camera 0 --slot 0           # real arm, vial from the camera
    uv run python real_place.py --port PORT --camera 0 --slot 0 --dry-run # same inputs, but a sim arm moves: audit only
    uv run python real_place.py --port PORT --teach                       # hand-guide the arm to slot 0 once, record it
    uv run python real_place.py --port PORT --camera 0 --taught           # slot from the taught pose, not the camera

Taught slot (2026-11-18): with the rack fixed to the arm's base, the slot is a pose, not a camera reading. The policy
is told the slot is where the arm *believes* its jaws were when they held a vial standing in it, so a constant
calibration error cancels (the arm goes back to the same readings) instead of putting the release cm off.

Rack: on the mat, sides square with it, its near edge 11.2 cm in front of the mat's near edge, its right side 8 cm
left of the centre line (the sim's spot; training moved it +-2 cm / +-1 cm). Slots: 0 near-right, 1 far-right,
2 near-left, 3 far-left. The vial on the right half of the mat, at least 1 cm from the rack.
Sim (this script's --sim, 200 validation scenes): policy-slow places 75-76 %, place-wide 63.5 %.

How this fits: the last step of the pipeline (scene -> PlaceEnv -> scripted demo -> behaviour cloning -> policy-slow/ ->
tracked_place.py -> here). The same control loop drives either the real arm (real.RealArm) or a sim stand-in
(PlaceSimArm, --sim) behind one read()/write() interface, so the loop can be tested in sim before touching hardware.
Key ideas for a newcomer:
- The policy only ever sees place_obs(...): here it is rebuilt from encoder readings, forward kinematics (joint
  angles -> tip pose, real.Kin), one camera detection of the vial, and PlaceTracker (vial pose while held).
- Real-time control loop: 60 steps per second, each step read joints -> build observation -> policy -> new targets.
- Safety layers wrap the policy's output: joint limits, targets kept close to the measured angles (LEAD), a
  self-collision guard, a stop if the grasp misses (one try), and the servo temperature / current guard
  (real.HealthWatch). The servos also cap their own torque and acceleration (real.RealArm). Each layer can only hold
  or shorten a move. Ctrl+C holds the arm where it is.
- policy-slow (the default) was trained with 840-step episodes at speed 1.0; its last input is progress t / STEPS,
  so an older policy needs --steps 600 (and --speed 0.8 to slow it on the arm).
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "..", "lift"))     # real.py, vision.py (the sim, so101/, is installed by uv sync)
import mujoco  # noqa: E402
import real    # noqa: E402
import vision  # noqa: E402

from so101 import scene                                           # noqa: E402
from so101.env import SUBSTEPS                                    # noqa: E402
from so101.lift import lying_quat                                 # noqa: E402
from so101.place import GRIP_ALONG, GRIP_LOW, RACK_TOP, SLOT_FLOOR, PlaceEnv, is_placed, place_obs, slot_xy   # noqa: E402
from tracked_place import TICK, PlaceTracker, label, load_policy        # noqa: E402

TAUGHT_JSON = os.path.join(HERE, "taught_slot.json")
LIVE_LOG = {}                          # the running episode's log lists (run_place), saved by main() on a crash
# where the grip point sits above the rack's top when a vial stands on the slot floor, gripped as the policy grips it
# (GRIP_ALONG from its centre toward the cap): 1.0 cm
TAUGHT_ABOVE = SLOT_FLOOR + scene.VIAL_L / 2 + GRIP_ALONG - RACK_TOP
STEPS = 840                            # 14 s, as policy-slow was trained (policy-wide / policy: --steps 600)


class PlaceSimArm:
    """PlaceEnv's scene (vial + rack) behind real.py's arm interface."""
    realtime = False                   # run as fast as possible: no need to wait 1/60 s per step in sim

    def __init__(self, seed, scene_config=None):
        """A fresh PlaceEnv scene for `seed` (vial, rack, target slot); the arm starts near HOME. scene_config:
        replaces parts of it (PlaceEnv.reset), e.g. the vial and rack the camera found (--dry-run)."""
        self.env = PlaceEnv()
        self.env.reset(seed=seed, options={"scene": scene_config})
        self.m, self.d = self.env.model, self.env.data   # MuJoCo model (fixed description) and data (current state)

    def read(self):
        """The 6 joint angles (rad), rounded to encoder ticks like the real servos' 12-bit readings."""
        return np.round(self.d.qpos[self.env.qadr] / TICK) * TICK

    def write(self, target):
        """Set the 6 joint targets and advance the physics by one policy step (1/60 s, longer if real.SPEED < 1)."""
        self.d.ctrl[:] = target
        mujoco.mj_step(self.m, self.d, nstep=round(SUBSTEPS / real.SPEED))   # real.SPEED: a slower loop

    def close(self):
        """Nothing to switch off in sim (RealArm.close asks you to hold the arm, then powers the motors down)."""


class Guard(real.SelfGuard):
    """lift's self-collision guard minus the moving jaw near the wrist: harmless (never closer than 13.5 mm) but
    inside the 2 cm margin for half of every place episode, which held the arm and cut sim success 67 -> 30 %."""

    def __init__(self):
        """SelfGuard's private scene and 2 cm margin, plus the one body pair to ignore."""
        super().__init__()
        self.skip = {self.m.body("moving_jaw_so101_v1").id, self.m.body("wrist").id}

    def __call__(self, joint_angles):
        """True if pose joint_angles would bring two robot links within the margin, skipping the jaw-wrist pair.
        Checked in a private copy of the scene (geom margin 2 cm, so near misses count as contacts) before
        commanding it."""
        self.d.qpos[:6] = joint_angles
        mujoco.mj_fwdPosition(self.m, self.d)          # pose the model at q and run collision detection, no time step
        body_pairs = self.m.geom_bodyid[self.d.contact.geom[:self.d.ncon]]   # each contact's geom pair -> body pair
        return any(body_a in real.ROBOT and body_b in real.ROBOT and {body_a, body_b} != self.skip
                   for body_a, body_b in body_pairs)


def run_place(arm, policy, vial, slot_top, max_delta, real_arm, tip_dz=0.0, pause_release=False, on_pause=None,
              stop_after=None):
    """One episode from HOME: real.run_policy with place's 37 inputs, its tracker, STEPS steps, and one grasp try.
    tip_dz (m) is added to the tip height from forward kinematics: the calibration fits forward/left well but
    not height (2026-10-22: the tip read 1.4 cm below the mat while touching it, so grasps closed above the vial).
    stop_after: run only the first stop_after policy steps, then hold (a short, watched test on the real arm).
    Returns the per-step log (joint angles, targets, actions, vial estimate, loop time) as arrays."""
    kin, guard, tracker, watch = real.Kin(), Guard(), PlaceTracker(*vial, real=real_arm), real.HealthWatch()
    target = arm.read().copy()
    prev_joint_angles, prev_time, prev_action, closed = target.copy(), time.perf_counter(), np.zeros(6), False
    log = {k: [] for k in ("q", "target", "action", "vial", "dt")}
    LIVE_LOG.clear()
    LIVE_LOG.update(log)                     # same lists: main() saves them if this episode dies (e.g. unplugged)
    try:
        for step in range(STEPS if stop_after is None else min(STEPS, stop_after)):
            step_start = time.perf_counter()
            joint_angles = arm.read()
            problem = watch(arm, step)              # servo temperature / current (real arm only; see real.HealthWatch)
            if problem:
                arm.write(np.r_[joint_angles[:5], target[5]])   # hold where it is: the servos stop pushing
                raise real.ServoStop(f"  servo guard: {problem}. Stopped; let the motors cool before the next run.")
            # seconds since the last reading, in training's time (see real.SPEED)
            dt = (step_start - prev_time) * real.SPEED if arm.realtime else real.DT
            # velocity from successive readings (servos give none)
            joint_vel, prev_time = (joint_angles - prev_joint_angles) / max(dt, 1e-3), step_start
            tip, tip_rotation = kin(joint_angles)              # forward kinematics: where the tip is, from q
            tip = tip + [0, 0, tip_dz]
            pos, axis = tracker.update(joint_angles, prev_joint_angles, target, tip, tip_rotation)
            prev_joint_angles = joint_angles
            # same 37 inputs as in training; t / STEPS is the clock (episode progress)
            # safe_action: NaN -> hold, each value clipped to -1..1 (so a step moves a target at most max_delta)
            action = real.safe_action(policy(place_obs(joint_angles, joint_vel, tip, pos, axis, prev_action, slot_top,
                                                       step / STEPS)))
            # the action (each in -1..1) moves each joint's target by up to max_delta rad, inside the joint limits
            new_target = np.clip(target + max_delta * action, real.LO, real.HI)   # as PlaceEnv.step: nudge targets
            # keep each arm target within LEAD rad of the measured angle (targets may not run far ahead of the joint)
            new_target[:5] = np.clip(new_target[:5], joint_angles[:5] - real.LEAD, joint_angles[:5] + real.LEAD)
            if guard(new_target):                   # would self-collide: hold the arm joints, still let the jaw move
                new_target[:5] = target[:5]
            closed |= joint_angles[5] < -0.1        # closed on nothing
            # about to let go (the jaw target leaves 'closed'; it moves <= MAX_DELTA a step, so test the crossing of 0,
            # not a jump past 0.3): hold so a person can measure
            if pause_release and target[5] < 0 <= new_target[5]:
                arm.write(target)
                if on_pause:                        # e.g. save a camera picture of the held tube
                    on_pause(len(log["q"]))
                real.termios.tcflush(sys.stdin, real.termios.TCIFLUSH)   # drop keys pressed earlier
                input("  holding before release: note how far the tube is from the hole's centre, then Enter lets go ")
                pause_release = False
            if closed and new_target[5] > 0.3:      # reopening after an empty close = the policy retrying: stop
                print("  missed the grasp: stopping (one try)")
                break
            target = new_target
            arm.write(target)
            prev_action = action
            for key, value in zip(log, (joint_angles, target, action, np.concatenate([pos, axis]), dt)):
                log[key].append(value)
            if arm.realtime:                        # one step lasts DT / SPEED (training: 1/60 s)
                time.sleep(max(0, real.DT / real.SPEED - (time.perf_counter() - step_start)))
    except KeyboardInterrupt:
        print("\nstopped: holding the last target")
    if arm.realtime:
        print(f"  {watch.report()}")
    return {k: np.array(v) for k, v in log.items()}


def taught_top(calibration):
    """The slot's top centre as this arm believes it, from the pose recorded by --teach (raw readings, so a later
    `real.py zero` re-reads them with the new offsets). The script's grip puts the jaw tip GRIP_LOW past the vial's
    centre line, along the jaws (tip frame x). Returns (slot top as the policy gets it, believed height (m)): the height
    stays RACK_TOP because training never varied it (std 2.5 mm), and a taught 1 cm off sent sim to 0 % (2026-11-18)."""
    with open(TAUGHT_JSON) as f:
        raw = np.array(json.load(f)["raw"])
    tip, rotation = real.Kin()(real.to_sim(raw, calibration))
    top = tip - GRIP_LOW * rotation[:, 0] - [0, 0, TAUGHT_ABOVE]
    return np.array([top[0], top[1], RACK_TOP]), top[2]


def cmd_teach(args):
    """--teach: the arm goes limp; you hold it with a vial standing in the slot, gripped as the policy grips it."""
    arm = real.RealArm(args.port, args.id, limp=True)
    print("The arm is limp now: hold it.\n"
          "1. Stand a vial (cap up) on the floor of the target slot, centred in the hole.\n"
          "2. Bring the open jaws around it from the side: jaws level (horizontal), the wrist-camera holder on TOP.\n"
          "3. Height: jaws centred about 1 cm above the rack's top edge.\n"
          "4. Depth: jaw tips just past the vial's middle (about 1 cm short of its far side).\n"
          "5. Squeeze the jaws gently onto the vial and hold still, the vial still standing straight.")
    input("Holding still? Enter to record. ")
    raw = arm.raw()
    arm.close()
    with open(TAUGHT_JSON, "w") as f:
        json.dump({"raw": [float(v) for v in raw], "robot_id": args.id, "date": time.strftime("%Y-%m-%d %H:%M")}, f, indent=1)
    top, height = taught_top(real.load_cal())
    fwd, left = 100 * (top[:2] - real.PAN_XY)
    print(f"saved {TAUGHT_JSON}\nthe arm believes the slot top is {fwd:.1f} cm fwd, {left:.1f} cm left, "
          f"{100 * (height - RACK_TOP):+.1f} cm from the sim rack top; gripper read {raw[5]:.0f} %. Lower the arm to rest.")


def rack_pose(model, data):
    """The sim rack's near-right corner (x, y) and turn (rad)."""
    rack_body = data.body("rack")
    rotation = rack_body.xmat.reshape(3, 3)
    # yaw (turn about the vertical axis) from the rotation matrix's first column
    return rack_body.xpos[:2].copy(), float(np.arctan2(rotation[1, 0], rotation[0, 0]))


def main():
    """Command line: run --episodes attempts (sim or real), judge each, and log them to real_runs/<time>/.

    Each real attempt: park aside so the camera sees the mat -> you place the vial -> the camera finds the vial and the
    rack -> HOME -> run_place (the policy, inside the safety layers) -> park -> the camera checks for a standing vial
    and you confirm. trials.csv gets one row per attempt (scene + outcome), the input of failure_loop/fail2sim.py;
    epNNN.npz keeps every step's joint angles, targets and actions."""
    global STEPS                       # set from --steps below
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sim", action="store_true", help="sim arm in PlaceEnv's scene (true vial pose, random slot)")
    parser.add_argument("--port")
    parser.add_argument("--dry-run", action="store_true", help="with --port: read the real arm and the camera, but "
                        "send every command to a sim arm started from the real pose (the camera's scene), and audit them")
    parser.add_argument("--id", default="lab_follower")
    parser.add_argument("--camera", default="0", help="camera index for the vial")
    parser.add_argument("--slot", type=int, default=0, help="target slot: 0 near-right, 1 far-right, 2 near-left, 3 far-left")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--stop-after", type=int, help="run only this many policy steps, then hold (watched tests)")
    parser.add_argument("--policy", default="policy-slow", help="folder with model.zip + vecnormalize.pkl")
    parser.add_argument("--max-delta", type=float, default=real.MAX_DELTA)
    parser.add_argument("--steps", type=int, default=STEPS, help="policy steps per episode; policy-slow 840, older policies 600")
    parser.add_argument("--speed", type=float, default=1.0, help="loop speed as a fraction of training's 60 Hz; policy-slow is already slow (1.0: 76 %% in --sim, 200 scenes), older policies: 0.8")
    parser.add_argument("--torque", type=float, default=real.ARM_TORQUE, help="arm servos' torque cap, 0-1")
    parser.add_argument("--rack", type=float, nargs=2, metavar=("FWD_CM", "LEFT_CM"),
                        help="rack's top near-right corner as the arm reads it (mirror), instead of the camera's; the turn still comes from the camera")
    parser.add_argument("--teach", action="store_true", help="record the taught slot pose (limp arm, by hand), then exit")
    parser.add_argument("--taught", action="store_true", help="slot from the --teach pose instead of the camera (rack fixed to the base); the vial is shifted by the same camera-vs-arm offset")
    parser.add_argument("--pause-release", action="store_true", help="hold still just before letting go (to measure aim)")
    parser.add_argument("--tip-dz", type=float, default=0.0, help="cm added to the tip height (mirror reads -x on the mat: give +x)")
    args = parser.parse_args()
    if args.teach:
        if not args.port:
            parser.error("--teach needs --port")
        return cmd_teach(args)
    if args.dry_run and (args.sim or not args.port):
        parser.error("--dry-run reads the real arm: give --port (not --sim)")
    if not args.sim and not args.port:
        parser.error("--port is needed for the real arm (or use --sim)")
    real.SPEED, real.ARM_TORQUE, STEPS = args.speed, args.torque, args.steps
    policy = load_policy(os.path.join(HERE, args.policy))
    # -sim / -dry-sim folders are sim results (gitignored), never mixed up with real trials for fail2sim
    out = os.path.join(HERE, "real_runs", time.strftime("%Y%m%d-%H%M%S")
                       + ("-sim" if args.sim else "-dry-sim" if args.dry_run else ""))
    os.makedirs(out)
    trials = open(os.path.join(out, "trials.csv"), "w", newline="")
    writer = csv.writer(trials)
    # one row per attempt: the scene (all from the camera on the real arm) + the outcome. failure_loop/fail2sim.py reads this
    writer.writerow(["episode", "slot", "vial_fwd_cm", "vial_left_cm", "cap_deg", "rack_fwd_cm", "rack_left_cm",
                     "rack_deg", "cap_to_slot_cm", "label", "success", "note"])
    # cam_state: filled by real.vial_from_args: the open camera (cap), its calibration (cam), the last frame
    sim_arm = args.sim or args.dry_run                     # the commands go to a MuJoCo arm
    real_arm = None if args.sim else real.RealArm(args.port, args.id)   # --dry-run: connected, read, never written
    cam_state, results, arm = {}, [], real_arm
    try:
        for ep in range(args.episodes):
            if args.sim:
                arm = real.Audit(PlaceSimArm(seed=20_000 + ep), args.id, args.max_delta)   # validation scenes
                slot, vial = arm.env.slot, real.lift.vial_pose(arm.m, arm.d)   # sim: true pose, no camera
                corner, yaw = rack_pose(arm.m, arm.d)
                top = np.array([*slot_xy(arm.d, slot), RACK_TOP])
                real.move(arm, [*real.HOME[:5], 0.0], 1.0)
            else:
                if not args.dry_run:
                    real.to_park(arm)
                input(f"\nEpisode {ep}: vial on the right half, rack on its mark, hands clear, then Enter. ")
                vial = real.vial_from_args(argparse.Namespace(vial=None, camera=args.camera), arm, cam_state)
                if vial is None:
                    print("no vial found; skipping")
                    continue
                slot = args.slot
                rack = vision.detect_rack(cam_state["frame"], cam_state["cam"])   # same frame the vial came from
                if rack is None:
                    print("no rack found; skipping")
                    continue
                corner, yaw, _ = rack
                if args.rack:                       # 2026-10-27: camera and arm disagreed ~2.6 cm on the corner
                    corner = np.array(args.rack) / 100 + real.PAN_XY
                top = np.array([*vision.rack_slot(corner, yaw, slot), RACK_TOP])   # the target slot's top centre
                if args.taught:
                    camera_top = top
                    top = taught_top(real.load_cal())[0]
                    print(f"taught slot: {100 * (top - camera_top).round(3)} cm from the camera's slot {slot} (x, y, z)")
                    corner = corner + (top - camera_top)[:2]   # the rack where the arm says it is (the dry run's sim rack)
                    # the same camera-vs-arm shift, measured at the rack, applied to the vial (2026-11-18: the first
                    # taught run reached ~3 cm left of the vial, as the camera's slot was 2.3 cm left of the taught one)
                    vial = (vial[0] + np.r_[(top - camera_top)[:2], 0], vial[1])
                # PAN_XY: the shoulder-pan axis, so these read as cm forward / left of the arm's base
                rack_fwd, rack_left = 100 * (corner - real.PAN_XY)
                print(f"episode {ep}: {real.describe(*vial)}; rack corner {rack_fwd:.1f} fwd {rack_left:.1f} left, "
                      f"turned {np.degrees(yaw):.0f} deg; slot {slot}")
                # the camera's scene, rebuilt in sim, the arm where the real one is
                scene_sim = lambda: PlaceSimArm(20_000 + ep, {
                    "vial_pos": np.array([*vial[0][:2], scene.MAT_TOP + 0.02]),
                    "vial_quat": lying_quat(np.arctan2(vial[1][1], vial[1][0])),
                    "rack_pos": corner, "rack_yaw": yaw, "slot": slot})
                if args.dry_run:
                    sim = scene_sim()
                    real.start_at(sim, real.dry_run_start(real_arm, args.id))
                    arm = real.Audit(sim, args.id, args.max_delta)
                else:                               # preview: this exact scene in sim first (2026-11-18: a real run
                    sim = scene_sim()               # went to a far vial the earlier dry run hadn't checked)
                    real.start_at(sim, real_arm.read())
                    preview = real.Audit(sim, args.id, args.max_delta)
                    real.swing(preview, [*real.HOME[:5], 0.0])
                    run_place(preview, policy, vial, top, args.max_delta, False)
                    LIVE_LOG.clear()                # the preview's log is not a real episode's
                    # servo range: the folded rest pose sits ~1 deg past the elbow's end and is clipped on the arm
                    flagged = [k for k, v in preview.bad.items() if v and k != "servo range"]
                    ok = is_placed(sim.m, sim.d, slot, sim.env.slot0) and not flagged
                    print(f"  sim preview of this scene: {'placed' if ok else 'FAILS'}"
                          f"{' (audit: ' + ', '.join(flagged) + ')' if flagged else ''}")
                    if not ok and input("  Move the vial and rerun, or type 'run' to drive the real arm anyway: ") != "run":
                        continue
                real.swing(arm, [*real.HOME[:5], 0.0])   # from PARK: raised, clear of the rack
            rec = (real.Recorder(cam_state["cap"], os.path.join(out, f"ep{ep:03d}.mp4"))
                   if "cap" in cam_state and not args.dry_run else None)
            snap = None
            if rec:                                 # at the pause: the held tube as the camera sees it (the recorder's
                snap = lambda step, ep=ep: rec.frames and vision.cv2.imwrite(   # latest frame: one reader per camera)
                    os.path.join(out, f"ep{ep:03d}_pause_step{step}.jpg"), rec.frames[-1])
            log = run_place(arm, policy, vial, top, args.max_delta, not sim_arm, args.tip_dz / 100, args.pause_release,
                            snap, args.stop_after)
            np.savez(os.path.join(out, f"ep{ep:03d}.npz"), **log)      # saved before the arm moves again
            if not sim_arm and len(log["q"]) < STEPS:   # stopped early (--stop-after, Ctrl-C, missed grasp): wait for a person
                real.termios.tcflush(sys.stdin, real.termios.TCIFLUSH)
                input("Holding. Hands clear, then Enter: the arm swings back to park. ")
            if rec:
                rec.close()
            if sim_arm:                              # sim: the env's own success test
                placed, note, dist = is_placed(arm.m, arm.d, slot, arm.env.slot0), "", np.nan
                real.to_park(arm)                    # audit the way back too, as a real run ends
                print(arm.report())
            else:                                    # real: swing aside, then the camera judges; a person confirms
                real.to_park(arm)
                dist, _ = vision.detect_placed(vision.grab(cam_state["cap"]), cam_state["cam"], top[:2])
                guess = dist is not None and dist < vision.PLACED_TOL
                seen = "no standing vial seen" if dist is None else f"cap {100 * dist:.1f} cm from the slot"
                real.termios.tcflush(sys.stdin, real.termios.TCIFLUSH)
                answer = input(f"Vial standing in the slot? [{'Y/n' if guess else 'y/N'}] (auto: {seen}) ")
                placed = answer.strip().lower().startswith("y") if answer.strip() else guess   # Enter keeps the guess
                note = input("Note (where it went wrong; Enter to skip): ").strip()
                dist = np.nan if dist is None else dist
            what = label(log, placed)
            print(f"  {what}")
            results.append(placed)
            vial_fwd, vial_left = 100 * (vial[0][:2] - real.PAN_XY)
            rack_fwd, rack_left = 100 * (corner - real.PAN_XY)
            writer.writerow([ep, slot, f"{vial_fwd:.1f}", f"{vial_left:.1f}",
                             f"{np.degrees(np.arctan2(vial[1][1], vial[1][0])):.0f}",   # cap direction (deg)
                             f"{rack_fwd:.1f}", f"{rack_left:.1f}", f"{np.degrees(yaw):.1f}", f"{100 * dist:.1f}",
                             what, int(placed), note])
            trials.flush()                           # write each row now, so a crash keeps the finished trials
            print(f"  {'placed' if placed else 'failed'} ({len(log['q'])} steps, loop dt mean {1000 * log['dt'].mean():.1f} ms)")
    finally:
        if LIVE_LOG.get("q") and not os.path.exists(os.path.join(out, f"ep{ep:03d}.npz")) and not sim_arm:
            np.savez(os.path.join(out, f"ep{ep:03d}_partial.npz"), **LIVE_LOG)   # died mid-episode: keep what ran
            print(f"partial log saved: ep{ep:03d}_partial.npz ({len(LIVE_LOG['q'])} steps)")
        if real_arm is not None:
            # after a servo-guard stop, don't move the arm again; a dry run never moved it
            if not args.dry_run and not isinstance(sys.exc_info()[1], real.ServoStop):
                real.to_park(real_arm)
            real_arm.close()                # asks you to support the arm, then switches the motors off
    print(f"\n{sum(results)}/{len(results)} placed -> {out}")


if __name__ == "__main__":
    main()
