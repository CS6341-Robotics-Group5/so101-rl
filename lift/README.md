# Real-arm code, cameras and calibration

The real-arm code that `../lift_and_place/real_place.py` uses, and how to calibrate the arm and cameras. The folder
is named after the first task (grasp and lift only); its policy `policy-tracked/` stays because `real.py run` and
`real_checks.py` use it, but the project's task is pick-and-place (`../lift_and_place/`). The sim (`so101/`, `assets/`, `view.py`) is at the repo root, shared with `../lift_and_place/`.

| | |
|---|---|
| `policy-tracked/` | lift-v1 fine-tuned with the real arm's view of the vial: **use this one on the real arm** (63 vs 51 % in sim with the tracker) |
| `real.py` | runs a policy on the real arm or on a MuJoCo stand-in: joint calibration, the 60 Hz loop, trial logs |
| `vision.py` | C920 calibration and vial detection |
| `tracked.py` | what the real arm knows about the vial (`VialTracker`), plus `TrackedLiftEnv` for training with that view |
| `real_checks.py` | sim tests for the three files above: `uv run python real_checks.py` (13 of 15 pass once the motor calibration is copied into place, see "Using another laptop"; without it `check_audit_catches` fails too. The two that always fail are explained under "Known gaps". Includes bad-policy tests of every safeguard and of `--dry-run`) |
| `real_cal.json` | this robot's joint conversion (LeRobot degrees → sim radians), from `real.py zero` + `real.py touch` |
| `calibration/*.json` | backups of every arm's LeRobot motor calibration (see "Using another laptop") |
| `wrist_camera.json` | wrist camera lens |
| `vial_markers.png`, `vial_cap_strips.png` | ArUco markers for the vial cap (end disc, side strip); printed at 90 %, sizes in `vision.py` |
| `touch_points.json` | raw readings from the last `real.py touch`, so the fit can be redone if a spot was mis-measured |
| `zero_pose.png`, `zero_gripper.png` | the pose to hold when calibrating (whole arm; gripper close-up) |
| `checkerboard.png`, `aruco.png` | camera calibration targets, for a paper printer at 100 % |

Run everything from this folder (`cd lift`), with the repo's `.venv` (`uv run ...`).

## How the real arm sees the world

The policy never sees images. Each step it gets 30 numbers: joint angles, joint speeds, the tip position, the vial's centre and axis, and its previous action. On the real arm:
- **Joints:** LeRobot readings, converted to sim radians with `real_cal.json` (from `real.py zero`). Speeds are differences between steps.
- **Tip:** the real joint angles run through the MuJoCo model.
- **Vial:** the C920 finds it once, with the arm swung aside (PARK). Then `VialTracker` assumes it stays put until the jaws hold it, and after that it moves with the tip. A grasp is detected when the jaw is told to close but stalls part-way (sim), or, on the real arm whose jaw is slower, as soon as it closes past 0.25 near the vial (`REAL_HOLD_Q`).

## Sim results (100 held-out poses)

| Setup | Lifted |
|---|---|
| lift-v1 in its training env (true vial pose every step) | 93 |
| `real.py` loop on a sim arm, true vial pose every step | 84 |
| `real.py` loop on a sim arm, vial from `VialTracker` (what the real arm gets) | 51 |
| **`policy-tracked/`**: lift-v1 fine-tuned 10M steps with the tracker's view | **63** |
| `policy-tracked/` with the self-collision guard (50 poses) | 60 |

lift-v1 learned with perfect vial feedback and relies on it to recover from slips, so it drops with the tracker; fine-tuning with the tracker's view (`TrackedLiftEnv`) recovers part of that. Other findings that shape how the real arm is run:
- **No floor clamp.** While grasping, the policy aims the tip 3–17 cm *below* the mat; pressing into the mat is how the position servos squeeze. Any floor cut success to 60–80 %, so `--floor` is off.
- **Self-collision guard (always on).** The policy learned to lift by folding the arm until the wrist camera mount pressed on the upper arm (24 of 30 sim episodes). On the real arm that snapped the mount off. Targets that bring two robot parts within 2 cm are now refused (`SELF_MARGIN`); slow moves to HOME/PARK are refused if their path would touch.
- **Run at full speed.** Slowing the policy down breaks it: `--max-delta 0.025` lifted 5/30 in sim, 0.035 lifted 15/30, the default 0.05 lifted 20/30.
- **Vial orientation matters.** Vials pointing straight toward or away from the robot (cap 0° or 180°) on the right half of the mat are the most reliable; sideways vials (±90°) less so. See the pose list below.

## Starting up (robot already calibrated)

Do this every session. Calibration lives in `real_cal.json` (in the repo) and in LeRobot's file `~/.cache/huggingface/lerobot/calibration/robots/so_follower/lab_follower.json` (on this laptop).

1. **Workspace:** mat centered on the base axis, near edge 7.9 cm in front of it, on its foam board ([docs/workspace.md](../docs/workspace.md)). Nothing on the mat except the vial; the rack off.
2. **Plug in** the arm's power supply first, then its USB. The wrist camera is not used; leave it unplugged.
3. **Find the port** (it can change between sessions): `uv run lerobot-find-port`, or `ls /dev/tty.usbmodem*`. Last seen: `/dev/tty.usbmodem5A7A0563651`.
4. **Check the calibration** in 1 minute:
   ```bash
   cd lift
   uv run mjpython real.py mirror --port PORT
   ```
   Touch the jaw tips to a marked spot (e.g. 16 cm forward of the mat's near edge, on its center line = 23.9 cm forward of the base axis). The printed tip should read within ~1.5 cm. If it's worse, redo `real.py touch` (below).
5. **Check the camera** hasn't moved: `uv run python vision.py detect --camera 0` with the vial on the mat, then look at `detect.jpg`: the yellow outline must sit on the mat edges. If not, redo the marker step (Camera, below).
6. **Run** (from `lift/`), keeping a hand near the power plug:
   ```bash
   uv run python real.py run --port PORT --camera 0 --policy policy-tracked --episodes 10
   ```
   Put the vial anywhere in the trained area before each attempt (or type a pose with `--vial 18 -10 0` instead of `--camera 0`). After each attempt the prompt suggests lifted or not from the jaw reading; Enter accepts it. Add a note when it fails. Each attempt is recorded to `real_runs/<time>/ep###.mp4`. After a missed grasp the attempt stops (`--retry` lets it try again; on the real arm retries press into the mat).

**Camera moved?** `uv run python vision.py live --camera 0` rewrites `live.jpg` 5 times a second with the mat outline: nudge the camera until it sits on the mat edges, or redo `vision.py extrinsics` (the big printed marker is 17.5 cm: `--size 17.5`; measure to the black square's centre).

**First run after any change:** `real_place.py ... --stop-after 30` runs 30 policy steps and holds (then 60, then the full run). Ctrl-C holds the arm and keeps the log.

**Recalibrate** (`real.py touch`) if the robot was moved or re-clamped, a printed part was replaced, a servo horn came off, or the arm crashed into something. Redo `lerobot-calibrate` + `zero` + `touch` only if a servo was removed or turned off its horn.

## One-time calibration

Lessons from the first session are built into these steps.

**1. LeRobot motor calibration.**
```bash
uv run lerobot-find-port
uv run lerobot-calibrate --robot.type=so101_follower --robot.port=PORT --robot.id=lab_follower
```
The motors go limp: hold the arm. For "middle of range", hold the pose in `zero_pose.png`, then sweep every joint through its full range. Note: LeRobot reports degrees from the middle of the range you sweep (not from the pose you hold), and the gripper as 0–100 %.

**2. Zero offsets.** `uv run python real.py zero --port PORT`: hold the zero pose again, press Enter. Match `zero_gripper.png` for the wrist roll: jaws opening up-down, **fixed jaw on the bottom, moving jaw on top, wrist camera on the robot's right** (as in the sim since its holder was turned 180° to match the real one). Getting the roll 90° wrong is easy and shows up in `mirror` as a gripper turned a quarter turn.

**3. Directions.** `uv run mjpython real.py mirror --port PORT`: move one joint at a time; the sim arm must turn the same way. If one doesn't, flip its `"sign"` in `real_cal.json` and redo step 2. Jaw readings should be about −0.17 closed, 1.7 open, and 0.01–0.18 closed on a vial (`HOLD_Q` in `tracked.py`). Ours: −0.16, 1.71, 0.13.

**4. Touch calibration (don't skip).** A hand-held zero pose is only good to 10–20° (our first zero had the base twisted 20°), which put the tip 7–10 cm off. `touch` fixes it:
```bash
uv run python real.py touch --port PORT
```
Mark 6 spots on the mat, measured **forward from the mat's near edge** and **left/right from the mat's true center line (22.85 cm from its left edge)**: (6, 0), (16, 0), (6, 12 right), (16, 12 right), (11, 6 right), (11, 6 left). For each, close the jaw, rest the jaw tips on the mark, press Enter. Expect a remaining error around 0.8 cm. It fits the offsets of the first four joints and saves the raw readings to `touch_points.json`. A 1.2 cm mistake in where we measured the center line showed up as a 3.4° base correction, so measure the marks carefully. The fit can't separate wrist from shoulder/elbow errors well when every touch uses a similar wrist angle; if the corrections swing by 10° or more between runs while the error stays about the same, keep the calibration that made the policy work. The previous offsets are in `touch_points.json` as `offset_used`.

**5. Shadow run** (the real arm doesn't move): `uv run python real.py run --sim --vial 17.9 -6 -90 --policy policy-tracked` runs a sim arm with the vial where you measured it. Use it to check any new vial pose before trying it for real: if the sim can't lift it, the real arm won't.

**6. Dry run** (the real arm is connected and read, never driven): `uv run python real.py run --port PORT --camera 0 --dry-run` (place: `real_place.py --port PORT --camera 0 --slot 0 --dry-run`). It reads the real arm's pose and servo temperatures, finds the vial (and rack) with the real camera, then runs the whole episode on a sim arm that starts where the real arm is. Every command is audited: finite, inside the joint limits, within LEAD of the joint, at most max_delta per step, no self-contact, and inside each servo's calibrated range in raw steps (LeRobot doesn't clamp degrees). It also lists joints the sim can command past the servo's calibrated range. Run it before the first real episode of a session. `--sim` runs are audited the same way.

Calibration gap found 2026-11-15 (`lab_follower`): the servos' calibrated ranges don't cover the sim's at the top of `wrist_roll` (above +1.61 rad, ~70°) and `elbow_flex` (above +1.57 rad, ~7°). The place policy turns the wrist there for vials whose cap points back at the arm (the 0/12 case). `RealArm.write` now clips such commands, so the arm stops short instead. To really fix it, recalibrate with `lerobot-calibrate`, starting with the wrist roll centred at the sim's zero (`zero_pose.png`), then `real.py zero` and `touch`.

## Running the policy

`--vial FWD LEFT CAP`: the **middle of the vial's body** (the clear tube, not counting the cap), in cm forward of and left of the base axis (right is negative), and the direction the cap points: 0 = away from the robot (vial lying front-to-back, cap far), 180 = toward the robot, 90 = left, −90 = right. Forward from the base axis = forward from the mat's near edge + 7.9.

Poses that lifted 4/4 in sim even with 1 cm / 10° errors in the stated pose (full speed):

| Body center from mat edge | Right of center | Cap | `--vial` |
|---|---|---|---|
| 10 | 10 | away | `18 -10 0` |
| 16 | 6 | toward | `24 -6 180` |
| 7 | 14 | toward | `15 -14 180` |
| 13 | 10 | toward | `21 -10 180` |
| 16 | 10 | away | `24 -10 0` |
| 10 | 6 | away | `18 -6 0` |

The policy only knows the right half of the mat: 14–26 cm forward of the base axis, 16 cm right to 2 cm left, within 26 cm of the axis. Anywhere else needs retraining.

Each episode: PARK (swung aside so the camera can see the mat) → HOME → up to 7.5 s of policy (less after a missed grasp) → you answer y/n → the jaw opens. Ctrl+C stops the policy and holds the arm. If the arm presses hard into something, pull the power.

## Camera

Set up in session 2 (`camera.json`, in the repo): C920 in the left wall slot, camera index 0 (the Mac's own camera is 1), 640×480. Detection error about 0.4 cm and 3°. Redo the marker step whenever the camera is moved or bumped; tape it in place.

1. **Lens** (once per camera): tape `checkerboard.png` flat to something stiff. Scale doesn't matter here.
   ```bash
   uv run python vision.py intrinsics --camera 0
   ```
   Move, then hold still for a second, about 20 times: near and far, all corners of the picture, flat on the mat, propped up at 30–45°, tipped different ways. Aim for RMS < 0.5 px and a focal length around 635 px.
2. **Camera pose** (whenever the camera moves): lay `aruco.png` flat on the mat, top edge of the marker toward the back wall, and give the centre of the **black square** in cm from the base axis, and its measured side if it didn't print at 10 cm:
   ```bash
   uv run python vision.py extrinsics --camera 0 --marker 21.5 12 --size 17.5
   ```
   Check `extrinsics.jpg`: the yellow outline must sit on the mat edges and the red arrow point forward from the base. If the outline is shifted, the marker's centre is off: change the numbers until it fits (session 2: measured 20, fit 21.5). If the marker isn't found: glare (shade it), the black square partly out of view, or the printout a quarter turn off.
3. **Detection:** vial on the mat, nothing else (rulers and hands look like vials):
   ```bash
   uv run python vision.py detect --camera 0
   ```
   `detect.jpg` shows the result; `mask.jpg` the top-down map it works on.

## Using another laptop

The repo carries `real_cal.json`. LeRobot's motor calibration lives outside the repo; copy the backup into place:
```bash
mkdir -p ~/.cache/huggingface/lerobot/calibration/robots/so_follower
cp lift/calibration/lab_follower.json ~/.cache/huggingface/lerobot/calibration/robots/so_follower/
```
Then follow "Starting up". The port name will differ.

## Known gaps

- **Two safety checks fail** (`check_bad_policies_lift` and `check_bad_policies_place`, since 2026-11-18): only for the fake
  policy that always outputs -1. The policy loop itself stays in bounds. The failure is in the slow move back to PARK
  afterwards: its raised swing starts from the pose that policy slams the arm into, and for 15 steps the elbow's target is up
  to 0.47 rad ahead of the joint (limit 0.35). To fix it, limit the lead in `real.move` as the policy loop does, then test it
  on the arm.
- **Pressing gap:** on the real arm the joint readings say the tip goes 1.6–3 cm *below* the mat while grasping (the sim never goes below +0.4 cm). Printed links bend and the foam compresses under full servo force, which a rigid sim doesn't model. It grows with reach; far poses undershoot. Fix in training: randomized stiffness / compliance and a soft mat.
- **Dynamics:** never randomized (friction, servo strength, backlash, delay).
- **Gripper force:** LeRobot caps the real jaw at 50 % torque; the sim jaw's strength wasn't measured.
- **Slips:** the tracker only notices a slip once the jaw closes on nothing.
- **Slow real jaw:** about half the sim's closing speed (LeRobot's soft P gain). Handled in deployment (`REAL_HOLD_Q`), not trained for.
- **Wrist camera mount:** broken in the first session; the sim model still has it, so the self-collision guard is slightly more cautious than needed.
