# Lift: grasp a lying vial and lift it 5 cm (sim + real SO-101)

Everything for the lift policy lives in this folder. `../lift_and_place/` is the pick-and-place project, which builds on its own copy of this code.

| | |
|---|---|
| `policy-tracked/` | lift-v1 fine-tuned with the real arm's view of the vial: **use this one on the real arm** (63 vs 51 % in sim with the tracker) |
| `policy/` | **lift-v1** weights (`model.zip` + `vecnormalize.pkl`, keep both): 94 % on 200 held-out sim poses |
| `so101/`, `assets/`, `notebooks/01–03`, `train.py`, `view.py` | the code lift-v1 was trained with: a copy of commit c403b90. Notebooks run from `lift/notebooks/` write `lift/so101/` |
| `runs/` | all lift training runs (lift-v1 is from `runs/lift_s0_20261004-113258`, git-ignored) |
| `real.py` | runs a policy on the real arm or on a MuJoCo stand-in: joint calibration, the 60 Hz loop, trial logs |
| `vision.py` | C920 calibration and vial detection |
| `tracked.py` | what the real arm knows about the vial (`VialTracker`), plus `TrackedLiftEnv` for training with that view |
| `real_checks.py` | sim tests for the three files above: `uv run python real_checks.py` (expect four `ok` lines) |
| `zero_pose.png`, `checkerboard.png`, `aruco.png` | the pose to hold when calibrating; targets to print |

Run everything from this folder (`cd lift`), with the repo's `.venv` (`uv run ...`).

## How the real arm sees the world

The policy never sees images. Each step it gets 30 numbers: joint angles, joint speeds, the tip position, the vial's centre and axis, and its previous action. On the real arm:
- **Joints:** LeRobot readings, converted to sim radians with `real_cal.json` (from `real.py zero`). Speeds are differences between steps.
- **Tip:** the real joint angles run through the MuJoCo model.
- **Vial:** the C920 finds it once, with the arm swung aside (PARK). Then `VialTracker` assumes it stays put until the jaws hold it, and after that it moves with the tip. A grasp is detected when the jaw is told to close but stalls part-way.

## Sim results (100 held-out poses)

| Setup | Lifted |
|---|---|
| lift-v1 in its training env (true vial pose every step) | 93 |
| `real.py` loop on a sim arm, true vial pose every step | 84 |
| `real.py` loop on a sim arm, vial from `VialTracker` (what the real arm gets) | **51** |
| ... with a perfect camera re-detecting whenever the vial is clear of the gripper | 59–67 |
| **`policy-tracked/`**: lift-v1 fine-tuned 10M steps with the tracker's view, `real.py` loop + tracker | **63** |

The drop comes from the tracker. lift-v1 learned with perfect vial feedback, and it relies on that feedback to recover from slips and nudges. The fix is to fine-tune with the tracker's view (`TrackedLiftEnv`):
```bash
caffeinate -i uv run python train.py --task lift-tracked --resume policy --pregrasp 0.3 --envs 8 --steps 1e7
```
That run (about 1.5 h on the Mac) is saved in `policy-tracked/`: 51 → 63. Use it on the real arm with `--policy policy-tracked`. A longer run, or one with randomized physics too, is the next step if real trials stall.

Two more sim findings:
- **No floor clamp.** While grasping, the policy aims the tip 3–17 cm *below* the mat; the real tip stops 0.5–1 cm above it. Pressing into the mat is how the position servos squeeze. Any floor cut success to 60–80 %, so `--floor` is off by default. The arm pressing down at full servo effort is expected, not a bug.
- **Joint lead clamp is free:** each target stays within 0.35 rad of the measured angle (`LEAD`), at no cost in sim.

## Hardware day

**0. Before you start.** Print `checkerboard.png` and `aruco.png` at 100 % ("actual size"). Measure them: squares should be 20 mm and the marker 10 cm. If not, change `SQUARE` / `MARKER` in `vision.py`. Write "TOP" on the marker paper's top edge. Tape the checkerboard to something flat.

**1. Match the workspace to the sim.** Moving the mat is easier than retraining. The *base axis* is the centre of the round rotating base.
- Mat (30.5 × 45.7 cm, long side left-right): near edge **7.9 cm in front of the base axis**, centred left-right on it.
- Mat top should be about **1.1 cm above the bottom of the robot base**. Write down the real value.
- Vial: the sim body is 30 mm wide and 100 mm long, the cap 34 mm wide and 17 mm long. Write down yours.
- Only one vial, lying on its side on the right half of the mat, within 26 cm of the base axis. Take the rack off the mat.

**2. Arm.** Plug in the power supply, then USB.
```bash
uv run lerobot-find-port
uv run lerobot-calibrate --robot.type=so101_follower --robot.port=PORT --robot.id=lab_follower
```
For the "middle of range" step, hold the pose in `zero_pose.png` (upper arm straight up, forearm straight forward, wrist in line). Then sweep every joint through its full range.

**3. Joint conversion.**
```bash
uv run python real.py zero --port PORT       # hold zero_pose.png again, press Enter: writes real_cal.json
uv run mjpython real.py mirror --port PORT   # arm goes limp; move it by hand and watch the sim copy
```
In `mirror`:
- Move one joint at a time. If the sim turns the other way, flip that joint's entry in `"sign"` in `real_cal.json`, then re-run `zero`.
- Jaw: closed should read about **-0.17**, open about **1.7**. If they're swapped, set `"grip_flip": true`.
- Close the jaw on a vial by hand and note the jaw angle. The sim stalls at 0.01–0.18. If yours is outside `HOLD_Q` (-0.05 to 0.4) in `tracked.py`, change `HOLD_Q`.
- Touch the tip to a few spots on the mat and compare the printed forward / left / height with a ruler. That checks the whole frame.

**4. Camera.** Mount the C920 and plug it into the laptop. macOS will ask for camera permission the first time.
```bash
uv run python vision.py intrinsics --camera 0        # move the checkerboard around: RMS should be < 0.5 px
uv run python vision.py extrinsics --camera 0 --marker 20 15
```
- For extrinsics, the marker lies flat with its centre 20 cm forward and 15 cm left of the base axis, TOP edge facing away from the robot.
- Open `extrinsics.jpg`: the yellow outline should sit on the mat edges, and the red arrow should point forward from the base axis.
- If `--camera 0` is the laptop's own webcam, try 1.
- Take the marker away when you're done. The camera must not move after this.

**5. Vial detection.** Put the vial at a spot you measure with a ruler, then:
```bash
uv run python vision.py detect --camera 0
```
- Compare the printed pose with your measurement. Open `detect.jpg` and `mask.jpg`.
- The thresholds were tuned on sim renders (blue cap, light body). If the vial isn't found, adjust `CAP_LO/CAP_HI` (cap colour) or `BODY_V/BODY_S` in `vision.py`.
- If the centre is off along the vial, change `CAP_SHIFT`.

**6. Shadow run (the real arm doesn't move).** A sim arm lifts a vial placed where the camera found the real one:
```bash
uv run python real.py run --sim --camera 0 --policy policy-tracked
```
Check `real_runs/<time>-sim/ep000.mp4`.

**7. Real runs.** Keep a hand on the arm's power plug.
```bash
uv run python real.py run --port PORT --policy policy-tracked --vial 20 -6 30 --max-delta 0.025   # by hand, half speed
uv run python real.py run --port PORT --policy policy-tracked --camera 0 --episodes 10            # camera, full speed
```
- `--vial FWD LEFT CAP`: cm forward / left of the base axis, and the direction the cap points in degrees (0 = away from the robot, 90 = to its left).
- Each episode: PARK → find the vial → HOME → 7.5 s of policy → hold → you answer y/n → the jaw opens.
- Ctrl+C stops the policy and holds the arm in place.
- Logs go to `real_runs/<time>/`: `trials.csv` plus one `.npz` per episode (angles, targets, actions, vial estimate, loop timing). Keep these; they feed the failure loop later.

## Known gaps

- **Dynamics:** lift-v1 never saw randomized physics (friction, servo strength, backlash, delay). `TrackedLiftEnv` only adds the tracker, encoder rounding and detection noise.
- **Gripper force:** LeRobot caps the real jaw at 50 % torque. The sim jaw's strength wasn't measured.
- **Slips:** the tracker only notices a slip once the jaw closes on nothing. A vial nudged before the grasp keeps its old estimate.
