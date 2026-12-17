# Real-robot ledger

One entry per lab session: what was run, what happened, and what it changed. Trial logs are in `lift/real_runs/` (`trials.csv` + one `.npz` per attempt). Procedures live in [lift/README.md](../lift/README.md); this file is the history behind them.

## Session 1 · 2026-10-08 · first real runs of the lift policy

**Setup.** NVIDIA lightbox ([docs/workspace.md](workspace.md)); SO-101 follower (borrowed); MacBook Air with LeRobot 0.6.1; port `/dev/tty.usbmodem5A7A0563651`; LeRobot id `lab_follower`. Policy `policy-tracked` (lift-v1 fine-tuned with the tracker's view). Vial pose typed by hand (`--vial`); the C920 was not used yet.

### Calibration: what went wrong and the fix

| Problem | How it showed up | Fix (now in the README) |
|---|---|---|
| Mat 2.4 cm too high? | First height reading 3.5 cm; actually a misunderstanding of "bottom of the robot base" | Robot's underside = floor it stands on. The mat was 0.6 cm *lower* than sim; an extra foam board under the mat fixed it (≈1.0 vs sim 1.1) |
| Wrist roll 90° off | `mirror`: gripper horizontal in real, vertical in sim | Redo `zero` matching `zero_gripper.png`: fixed jaw bottom, moving jaw top, wrist camera to the robot's left |
| Hand-held zero pose is inaccurate | Touched spots read 7–10 cm off; base offset differed by 9° between two zero runs | New `real.py touch`: touch 6 marked spots, least-squares fit of the first four joint offsets. Error 6.8–9.6 cm → 0.2–1.4 cm |
| Spots measured from the wrong center line | Used 24 cm from the mat's left edge; true center is 22.8 | Re-marked and re-ran touch: base correction 3.4°, 0.8 cm rms. `touch` now saves raw readings so a mis-measurement can be refit |
| Ruler measured from the mat edge, code from the base axis | Constant 9 cm forward error at every spot | Convention written down: `--vial` is from the base axis = mat edge + 7.9 |
| Touch fit ambiguity after the crash | Third touch gave a 19.6° wrist correction, 1.2 cm rms; the previous calibration was working | Restored the previous offsets (`offset_used` in `touch_points.json`). Wrist and shoulder/elbow trade off when all touches use similar wrist angles |

Final calibration: offsets (deg) base 3.4, shoulder −7.2, elbow 3.5, wrist −9.1, wrist roll −92.7; all signs +1; no gripper flip. Jaw: −0.16 closed, 1.71 open, 0.13 holding a vial.

### Incident: wrist camera mount snapped off

On the first successful real lift, the wrist camera mount broke against the upper arm. In sim the policy folds the arm back to lift and presses the mount into the upper arm in 24 of 30 episodes (also gripper vs shoulder in a few); the sim treated it as a harmless contact. The fixed jaw was undamaged.

Fix: self-collision guard in `real.py`: targets that bring robot parts within 2 cm are refused; slow moves are refused if their path touches. Sim: self-contact 24/30 → 0/50 episodes, lifted 20/30 → 30/50. New check `check_no_self_contact`. Replacement STL for the mount: TheRobotStudio SO-ARM100 repo, `Optional/SO101_Wrist_Cam_Hex-Nut_Mount_32x32_UVC_Module` (compare with the broken part first).

**Lesson for training:** model the wrist camera mount and penalize self-contact, or the policy will learn to use it as a lever.

### Results (logged attempts)

| Pose (`--vial`) | Speed | Logged | Notes |
|---|---|---|---|
| A: `17.9 -6 -90` (sideways, cap right) | 0.035 | 2/11 | Many more successes were not logged. Sim: 3/3 |
| B: `21.9 -10 0` (cap away) | 0.035 | 0/3 | "undershoots vertically". Sim: only 1/3 at this pose |
| 1: `18 -10 0` (cap away) | 0.05 | 0/7 | The first few attempts had the vial lying sideways by mistake (log says cap 0), so they don't count. One note says the jaws seemed too far left |

### What we learned

1. **Half speed breaks the policy** (sim: 5/30 at 0.025, 15/30 at 0.035, 20/30 at 0.05). Use full speed; the guard makes it safe.
2. **The real arm presses harder and lower than the sim.** At the grasp, the joint readings put the tip 1.6–3 cm below the mat (impossible; the links bend and the foam compresses under full servo force), and it closes earlier (step ~49 vs ~67 in sim). The gap grows with reach. This is the main sim-to-real gap to train for (randomized compliance, soft mat).
3. **Some poses are hard even in sim** (B). Check new poses with a shadow run first; a grid search found 13 poses that work 4/4 in sim despite 1 cm / 10° errors (listed in the README).
4. **Log every attempt**, including successes, with a note on how failures looked.

### Next session

- Run the six sim-reliable poses, 3 logged attempts each, at full speed, with the vial placed carefully (body center on the mark, orientation checked).
- Set up the C920 (calibration + detection tuning) and switch to `--camera 0`.
- Reprint the wrist camera mount if the robot's owner wants it back; redo `touch` afterwards.
- Training-side: randomize stiffness/compliance and add a soft mat; widen the vial area beyond the right half of the mat.

## Session 2 · 2026-10-14 · grasp fix, camera in the loop

**Setup.** Same as session 1 (port unchanged). Calibration check with `mirror`: 24.4 fwd / 0.0 left / 0.3 above the mat at a 23.9 / 0 spot, so no `touch`. Wrist camera mount not replaced.

### Fixes

| Problem | How it showed up | Fix |
|---|---|---|
| Lifts, then lets go and retries | The real jaw closes at about half the sim's speed (LeRobot's soft servo gains), so it reaches the vial after the arm starts rising; the policy reopens before the jaw stalls, and the joint readings put the tip 3 cm low. The tracker never saw a grasp; the policy thought the vial was still on the mat | Real arm only (`tracked.py`, `REAL_HOLD_Q`): count the vial as held once the jaw closes past 0.25 within 6 cm of it, no stall needed. Empty closes (−0.15..−0.17) still unlock. Sim with this rule: 23/24 vs 20/24 on the six poses |
| "Move it clear by hand" with the motors on | Slow move to PARK refused (self-contact on the path); the arm couldn't be moved | `move()` now offers to switch the motors off, waits, and holds the new position before retrying |
| Answers logged wrong | An Enter pressed during the run answered "Lifted?" as no; the "y" went into the note | Keys typed during the run are discarded before the prompt. Mislogged attempts corrected (`y` notes) |
| Camera blocked | macOS camera permission for VS Code | System Settings → Privacy & Security → Camera, then restart VS Code |
| Lens calibration RMS 1.6 px | Board moving while captured | Only still views are taken (corners move < 3 px); worst fifth dropped |
| Lens fit wrong at low RMS (fy = 2.1 fx, k3 = 25) | Vial 2 cm off; camera pose nonsense | Fit with square pixels, no k3, no tangential terms. Focal 635 px at 640×480 (53° across) |
| Marker not found / camera pose wrong | `aruco.png` printed "fit to page" (17.5 cm, not 10); marker partly out of view; marker a quarter turn off (top edge must face the back wall) | `vision.py extrinsics --size 17.5`; check `extrinsics.jpg` |
| Vial read 1.5–2 cm short | Marker centre measured ~1.5 cm off (the black square isn't centred on the sheet) | Tried marker positions until the yellow mat outline sat on the real mat edges: 21.5 / 12 (not 20 / 12). Camera at (24.9, 37.0, 40.0) cm, matching the wall slot. Detection then 0.4 cm / 3° off |
| Cap and body detected as separate blobs | The dark band at the cap's thread splits them; only the cap was measured (angle 100° instead of 0°) | Morphological close joins them |

### Results (logged attempts)

| Vial pose from | Pose | Result | Notes |
|---|---|---|---|
| typed, before the grasp fix | `18 -6 0` | 0/1 | lifted, let go, retried |
| typed | `18 -6 0` | 4/4 | |
| typed | `18 -10 0` | 2/5 | 0/7 in session 1. Two of the misses came with the PARK refusal |
| camera, wrong marker position | about `18 -6 0` | 1/3 | undershot ~2 cm; the success was with the vial moved toward the robot to compensate |
| camera, final calibration | `18 -6 0` | 2/3 | readings 17.6–18.0 / −5.8..−6.2 |
| camera, moved around | various | 2/4 | failed at (20.7, 0, 3°) and sideways (21.7, −3.2, −96°) |

### What we learned

1. **The real jaw is slow.** The tracker's grasp test was tuned on the sim's fast jaw; any rule that waits for the jaw to settle is late on the real arm. Train with a slower jaw (and LeRobot's P gain) next time.
2. **Holding reads +0.07, an empty close −0.15..−0.17.** That's enough for an automatic success check: it agrees with all 20 logged answers this session.
3. **Check the camera against the mat, not a ruler.** The mat outline in `extrinsics.jpg` / `detect.jpg` shows a marker placement error at once; a ruler check on the vial mixes in placement errors.
4. **Retries hurt on the real arm:** after a miss the policy presses into the mat again. Now stopped after the first missed grasp (`--retry` to allow).

### Added after the session

- **One grasp per attempt:** the episode stops when the jaw reopens after closing on nothing. Sim: 20/24 with and without (no cost); it would have stopped all 4 camera-run misses that retried.
- **Auto-judge:** the y/n prompt defaults to the guess from the final jaw reading and tip height; Enter accepts it.
- **Video:** with `--camera`, each attempt is recorded to `ep###.mp4` in the run folder (C920, ~15 fps) for reviewing failures.

### Next session

- Many random placements with `--camera 0` (videos on), to map where it fails.
- Training: slower jaw / soft servo gains, compliance and a soft mat, sideways vials.
- Place policy: measure the real rack against the sim's; sim test of place with the tracker's view first.

## Session 3 · 2026-10-15 · camera runs with video, first place attempts

**Setup.** Same port; camera unmoved (mat outline still on the mat edges). Recording didn't slow the loop (19.3 ms).

### Lift with the camera (`lift/real_runs/20261015-144540`)

5/9 (one attempt skipped). Inside the trained area 3/4; 3–6 cm left of centre (trained to 2 cm) 2/3; clearly outside (5.5 left, 18 right) 0/2. Videos: a diagonal vial (37°) had the jaw land on its narrow end and knock it, then one-try stopped the attempt; a vial on the left half got swiped off the mat. The auto-judge matched every answer.

### Place on the real arm (`lift_and_place/real_place.py`, runs in `lift_and_place/real_runs/`)

New runner: reuses `lift/real.py` (calibration, safe moves, camera, recording), the place tracker with the fixed in-hand model and the real jaw's grasp rule, lift's guard minus the moving-jaw/wrist pair, one grasp try. Sim with the same loop: 22/30. Rack: printables 1675961, yellow, on the sim's spot (its near edge 11.2 cm from the mat's near edge, right side 8 cm left of centre); the camera overlay put the expected slot centres within a few mm of the real holes. Slot 0.

**1/7 placed**, and that one after nudging the rack. Three causes:

1. **The vial pivots in the jaws when turned upright** (videos: tilted ~45° or lying across the jaws over the slot; upright in the success). The arm's own estimate had the vial within 3–5 mm of the slot and lowered it fully, so the policy did its job on what it knew. LeRobot caps the gripper at 50 % torque and drops to 25 % after a few seconds of squeezing (`Overload_Torque`), and place grips 3.5 cm from the centre, a long lever for gravity. Try: rubber or silicone on the jaw tips; then a modestly higher overload torque; train with a weaker, slippier grip.
2. **Grasps miss sometimes:** the script's grip doesn't tolerate a few mm of camera error (sim: 81.5 → 68 % for the script itself, `docs/1-real2sim2real/place-ledger.md`).
3. **A cm or two off at the rack:** the touch calibration was fitted only with the tip on the mat; at rack height with the wrist turned the small offset errors add up. Measure it once (mirror, vial held in slot 0) and correct, or add raised touch points.

### Next session

- Jaw padding, then place again (3 attempts) to confirm cause 1.
- Mirror check of the slot offset.
- Retrained policies (grip, weaker grip, real rack, slow jaw, wider area).

## Between sessions · 2026-10-16/17 · lift retrained for the real gripper

The sim gripper now has LeRobot's 50 % torque limit (`scene.GRIP_FORCE`, shared with place), so the sim jaw closes at the real speed; the trackers use the real arm's grasp rule in sim too (`real.py`, `TrackedLiftEnv`). `policy-tracked` fine-tuned 30M more steps → v2: 61/100 on held-out poses through the real-arm loop (v1 in the same sim: 57/100 on validation). `real_checks.check_loop_with_true_vial` now tests `policy-tracked` (lift-v1 drops to ~4/10 with the slower jaw).

## Session 4 · 2026-10-20 · wrist camera remounted, first automatic place success

**Setup.** Reprinted wrist camera mount installed (the sim model always had one; the self-collision guard keeps a 2 cm margin). Camera unmoved (mat outline still fits).

| Problem | How it showed up | Fix |
|---|---|---|
| Jaw only closed halfway | Servo reported fully closed (−0.17) while the jaw stood half open: the moving jaw went back onto the servo's splined horn a few teeth off when the gripper was taken apart for the mount (a blocked jaw would have stalled and read ~halfway) | With the servo holding "closed", unscrewed the jaw, pushed it closed, re-seated it on the spline. The cable socket doesn't matter: both servo sockets are the same bus |
| Calibration drift after the remount | Mirror: 1.5 cm off; lift grasps closed ~2 cm right of the vial; place-v3 knocked vials away (its grip aims only 4 mm off-centre, so a 1–2 cm sideways error puts the fixed jaw on the vial) | `real.py touch` again. Two failed attempts (2.7 and 2.5 cm rms, corrections up to 35°) were from touching the ±6 cm spots at 15 cm forward instead of 11. Correct touches: 1.2 cm rms, corrections 4–9°, saved |
| Wrist camera cable on the mat | Video: the cable dragged across the mat near the vial | Tie it along the arm or unplug it (unused) |

**Results.** Rack detected by the camera at 18.2 / 9.2 cm (corner, from the base axis), turned 0.7°: its old mark within ~1 cm. Lift check: 1/2. Place-v3 after the recalibration: **placed with the cap away from the robot, judged automatically (cap 0.6 cm from the slot centre)**: the first fully automatic real attempt (rack from the camera, camera verdict, failure label, scene logged). Cap toward the robot: the jaws came down on the cap's edge (the grip point sits 3.5 cm toward the cap, near the robot) and pushed the vial. Logged place attempts so far: 16 (3 placed).

**Next session.** A batch of ~10 place attempts with mixed vial headings (for the first real failure-guided round); then place-wide with the rack moved.

## Session 5 · 2026-10-22 · every place attempt missed: camera and arm disagree

Wrist camera mount removed before the session. Place-v3: 0/6. The logs showed the policy closing where it did on 10-20 (in its own view), so the error was in the real world: with the jaws on a tube, the arm read 26.5 / −2.4 cm while the camera put it at 24.7 / −8.1. Mirror checks with the gripper pointing down can't see a wrist-flex error that shows up as height when the gripper is horizontal; added `real_place.py --tip-dz` (cm added to the tip height the policy sees), left at 0. The servos also lost power once (barrel jack replug fixed it). The failure labeller reads every real missed grasp as "dropped": the slow jaw passes through the "holding" range while it closes.

## Session 6 · 2026-10-27 · servo calibration overwritten, gripper cable fault, first success with an arm-measured rack

| Problem | How it showed up | Fix |
|---|---|---|
| Someone recalibrated the arm with LeRobot | "no LeRobot calibration for id 'lab_follower'": every servo's homing offset and range differed from our file (wrist roll by ~84°, gripper range 2046–2898 instead of 2013–3511) | Wrote our 10-08 calibration back into the servos; their values saved in `lift/servo_cal_found_20261027.json` |
| Arm drifted since 10-20 | Touch calibration: errors 1.1–3.5 cm before the fit | Redone: corrections 4–6°, 1.4 cm rms (saved) |
| Camera frame off by 3–8 cm vs the arm | Arm on the tube vs camera: 8 cm sideways; rack corner 3 cm | Extrinsics redone with the marker's centre **measured by the arm** (mirror), so the camera is calibrated to the arm's frame: reprojection 0.5 px. Afterwards 1–4 cm disagreement remained |
| All servos silent mid-run | "no status packet", then no motor at any baud; LEDs on | **The gripper servo or its cable shorted the shared data line**: with it unplugged, motors 1–5 answered. Reseated / replaced, then all six worked |
| Release misses the slot by ~2–3 cm | Policy's own estimate: tube within 0.5 cm of the slot at release | `real_place.py --rack FWD LEFT` (rack corner from the arm instead of the camera; turn still from the camera), then shifted 2 cm left: **placed** (1/2; the other was a cap-toward missed grasp) |

## Session 7 · 2026-10-28 · release aim scatters ~3 cm between grasps

Rack and servo calibration unchanged since 10-27. Added `real_place.py --pause-release`: the arm holds just before letting go so a person can measure the tube against the hole (a camera frame is saved at the pause). With `--rack 19.3 10.1`: one placed, two missed by about 3 cm right and 3 cm toward the robot, from nearly the same start. Shifting the target by that (`--rack 22.3 13.1`) overshot: the camera saw the tube standing 6.7 cm from the target, likely in the neighbouring hole. **The aim error varies grasp to grasp by ~3 cm (the hole allows ±7 mm), so no fixed offset fixes it.** Likely cause: the tube seats differently in the jaws each grasp and the tracker assumes one fixed in-hand offset.

**Place totals:** 38 logged attempts, 5 placed (10-27/28: 16 attempts, 2 placed).

**Next (home).** Camera check of the held tube before lowering: detect the upright tube's blue cap from above (as `detect_placed` does for a placed tube) and correct the tracker's in-hand offset, so the policy re-aims (sim-test with simulated detection first). Sim-replay each real failure to separate policy failures (kept for condition C) from sim-to-real-gap failures. Fix `loop.py` (base demos file, narrow vs wide judging) and the labeller. Then condition C. Extension idea: [mimicgen.md](https://github.com/CS6341-Robotics-Group5/so101-rl/blob/yusuf-full/docs/2-mimicgen/mimicgen.md).

## Session 8 · 2026-11-10 · new leader and follower arms, 30 teleoperated demos

New direction: one recorded demo handed to language models (`oneshot/llm_control.py`), with SmolVLA fine-tuned on
the same 30 demos as the trained comparison. Both new arms came preassembled with servo ids 1–6 at 1 Mbaud, so
`lerobot-setup-motors` was skipped. Leader: 5 V servos, id `lab_leader`. Follower: 12 V servos on a 12 V supply,
id `lab_follower2` (the old arm's `lab_follower` calibration is untouched). Calibration files backed up in
`lift/calibration/`. Added LeRobot's `viz` and `dataset` extras.

| Problem | How it showed up | Fix |
|---|---|---|
| Leader gripper range 2046–2048 | Trigger not moved during calibration | Re-ran with the trigger squeezed: 2041–3242 |
| "Input voltage error" on leader id 6 | After calibration, while disconnecting | All servos read 4.9–5.0 V afterwards (limit 4.0): a momentary dip; reseat the barrel plug / gripper cable if it returns |
| Record loop at 14–20 Hz instead of 30 | Warning at the start of recording | Live viewer is heavy on the laptop: record with `--display_data=false` if it persists |

**Data.** `~/.cache/huggingface/lerobot/yusuf/so101_place_20261110_133722`: 30 episodes, 15–33 s, 30 fps, front
(webcam, index 0) and wrist (index 1) cameras at 640×480, task "Pick up the tube and place it upright in the
rack". Rack fixed, always the hole nearest the robot; tube position and heading varied (mostly between the rack and
the robot). All 30 end with the tube standing in the slot; each has one grasp and one release. Forward kinematics
with the old arm's `real_cal.json` puts the grasps at 0.6–1.2 cm tip height and every release at about
29 / 8.5 / 10–16 cm, so the old offsets are roughly right for the new arm.

**Next.** Tape the setup (base, rack, webcam) and 10 test spots with cap arrows; run `llm_control.py` with the
chosen models on those spots; fine-tune SmolVLA on a GPU (Jetson Thor or Colab) and test it on the same spots.

## Session 10 · 2026-11-13 · Overnight retraining (no gain), SmolVLA first test, servo voltage corrected

**Correction to session 9.** Both followers have 12 V servos (STS3215 C018), so the sim's servo strength was right.
The overnight runs below randomized the arm servos down to 1.6–2.3 N m, weaker than the real arm.

**Overnight runs (sim).** Neither beat its starting policy.

| Run | Normal scenes | Randomized scenes | Compared with |
|---|---|---|---|
| Place residual (`residual.py`, 40M steps) | 2 % | 4 % | place-wide alone: 66.5 % / 10.5 % (200 validation) |
| lift-robust (`lift/robust.py`, 20M steps) | 38 % | 12 % | lift-tracked: 34 % / 10 % (same 50 scenes) |

The residual learned to hover over the slot: holding there pays every step, and with success rare under
randomization the 1000-point place reward almost never arrived.

**The script and speed.** place-wide copies the script played 1.5× faster. Replayed on 60 scenes, the script places
50 % at 1.5× and 80 % at its own speed (37 % and 75 % with the weaker servos). The gain did not carry over to copies
(`robust_bc.py`, 200 validation scenes, normal / randomized):

| Copy of the script at its own speed | Seed 0 | Seed 1 |
|---|---|---|
| Exact state, nothing randomized | 52.5 % / 8 % | 60.5 % / 9.5 % |
| Real-arm view, nothing randomized | 32.5 % / 7 % | 54.5 % / 14 % |
| Real-arm view, servo strength randomized | 47.5 % / 10 % | 14 % / 3 % |
| Real-arm view, everything randomized (3 seeds) | 1–10.5 % / 0–8 % | |

Copies vary a lot by seed. No recipe moved the randomized score: it is dominated by the 2° joint error and 1 cm
camera offset, which the policy cannot sense.

**Gripper tag (sim test, place-wide, 60 scenes).** Measuring the camera-vs-arm offset from a tag on the gripper and
shifting the tube and slot by it removes a camera offset completely (1 cm offset: 47 % without, 62 % with; no
offset: 68 %). It does not help with joint error (2°: 32 % without, 35 % with).

**Servo load (all 1,096 logged real episodes).** Share of steps more than 10° behind the target: shoulder lift 8.7 %,
elbow 2.7 %, wrist roll 1.8 %, shoulder pan 1.3 %, wrist flex 1.1 %; the gripper 79.7 % (by design: it squeezes).

**SmolVLA, first real test (new follower).** Reaches and grasps from the demos' start pose; grips the tube near the
top and misses the hole; no grasp on a sideways tube. Details and the command: [3-foundation-model/](3-foundation-model/).

**Code.** Notebooks removed (`so101/*.py` are plain modules). `fail2sim.py` and `loop.py` annotated.

**Next.** Slower lift and place policies with servo-side limits; new SmolVLA demos on the old follower; replace the
shoulder-lift servo (C018).

## Session 9 · 2026-11-12 · LLM controller on the new arm; old arm: elbow swap, shoulder gear failure

Two followers are now in use. Both have 12 V servos (STS3215 C018), the rating the sim models:

| Arm | LeRobot id | Servos | Used for |
|---|---|---|---|
| New follower (with the new leader) | `lab_follower2` | 12 V | 30 teleop demos (session 8), SmolVLA, LLM controller |
| Old follower | `lab_follower` | 12 V | Lift / place RL policies |

The sim models every servo at 2.94 N m, the 12 V rating, so servo strength matches on both arms.

**LLM controller (`oneshot/`, new follower).** Claude Haiku 5.5 and Sonnet 5.5 through OpenRouter, one teleop demo
(episode 25) shown as images. One tube: Sonnet 1/6 placed ($1.44), Haiku 0/1. Two tubes: 0/4. The one success was
luck: the tube tilted in the jaws on every other lift. Cause found in the logs: after a grasp, every later move
re-commanded the jaw to its *measured* (stalled) position, so the squeeze stopped. Fixed (`arm.jaw_target`, tools
version 2), not yet re-tested on the arm. Added `session.py` (guided run of all 10 spots per model, Ctrl-C labels:
safety / loop / setup). Details: [side-llm-control/ (branch yusuf-full)](https://github.com/CS6341-Robotics-Group5/so101-rl/tree/yusuf-full/docs/side-llm-control).

**SmolVLA (lab GPU machine).** Fine-tune of `lerobot/smolvla_base` on the 30 demos started on GPU 1 of the lab
machine (2× RTX 6000 Ada): 1.04 s/step at batch 64, 19.6 GB, 20k steps ≈ 5.8 h, checkpoints every 2,500 steps.
Details: [3-foundation-model/](3-foundation-model/).

**Old follower: elbow replaced.** New servo came with factory ID 1, clashing with shoulder pan (both IDs 1 and 3
"missing"). Set to ID 3 with `bus.setup_motor("elbow_flex")`, connected alone. Recalibrated (`lerobot-calibrate`,
old file backed up at `~/lab_follower_before_new_elbow.json`), then `real.py zero`.

| Problem | Symptom | Cause / fix |
|---|---|---|
| Wrist roll 90° off in `mirror` | Sim gripper turned 90° | The zero pose was held with the roll turned; offset adjusted |
| Camera holder on the other side in sim | `mirror` matched jaws or holder, not both | The real holder is mounted on the other side: sim `camera_mount` turned 180° (self-collision guard) |
| Wrist roll pinned at −89.6° | Commanded −110° for 320 steps | Recalibration put roll's 0/4095 wrap point inside the working range (zero moved ~180° because the roll was held differently). Old roll calibration restored; real_cal roll offset −1.53 rad. **Must be written to the servo: `lerobot-calibrate`, press Enter only** |
| **Shoulder lift snapped** during a place run | With torque off, stops at position 2658 (calibrated range to 3298) | Most likely a chipped gear tooth. The place policy commands ~170°/s and lets targets lead by 20° (`LEAD`), so the shoulder runs at full torque and max acceleration on every swing; the logs show the same 11–19° lag on every real run since October. Accumulated wear. **Servo needs replacing** |

Runs before the failure: lift 1/3; place 0/5 (2 dropped, 3 not in slot, releases short and low). Likely from the
hand-made zero after the elbow swap (`real.py touch` not redone) and the new fixed jaw with the ESP32 camera mount.

**Sim findings (evening).** place-v3 places only 31 % on today's wide scenes (it was trained on the narrow layout);
place-wide 67.5 % (40 validation scenes). With realistic errors per episode (servos 1.6–2.3 N m, gripper 0.9–1.47,
2° calibration error, 1 cm camera offset) place-wide drops to 15 % and lift-tracked from 40 to 10 % (20 scenes).
Each error alone, place-wide: arm servos 48 %, camera 32 %, calibration 28 %, arm + gripper strength 10 %.

**Retraining with randomization (overnight).** Place: residual RL (`lift_and_place/residual.py`), place-wide frozen,
PPO learns a small correction, trained in that randomized sim with a strain penalty. Lift: lift-tracked fine-tuned
with PPO in the same randomization (`lift/robust.py`, `train.py --task lift-robust`). Write-up and options:
`1-real2sim2real/policies.html` (not in git).

**Next.** Replace the shoulder-lift servo (STS3215 C018, 12 V, 1:345); set ID 2; recalibrate that joint only;
`real.py zero` and `touch`. Add servo-side limits on every connect (torque, current, acceleration, speed) and a
wrist-roll wrap check. Lower `LEAD`. Evaluate the overnight policies in sim before the arm.

## Session 11 · 2026-11-17 · follower 1: new shoulder servo, recalibration, new policy-slow on the arm (0/2)

**Arm names from today.** A second leader arrived. Pairs are numbered by follower:

| Name | LeRobot id | Was called | Used for |
|---|---|---|---|
| Follower 1 | `lab_follower` | old follower | Lift / place policies; SmolVLA demos from this session on |
| Leader 1 | new today (id to be set at calibration) | — | Teleop for follower 1 |
| Follower 2 | `lab_follower2` | new follower | The 30 demos of session 8, first SmolVLA test, LLM controller |
| Leader 2 | `lab_leader` | the leader / new leader | Teleop for follower 2 |

**Shoulder-lift servo replaced (follower 1).** STS3215 12 V 1:345. Set to ID 2 while connected alone, before
mounting (`bus.setup_motor("shoulder_lift")`); first try found no motor: the 12 V supply was not plugged in.
`lerobot-calibrate` three times, then `real.py zero`, `touch` twice, camera extrinsics.

| Problem | Symptom | Cause / fix |
|---|---|---|
| Wrist roll range off by a quarter turn | `zero` read the roll at −87° | LeRobot centres the roll's full turn on the pose held at "middle of range". Hold the **zero pose** there (fixed jaw down, wrist camera on the robot's **right**; the README said left). Now 0.0°, range ±180°: covers the sim's ±2.8 rad |
| Elbow range ends at +1.42 rad (sim +1.69) | Same in two calibrations | The real arm's stop. The policy asks for more in ~27 % of sim scenes; clipped |
| Touch fit stuck at 1.3 cm rms | Two runs, same error; first run moved wrist +8.7°, lift −6.7° | All touches have the jaws down at mat height: wrist and shoulder/elbow offsets can't be told apart |
| Mat outline 2–3 cm off in `detect.jpg` | Camera moved since October | `vision.py extrinsics --marker 23.5 -3.5 --size 17.5`: the print is 17.5 cm, not 10, and the square is not centred on the sheet (2 cm). New `vision.py live` shows the outline live. Camera at (24.7, 34.6, 40.4) cm |
| First full run: user pulled the plug | "Shoulder pushed back into the body, elbow going backward" after the prompt | Not reproduced. Log lost (now saved before parking). Stepped runs (`--stop-after 10 / 30 / 60`) tracked the sim: lags 7–18°, as in every run since October |

**Safety added.** Commands stop 3° short of each calibrated servo end (`SERVO_MARGIN`); `--stop-after N` runs N policy
steps and holds; an early stop waits for Enter before parking; the episode log is saved before the arm moves again.
The 10-step test used `--speed 0.5`: fine for a short test, but policy-slow needs speed 1.0 (sim, 100 scenes:
66 % at 1.0, 38 % at 0.67, 22 % at 0.5).

**New policy-slow on the arm: 0/2** (`20261117-140039` dropped, `20261117-140151` missed grasp; vial ~23 cm forward,
cap away, slot 0). The dry run of the same scene placed. No command was out of range or clipped; servos peaked at
37 °C and 0.23 A. In the second run the arm's own kinematics put the closing jaw 0.7 cm from the grip point and
0.6 cm above the mat, and the release hover 3.9 cm above the rack top (as trained). Seen by eye: the jaws came down
past the cap end, and over the rack the gripper was 2.5–4 cm lower than that. So the arm's idea of where its tip is
was off by centimetres, in a pose-dependent way.

**Sim: how much calibration error the policy tolerates** (new policy-slow, 100 validation scenes, full-strength
servos): no error 67 %; joint offsets 2° + camera 1 cm: 15 %; 3° + 2.5 cm: 9 %. A servo-stiffness gap also exists
(LeRobot sets P = 16; the sim's joints lag 2–3° where the real ones lag 11–18°), but every earlier real run had the
same lag, including the placed ones.

**Tried and dropped: an ArUco marker on the gripper** (4.5 cm, on the back of the wrist-camera board).
- Shifting the vial / slot inputs by a measured camera-vs-arm difference made sim worse (15 % → 3 %): the policy
  never saw a vial or slot at another height.
- The C920 sees that face only with the jaws pointing down near the mat (40–50° off); in other reachable poses it is
  > 50° away, and a jaws-down pose over the slot is out of reach in > 90 % of scenes. So it could correct the grasp,
  not the release.
- Kept: `real.py camcal` (hand-held poses with the marker; fits camera pose, marker position and lift / elbow /
  wrist offsets together; sim-checked, not yet run on the arm).

**Open problem (to research).** The pipeline is open-loop in metres: one photo, then joint angles. It needs camera
pose, joint offsets and arm model right to ~1 cm at once. Ideas: touch points at other heights and wrist angles (the
rack's top is a known 7.9 cm); a camera that always sees the gripper; closing the loop on the gripper in the image;
training with calibration errors randomized; a policy from images (SmolVLA).

**Next.** SmolVLA demos on follower 1 with leader 1 (leader on loan for a few days). Don't recalibrate follower 1
after recording: the model learns its joint numbers.

## Session 12 · 2026-11-18 · why calibration never ends, and a design that needs less of it

**SmolVLA demos.** 50 teleop demos on follower 1 with leader 1 (`lab_leader1`; calibration backed up in
`lift/calibration/lab_leader1.json`), merged as `yfshaikh/so101_place_f1` (31,320 frames, front + wrist cameras).
Training on the lab GPU from the follower-2 model (`smolvla/train.sh`, `NAME=smolvla_place_f1`, ~6 h). The first try
died at step 274 when the user logged out; restarted while logged in.

**The front camera moves.** Registering each demo's first frame onto demo 0's view (ORB features on the mat,
homography) shows the C920 moved four times during the 50 demos: 0–4 px, ~11 px, ~5 px, then ~40 px for the last 8.
Today it also came up at 640×360 instead of 640×480, which makes the outline wrong (replug fixed it). After the
registration the rack is found at the same spot in all 50 demos (23.5, 8.8 cm, within 2 mm), so **realigning the
camera from the mat itself works** (no marker, no extrinsics run).

**Calibration from the demos (tried; not installed).** Grasp moments (jaws stop closing) and release moments (jaws
start opening) from the gripper trace, vial and rack from each demo's first frame. All 50 vials went into slot 0
(checked in the last frames). Fit: joint offsets (pan, lift, elbow, wrist flex) + where the vial sits in the jaws.

| | Current calibration | Fitted | Fit on half, tested on the other half |
|---|---|---|---|
| Release, xy | 2.9 cm (2.6 cm forward bias) | 1.0 cm | 1.1–1.2 cm |
| Grasp, across the vial | 1.3 cm | 1.0 cm | 0.9–1.1 cm |
| Grasp, height | 1.1 cm | 0.6 cm | 0.5–0.6 cm |

Corrections: elbow +3 to +6°, wrist flex −8 to −11°, pan −2°. Applied to yesterday's two failed runs, they predict
the grasp 1.5–2 cm further forward and 1–1.5 cm lower than the arm believed (matches the overshoot), but almost no
change at the release (seen: 2.5–4 cm low). So it explains part of the failure, not all of it.

**Why calibration never ends.** policy-slow turns one photo into absolute joint targets, so camera pose, joint
offsets and arm model must agree to ~1 cm, every session, everywhere on the mat. The errors are small one by one:
1° at the shoulder is ~6 mm at the jaws, a 1° camera tilt ~9 mm on the mat, plus printed-part tolerances, ~1° gear
play and gravity sag. They stack, and they change with the pose.

**Options considered** (research notes + course slides, 2026-11-17/18):

| Option | Fixes calibration? | Fail2Sim / RL in sim? | Verdict |
|---|---|---|---|
| ArUco marker on the gripper, seen by the front camera | Would, if visible | Yes | Dropped: the camera sees no gripper face in grasp poses; over the slot such poses are out of reach; shifting inputs made sim worse (15 % → 3 %) |
| SmolVLA from teleop demos | Yes (pixels in, joints out) | No (not state-based) | Running as its own direction (3); not the Fail2Sim handoff |
| MimicGen | No: still one photo → absolute targets | Yes | Doesn't address this problem; stays direction 2 |
| Human corrections (TRANSIC, DAgger) | Yes | Partly | Needs many hours on the leader, which is on loan for days |
| Calibration from demos | Partly (above) | Yes | Explains the grasp error, not the release |
| Accurate camera via a marker on the rack | Camera half only | Yes | Kept as a part: the arm's own errors remain (2–4 cm) |
| Rack movable, marker seen by both cameras | Yes, in principle | Yes | Later: the wrist camera sees the rack only when pointed at it, not at the grasp |
| **Fixed rack + taught slot + wrist-camera grasp check** | **Yes** | **Yes** | **Chosen** (direction 4) |

**Why the chosen one works.** The arm doesn't need to be accurate, only consistent: sent back to the same
readings, it lands in the same place, whatever the offsets. With the rack fixed to the arm's base, the slot is a
pose: hand-guide the jaws onto a vial standing in slot 0 once, record the readings, and tell the policy the slot is
where the arm *believes* its jaws were (`real_place.py --teach`, then `--taught`). The vial moves each time, so the grasp still needs cameras: the
front camera roughly (a few cm), then the wrist camera, which always shows the jaw tips at the same pixels, centres
the vial between them (12 demo frames checked: consistent). Everything stays state-based, so the policy can still be
fine-tuned with RL in sim.

**Taught slot in sim** (policy-slow, 100 validation scenes; same errors as session 11):

| Errors | Slot from the camera | Taught slot, xy + height | Taught slot, xy only |
|---|---|---|---|
| None | 67 % | 67 % | — |
| Joints 2°, camera 1 cm | 15 % | 0 % | 26 % |
| Joints 3°, camera 2.5 cm | 9 % | 0 % | 13 % |

Teaching the height broke the policy: in training the slot's height never varied (std 2.5 mm), so a taught height
1 cm off is far outside what it has seen (the same lesson as the marker). `--taught` now gives the taught xy and
keeps the height at the rack top, so it does not fix the release height. The rest of the gap is the grasp: next,
the wrist-camera check.

Which error costs more (taught slot, 100 scenes): joints 2° with an exact camera 37 %; exact joints with the camera
1 cm off 56 %; both 26 %; neither 67 %. Joint error is the bigger loss, and a perfect camera (e.g. a rack marker)
would lift 26 % only to ~37 %: the arm can't follow a correct position accurately. The wrist check targets that.

**Wrist-camera grasp check in sim** (taught slot + check; 100 scenes). Modelled as the vial's true position in the
true jaw frame (3 mm noise), measured whenever the jaws are within 10 cm of the vial and not yet holding it; the
policy gets the vial at "believed jaws + that offset", so vial-relative-to-jaws is right whatever the offsets.

| Errors | Camera slot | Taught slot | + check, xy only | + check, xyz |
|---|---|---|---|---|
| Joints 2°, camera 1 cm | 15 % | 26 % | 45 % | **69 %** |
| Joints 3°, camera 2.5 cm | 9 % | 13 % | 25 % | **55 %** |

With the check correcting height too, the 2° / 1 cm case is back to the no-error 67 %. Unlike the marker (which
shifted the vial in the world, out of what training saw), this keeps vial-relative-to-jaws consistent, which the
policy did see. Idealized: perfect wrist-camera geometry and detection, no occlusion. On the real arm it needs a vial
detector in the wrist image and the camera's mount pose on the jaws (one-time; the 50 demos' grasp frames show the
vial where a good grasp has it).

**Taught slot on the real arm: a 22° pitch error.** `--teach` twice (jaws around a vial in slot 0, holder on top;
the second time resting level on the rack top). Taught xy within 1 cm of the camera's slot 0 (21.9 / 22.0 fwd,
12.3 / 12.0 left vs 22.8, 11.9). But the arm believed the jaws pointed 22° down and sat 2.9 cm below the rack top,
with the jaws physically level on it. With the zero-pose offsets only (before `touch`) it is still 14°.
`mirror` in the zero pose read pan −7°, lift +4°, elbow −7°, wrist flex +12° (all should be 0), and the user saw
the sim forearm / wrist bent while the real ones were straight. So the elbow and wrist-flex offsets in
`real_cal.json` are 7–12° off: the zero pose was held a little off, and `touch` (jaws-down poses only, which can't
see pitch) moved wrist flex a further 9°. Fitting touch + the level pose together needed −22 / +32 / −30° on
lift / elbow / wrist (touch rms 1.3 → 2.0 cm): not plausible, not installed. The sim tests above assumed 2–3°
errors; a 22° tilt is beyond what the wrist check fixes (position, not angle). Fix in progress: redo `zero`
carefully, skip `touch`, check with `mirror`. The user also saw the arm base sitting a little ahead of the lightbox
edge compared with the sim: to measure (sim: pan axis 7.9 cm behind the mat's near edge).

**Two calibration layers (and why SmolVLA is unaffected).**

| Layer | File | Maps | Used by | Changed by |
|---|---|---|---|---|
| 1. LeRobot | `~/.cache/.../calibration/robots/so_follower/lab_follower.json`, leader's `lab_leader1.json` | Motor encoder counts → LeRobot degrees | Teleop, SmolVLA demos and rollout, our scripts (underneath) | `lerobot-calibrate` |
| 2. Ours | `lift/real_cal.json` | LeRobot degrees → sim angles | policy-slow, `real.py`, `real_place.py` only | `real.py zero` / `touch` |

`real.py zero` only rewrites layer 2. SmolVLA never uses layer 2, so it is unaffected. During yesterday's demos the
follower looked a little bent when the leader was held straight: a layer-1 mismatch between leader 1 and follower 1.
It is the same in all 50 demos, and SmolVLA learns the follower's own commands and readings (the leader is not used
at rollout), so the demos are fine. Don't re-run `lerobot-calibrate` on follower 1 or leader 1 while SmolVLA is in
use: new demos would carry a different mismatch from the old ones.

**`zero` redone (no `touch`).** Zero pose read [5.5, 0.9, 14.3, −0.4, −4.9] LeRobot degrees; `mirror` then read
~0 for every joint in the zero pose (pan +3°, elbow −3°). Jaws level on the rack top: pitch −7.4° (was −22°), tip
9.1 cm above the mat (rack top 7.9 cm). The remaining 7° is within what the hand-held pose can tell.

**First taught run (`20261118-154701`): missed the grasp.** Vial 23.0 fwd, −4.4 left, cap at 1°. The jaws came down a
little more than a vial's width to the vial's left; the release looked on target (seen by eye on the way). The
first attempt (`20261118-154543`) lost the servo bus ("no status packet") before moving; a reconnect fixed it.
The camera's slot 0 was 2.3 cm left of (and 2.2 cm behind) the taught slot, so the camera's positions sit ~2–3 cm
left of the arm's frame there, matching the miss. `--taught` now shifts the vial by the same offset (a one-point
camera-to-arm correction that comes free with the teach).

**Rack moved into policy-slow's range.** Two taught dry runs failed "not in slot": in the arm's frame the taped rack
sat ~3 cm forward and 1.5 cm right of the spot policy-slow trained around (±2 / ±1 cm). The real rack was where the
sim has it (camera: corner 19.3 fwd, 8.9 left); the arm's view of it was off. Slid the rack ~3 cm toward the base
and 1.5 cm left, re-taught: slot top 21.9 fwd, 10.7 left, +0.7 cm (target 21.5 / 11.0). The dry run of a vial at
17 fwd / −11 left placed.

**Second taught real run: unplugged.** The vial had been moved to 25.9 fwd / −3.6 left, a scene the dry run had not
checked (near full reach). The jaws brushed the rack while the base turned, before reaching out; the grasp came in
too high; the user unplugged at near-full extension. The log was lost (saved only at episode end). Changes: every
real run now replays its own scene in sim first and asks before driving the arm if the sim fails; a run that dies
mid-episode saves `epNNN_partial.npz`.

**Rack hit by the park swing (`20261118-160827`, `--stop-after 200`).** Preview placed; on the arm the gripper hit
the rack three times while the base turned (before reaching out), hard enough to tear the rack off its tape. In sim,
with the rack where the arm believes it, the scripted HOME ↔ PARK swing passes 1.3 cm from the rack (the policy's
200 steps stayed ≥ 3.5 cm away). Moving the rack 3 cm toward the base put it in that swing's path. Fix
(`real.swing`): big pan turns go up (shoulder lift −0.4, elbow −0.6, wrist flex −0.6 rad), across, then down;
closest approach on the route is now 7.0 cm in sim, the same as HOME itself. The sim preview checks placement, not
rack contact.

**Correction (same day).** The rack move above was based on a stale docstring ("training moved it ±2 / ±1 cm"):
policy-slow trained with the rack anywhere on the mat (turned ≤ 5°, target slot 22–31 cm from the pan axis,
`sample_place`). Both taught slots were in range (26.3 and 24.4 cm), so the two dry-run fails were ordinary policy
misses, and moving the rack only brought it into the park swing's path. No wide retrain is needed for a movable
rack. Next session: rack back further out, re-teach.

**Rack marker read by the wrist camera (auto-teach, first try).** 4.5 cm ArUco (DICT_4X4_50 id 1) taped over slot 3;
slot 0 re-taught at 24.7 fwd, 10.4 left (26.8 cm out). `real_place.py --marker-check` (limp arm, wrist camera on the
marker; slot 0 = marker centre − (6, 6) cm along the rack; wrist camera pose = the sim's `wrist_cam` at the arm's
readings). With the spec-sheet lens (102° horizontal → focal 518 px, no distortion): slot 0 1–6 cm from the teach
across 13 free-hand angles, marker 3–10 cm above the rack top. Checkerboard lens fit (`vision.py intrinsics --camera
1 --res 1280 720 --wide --out wrist_camera.json`, 9×6 inner corners, 23 mm, 20/25 views, 0.69 px): **focal 1027 px**,
strong barrel distortion (k1 −0.47). At 720p the camera uses the middle of its sensor (~64° across, not 102°).
Re-read with it (5 captures where the marker was found, `lift/wrist_captures/20261118-165239`): slot 0 within
0.7–2.6 cm of the teach, consistently ~+1.7 fwd / +1.3 left, marker 4–6 cm low. A mount-correction fit did not
generalise (held-out 1–4 cm, 20 px left): what remains is the arm's joint error, which differs per look angle.
Next: read the marker from one standard look pose above the rack, so that error repeats and cancels like the teach.
Marker detection fails when the marker is near the image edge (strong distortion) or cut off: keep it central.

## Session 13 prep · 2026-11-19

**Wrist-camera grasp check: not ready.** Two tries on the demo wrist videos (`so101_place_f1`, frames just before
each grasp). (1) Wrist image warped onto the mat plane + the front camera's vial detector: vial found in 13/20, but
its position scatters ±1.8 cm against where the jaws closed (a 3 cm thick vial a few cm from the lens is too
sensitive to the arm's height error). (2) Pixel offset of the vial from the jaws, scaled by its 3 cm width: the
demos give no tight "centred" target (centre column 480–580 px, spread ~1 cm; the moving jaw pushes the vial
against the fixed one, so people aim off-centre). The target must come from the policy's own grasps. Real runs
now record the wrist camera (`epNNN_wrist.mp4` + frame times; the episode log has `t`) as data for it.

**Marker check from a fixed look pose** (`real_place.py --marker-check --look`): the arm drives itself (raised
route) to a pose with the wrist camera aimed at the marker centre from 22 cm, ≥ 15 cm above (straight down is out of
reach over the rack). Sim: marker at pixel (677, 377), ≥ 7 cm from the rack on the way.

## Session 13 · 2026-11-19 (lab)

**Marker look check.** The look-pose solver started from the arm's current pose and once found an elbow-backwards
pose straight up (unplugged). It now always solves from HOME and refuses aim errors over 0.3 cm. The wrist camera
saw the marker only after the ArUco threshold was loosened (`adaptiveThreshWinSizeMax` 73, constant 3: the print
looks grey under the lightbox). Nine readings agreed to 1 mm / 0.2°, but sat 2.9 / 4.5 cm off the hand teach (the
ruler agreed with the teach). The height was right, so the error is a sideways turn of the view (~13°): the camera
mount or the wrist joints differ from the model. A correction saved in the look pan's frame (`--save-fix`,
`marker_fix.json`, −1.1 / −5.2 cm) held after moving the rack 5 cm: marker vs a fresh teach agreed to 1.5 cm, about
the teach's own spread (two teaches put a 5 cm ruler move at ~6 cm).

**Taught runs (policy-slow).** The "unnatural" motion is the policy's normal reach (up, out, down with the wrist
rolled ~135°); a sim replay from the same start matches it step for step. One run was stopped at step 90 by a single
150 °C reading on a cool gripper: the temperature guard now needs two readings in a row. Every grasp missed left.
In the 11:51 run the pan sat 6° short of its target for the 40 steps before closing (3 cm at the tip). I blamed the
servo P gain (LeRobot 16, factory 32) and added `--p-gain`; P 32 tracked within 1° but shook, P 24 lagged 1.4°. The
logs of every real run since October then showed the pan never more than ~0.5° short at P 16, so the gain was not the
cause: something blocked the pan in that one run (likely the jaw against the vial, or the cable). Stay at P 16.

**Camera vs arm on the same vial (`--vial-check`).** Wall camera reading vs the limp arm gripping the vial, at three
spots: arm − camera = (−0.4, −1.6), (+1.7, −2.4), (−0.8, +0.9) cm (fwd, left). The disagreement is 1–3 cm and
changes with position, so no fixed shift fixes it, and it explains much of the left misses (the arm reaches where
the camera says; the arm puts the vial further right). The wall camera itself had not moved (`vision.py live`).

**Wrist view.** The wrist camera sees the blue cap beside the jaws 40 steps before closing, so it can correct in
time. 15 hand-posed captures (`wrist_captures/20261119-120057`: centred / ±2 cm at three vial spots) were taken at a
different angle than the policy's approach; they will calibrate the camera on the jaw rather than serve as a target.

**Next:** the wrist grasp check (pause near step 95, find the blue cap, correct the vial estimate, continue).

**Wrist grasp check (`real_place.py`, on in every real run that records the wrist camera).** Once between steps 45
and 90, when the whole blue cap is in view (not cut by the image edge; the blue jaw masked by `wrist_jaw_mask.png`),
the arm holds still 0.5 s, takes the median cap pixel of 3 frames, casts a ray from the wrist camera (pose from the
joints) to 1 cm above the cap's centre height, and moves the tracker's vial so its cap lands there (xy; shifts over
5 cm ignored). Camera and jaws carry the same joint error, so the correction is in the arm's own frame.
- Sim, end to end (the real code on rendered sim wrist images; 100 validation scenes): with no errors the cap is
  measured within 0.2–0.6 cm. Joints 2° / camera 1 cm: taught slot 26 % → **44 %** with the check (ran in 96 %);
  3° / 2.5 cm: 13 % → **21 %** (ran in 86 %).
- Mount calibration from the 15 hand captures was tried and dropped: the hand shifts and grip point are too loose
  (the fit traded an 18° turn for a 29 cm grip offset; leave-one-out no better). The two cleanest centred captures
  already match the model within 5–33 px (≲ 3 mm).
- On today's recordings (moving, blurred frames) it would have shifted the vial 1.1–1.5 cm; whether the still frame
  is accurate is the next real-arm test. Vials far right (cap at the image edge) get no check.

**`touch` redone (13:10).** Before: the zero-only calibration (session 12) put the tip 2.0–4.4 cm off on the mat, the
size of the misses; after: 1.2 cm rms (corrections pan −2.4°, lift −0.2°, elbow +2.1°, wrist +8.1°). The October
policies grasped more often because `touch` had been fitted on the mat. Still missed left: at the close the arm put
its tip 1.3 cm right of the camera's vial, yet the jaws were physically left. `touch` fits jaws-down poses; the grasp
pose (wrist rolled ~160°, arm stretched) carries a different error. A world-frame calibration can't cover every pose.

**One-time grasp check replaced by a continuous jaw-relative vial input (no retraining).** The grasp check fired once
and under-corrected twice in a row (1.8 cm, then 0.9 cm, both in the right direction). Measured since:
- Wrist visibility (sim, real lens, 20 scenes): the cap is in view 71 % of approach steps in every scene; the target
  slot 0 % of the last 60 steps before release (marker 12 %). So the grasp can be jaw-relative, the place can't.
- The existing policy's inputs already carry jaw-relative information: vial − tip. Putting the wrist camera's vial
  (through the same joints as the tip) into the vial input every frame gives the policy what the jaws see.
  teach_sim with that input: 69 % / 55 % (3 mm noise), 61 % / 49 % (1 cm noise), vs 26 % / 13 % (2° / 1 cm; 3° / 2.5 cm).
  xyz matters (xy only: 45 % / 25 %), so the cap's distance is measured too.
- `cap_in_camera`: the blue cap's direction from the blob centre, its distance from the blob's width across the vial
  axis (3.4 cm cap; exact perspective by bisection). Sim renders, no errors: 1 mm mean error, 0.3 / 0.1 / 0.7 cm spread
  (x, y, depth), once the colour range included the shaded side (sim V ≥ 40; real stays V ≥ 90: at 40 a colour-balance
  shift turned the whole real frame "blue"). Half-size image, ≤ 1500 points, reused MjData: 8.4 ms per frame.
- Real wrist videos (moving): the cap sat 2.1–3.5 cm right of the wall camera's vial in all three runs with enough
  frames (spread 0.8–2.4 cm), the way every grasp missed.
- **Sim end to end** (the real code on rendered wrist frames every 2nd step, taught slot, 100 scenes): no errors 62 %;
  2° / 1 cm **55 %** (taught only 26 %); 3° / 2.5 cm **40 %** (13 %). Frames used per episode ~36–46; none in 0 / 4 / 21 %.

**SmolVLA on follower 1: 2/2 placed.** `yfshaikh/smolvla_place_f1` (continued from the follower-2 model on the 50
follower-1 demos, 20k steps, ended 2026-11-18 19:56; on the lab machine in `~/outputs/smolvla_place_f1/`, no time
stamp) uploaded and run from the laptop with `lerobot-rollout` (commands in `docs/3-foundation-model/README.md`).
- Rack realigned to the demos without a marker: `vision.py detect` on demo 0's first front frame (today's
  `camera.json`) gives the corner at 19.6 fwd / 8.8 left, 1.1°; the rack was at 19.4 / 7.6, slid to 19.4 / 8.7, 1.2°.
  The 23.5 / 8.8 noted in session 12 used an older calibration. ArUco sticker removed. Arm posed by hand near
  demo 0's start (pan −78, lift −11, elbow 28, wrist −3, roll 77).
- Dry runs (no tube, cap 2°/step): 10 s barely moved (first inference on MPS ~15 s); 30 s reached, closed, turned
  to the rack.
- Trial 1: tube ~23.1 fwd / −4.4 left, lengthwise, cap away (demo 0's spot): **placed** in slot 0, grasped mid-tube.
- Trial 2: another spot, tube angled: **placed**. The wrist roll stopped short of the tube's angle; the tube still
  fell between the jaws and the closing jaws turned it straight (lucky).
- First end-to-end place from a learned policy on follower 1, with no camera or joint calibration in the loop.
  The RL policies depend on two conversions, camera → metres (`camera.json`, 1–3 cm off by `--vial-check`) and sim
  angles → real joints (`touch`, 1.2 cm rms at best, worse in the grasp pose), and every error in them is a miss.
  SmolVLA maps pixels to this arm's own LeRobot joint numbers, learned on the same camera and arm, so those errors
  were already in every demo. The price: it breaks if the camera, rack or LeRobot calibration changes after the
  demos, and it needs real demos per arm (table in `docs/3-foundation-model/README.md`).

**Continuous wrist input on the real arm: unsafe, now opt-in (`--wrist-vial`).** Two runs (13:45, 13:48; vial only
~8 cm right of the base, close to the rack, where half the previews failed). In the second, at step 45 one wrist
frame moved the vial 4.6 cm left (toward the rack) and 3.7 cm *below the mat*; the cap then left the view, the bad
value stuck, and the arm hit the rack (unplugged). The depth from the cap's width is biased on the real camera: the
scale that would put the cap on the mat is 0.74–0.89 per run (± 0.05–0.08 within a run), i.e. 1.5–3 cm at ~18 cm.
Sim had it at 0.7 cm; the real blob is narrower (likely the darker rim falls outside the colour range). The real
videos had already shown the cap ~2 cm low; I missed it. Width-based depth isn't good enough on this camera.

**ArUco cap markers (printed at 90 %: end 18 mm ids 10–17, side strips 10.8 mm ids 20–47), afternoon 2026-11-19.**
- `--vial-look`: the arm looks down at the cap from 20 cm (pose solved from HOME), reads the markers, and replaces
  the wall camera's vial with the wrist's xy. The wall camera is still needed to know where to look.
- `--vial-mat` (vial placed by hand, measured): wall camera −0.5 / −1.2 cm when it found the right cap end;
  +1.8 / −0.4 when it took the clear end for the cap (the marker strip hides the blue; `--cap DEG` overrides).
  Wrist +1.5 / +0.5 cm in xy but **z 3.8–4.7 cm low**, likely the camera's mount tilt vs the model (~13°): height
  not used. Both cameras agree with the tape measure within ~1.5 cm, so the ~3 cm grasp misses are the arm's
  forward kinematics in the grasp pose (wrist rolled ~160°, arm stretched), not the cameras.
- Run 15:39 (`--taught --vial-look --cap 0`): stopped at step 76, tip still 6.5 cm above the vial and 3.1 cm left.
  Sim replay of the same scene: the real arm follows the sim's path 5–10 steps behind (left of it mid-curve).
- 16:45–16:47, four runs logged nothing: wall camera "no vial found". The vial lay across two tape strips; with no
  blue, the fallback picks the most elongated bright blob, and vial + tape made a cross (ratio 1.9 < 2.0).
  Keep the vial on bare mat, ≥ 2 cm from tape.

## Session 14 · 2026-11-20 · tilted wrist mount, first grasp-and-lift (dropped)

**New mount.** The fixed jaw + camera holder reprinted with the lens tilted 12° toward the jaw tips
(`lift/print/wrist_cam_mount_SO101_tilt12.stl`). The A1 mini air-printed mid-part; the top was reprinted from the cut
height and epoxied on. Hold the glued joint under suspicion if the camera angle drifts.

**Mount calibration (`--mount-cal`).** The arm looks at a marker flat on the mat from several poses; the fit gives the
real camera's pose relative to the sim's `wrist_cam` (`wrist_mount.json`). The real camera sits **upside down**
(~180°) vs the model, which is why the jaws fill the top of the image. A first fit came out 7.7 cm along the view
axis: the marker size typed in was wrong (distance scales with it). It now refuses fits > 4 cm from the gripper.

**Jaw re-seated 66° past touching.** Re-seating the moving jaw on its servo put "closed" 66° past where the jaws touch.
Fixed in software (`lift/real.py`): 0 = jaws touch, as in sim; the jaw now stops at 0.03 rad and tops out at ~0.6 rad
open (the policy asks for up to 1.75; it never got that in training either way). Re-seat by a few teeth to get the
range back.

**First grasp-and-lift, then dropped.** The "holding" check tested "near the vial" only once the close command went
below 0; by then the arm had lifted and was 6.4 cm away (limit 6), so the hold never registered and the policy kept
seeing a vial on the mat. Fixed 2026-11-21 (`test_tracker.py` replays this log): near is checked within 8 cm, a hold
means the jaw stopped at 0.10–0.40, and a jaw closed to ~0.03 means an empty grasp.

## Session 15 · 2026-11-22 · 4 placed with the taught slot, then 0/5 with no teaching

**Morning (`--taught --vial-look --wrist-vial`): 4 placed** of 9 logged attempts (`real_runs/20261122-10*`, `-11*`;
the first few predate the fixes below). Fixed during the session:
- The hold registered 16 cm from the gripper (the 2026-11-21 "near" window stayed open during a 200-step half-close).
  "Near" is now checked at the moment of the hold.
- The wrist camera put the lying vial 4.4 cm high (training: always 2.7). Its height is now fixed at the mat height.
- The wall camera picked the rack's marker as the vial: blobs within 2 cm of rack-yellow are ignored (keep the vial
  ≥ 2 cm from the rack).
- Grasp aim tuned by hand: `--tip-dz 2.0 -1.0` (two heights), `--vial-shift -2 1`. Now the real-arm defaults.

After every release the arm made a second placing motion: the episode is a fixed 840 steps and the policy keeps
acting. The run now ends 60 steps after a release (`AFTER_RELEASE`).

**Afternoon: rack look (`--rack-look`, no teaching), 0/5.** The wrist camera reads the rack marker (id 1, 4 cm, over
slot 3); the slot from it agreed with the hand teach to 0.3 / −0.8 cm. Run with the browser wizard (`wizard.py`).
Analysed offline from the joint logs and both videos:

| Run | What happened | Cause | Status |
|---|---|---|---|
| 144931 | grasped the wrong spot | wall camera took a tape strip for the vial | fixed: vial = the blob holding its cap markers, else the most vial-like blob inside the mat |
| 151027, 151308 | jaws closed beside the vial | aim ~2 cm off: `--vial-shift -2 1` was tuned with the vial on the other side of the mat; without it the aim matches the camera to ~0.7 cm | open: the arm's error changes with pose, one shift can't fit everywhere |
| 151645 | gripped, lifted, slipped out | jaw opened during the carry (below) | fix in, untested on the arm |
| 151440 | released, vial stuck to a jaw, not in the slot | likely the same loose grip | same fix |

**The jaw creeps open while holding.** Held, the real jaw reads 0.02 rad; in sim 0.10–0.17. On that unseen input the
policy opened the jaw ~0.013 rad per step, −0.17 → +0.17 by the release, in every run of the day including the
morning's successes. Fix: while holding, the policy sees the jaw reading + 0.11 (`HELD_JAW_SHIFT`). Evidence: replaying
the logged observations through the policy reproduces the logged actions exactly; with the shift the jaw action
averages ~0.

Also seen: the loose ArUco settings needed for the grey rack marker read false ids on the robot (id 37 in 9/15 frames);
only markers inside the mat count now. The rack marker has no white margin, so it is missed when cut off: reprint it
with one.

**Next session.** (1) Runs with the vial at a few spots on each side of the mat: tests the jaw fix and shows how much
the grasp correction varies. (2) Rack marker reprinted with a white margin. (3) The structural fix for (1): measure
the grasp error instead of tuning it, either a last wrist look with jaws and vial in one image, or marker shells on
the links (FidEx, `cameronosmith/FiducialExoskeletons`) so the wall camera measures the arm's real joint angles.

## Session 16 · 2026-11-23 · FidEx shells, gripper check, first placed with it

**Setup.** FidEx shells on the wrist (`4_wrist_roll`, ids 100–108, faces the robot's left) and the fixed jaw (ids
109–117, never seen by the wall camera). Wall camera re-aimed; lens calibrated at 1280×720 (`lift/wall_720.json`,
0.63 px rms; the 640×480 mode crops the 16:9 sensor, so scaling the old file was wrong).

**Gripper check (`--gripper-check`).** Before the grasp and before the release the arm stops 2.5 cm above the spot
(5 cm put the board off the top of the view). The wall camera reads the wrist board (≥ 4 markers, ≤ 2 px) and
sets new target = believed tip + (target − seen tip). Only the wrist roll lies between board and tip, so the first
four joints' errors drop out. Corrections over 4 cm (`CHECK_MAX`) are thrown out as bad readings.

**Runs (`real_runs/20261123-14*`–`16*`): 1 placed** (154433: release check 9 markers, 1.0 px, slot moved +1.4 fwd
−2.2 left). 4 not in slot, 4 cut short by servo bus errors, the rest skipped by the sim preview (rack too close) or no
vial found. Between 154433 and 160238 the wall camera turned ~15° (tip height −4 cm), so every later check was over
4 cm and rejected. FidEx touch check: vision 1.4–2.2 cm vs servos 1.0–2.4 cm, with a steady +2 cm left bias from the
camera calibration.

## Session 17 · 2026-11-25 · camera on a stand, 2/3 placed, then 0/7 after a power-cycle

**Setup.** Wall camera on a locked clamp stand (robot's left, whole mat in view), fresh corner-drag
(`lift/camera.json`). Plain blue-cap vial. Handoff for teammates: [lift_and_place/HANDOFF.md](../lift_and_place/HANDOFF.md).

**Runs with the check on, good setup: 4 of 6 placed** (Mac `20261125-173604` 2/3; Windows laptop: `180042` and `180550`
both placed, run by Yusuf; `183316` not in slot). Every check read 8–9 markers at ~1 px. Corrections steady: vial ≈ +0.5–2 fwd, slot ≈ +2–3 fwd,
sideways under 1 cm. Misses: rack corner at 12.7 cm (too close); tube swung in the jaws and hit the rack.

**Then 0 of 9** (teammate's PR #1 has the details):
- Marked vial (cap wrapped in the marker strip): 0/2, missed grasps at the cap end. Suspected: `CAP_SHIFT` was
  measured on the blue cap. Vials were also 23–26 cm out.
- After a servo bus drop in `191534` and a power-cycle: the grasp check's **sideways** correction jumped from
  −0.6…−1.0 to −2.7…−3.6 cm and stayed there; forward unchanged. The release corrections passed 4 cm and were
  thrown out, so releases ran uncorrected. Wall frames before/after, aligned on the mat: the camera moved 1.6 px,
  but the **parked arm sits a few degrees turned**. Same park command, different pointing: the base turned on the
  table, or the turntable (shoulder pan) servo horn slipped, likely when the arm dropped during the bus fault.
  The corner-drag can't see this (it measures the camera against the mat, not the robot).
- Runs with the check off missed the vial sideways.

**Teammate's triage (PR #1).** Every real attempt replayed in sim. With a fitted tip-error model (believed − true
tip ≈ 2–3 cm, growing with height; `failure_loop/fit_tip_error.py`), sim predicts 35 of 49 real outcomes (15
without). Open: real failures are mostly missed grasps; the tip-error replays mostly grasp and then miss the slot.

**Added (not yet on the arm).** Table board (`lift/table_board.png`, ids 2–5): recorded once with `vision.py table`,
then every wall frame solves the camera's pose from it. Synthetic test: 2–3 mm, also with the camera turned 10°.
Placement zones for vial and rack: `lift_and_place/placement_zones.png`.

## Offline · 2026-11-29/30 · relative observations: a place policy that sees gaps, not positions

**Idea.** The policy's inputs become gaps (tip→vial, vial→slot, tip→slot) instead of positions measured from the
base. On the arm all three points come from the wall camera (tip from the wrist board), so the camera pose's error
moves them together and cancels. `so101/place.py` `rel_obs` (31 values); `SO101_OBS=rel` switches every sim env to it
(a rel policy must be run with it set). Camera source: `real_place.seen_scene` (the vial and slot need the rack
marker's plane, not the camera pose alone; a board read on 4 markers can flip to its mirror pose, so a tip > 4 cm from
FK is dropped). `lift_and_place/test_rel_obs.py`: camera 5.4 cm off, gaps within 1.9 cm vs 4.7 cm for base positions.

**Policy.** Same script, same 5000 scenes (3624 placed), copied with rel_obs. New eval `robust_bc.py eval --cam M`:
the camera sees tip, vial, slot every frame, each off by one shared shift (std M per axis) + 5 mm of its own + 2 mm
jitter per frame. 200 validation scenes, exact / randomized arm:

| Policy | Normal eval | `--cam 0.02` (also identical at 0.01) |
|---|---|---|
| policy-slow (37 inputs) | 65 / 14 % | 0 / 0 % |
| `runs/robustbc_place_rel_s1_20261129-230236` | 66 / 15 % | 30.5 / 27 % |

The shared shift cancels fully (same score at 1 and 2 cm). What is left is each point's own error: 5 mm per point
alone takes the rel copy from 68 % to 36 % (policy-slow 75 → 2 %); 2 mm jitter alone costs it little (62 %).

**Tried and dropped: training with that noise** (per-point error + jitter added to the demos' gaps). Worse: 12.5 / 42 %
on the normal eval (two seeds). Causal confusion: with the gaps unreliable and the joints + clock clean, the copy
learned to replay the script's motion from qpos + progress (2.7x less reaction to a 5 cm vial shift). If retried:
vary the script's speed / pauses per demo so the clock stops predicting the action, and keep the noise smaller.

**Next.** The continuous check (to-do 3): measure the gaps in one frame every step, so the per-point error near
release (vial in the jaws vs the slot, both in view) is measured together instead of averaged over. With it, the
tracker, the taught slot and the stop-and-look gripper check all go.

**Continuous check, built and tested in sim (2026-11-30).** `real_place.py --continuous`: no stops; during the run
the wall camera (1280x720, its own thread: `WallTip`) reads the wrist board on every frame and the policy's tip input
is the servos' tip plus the camera's latest offset (`TipFix`: smoothed, readings > 4 cm off dropped, last offset kept
when the board is hidden). Vial and slot: the parked frame, on the rack marker's plane. Sim with the rendered camera
(`lift_and_place/test_continuous.py`, 48 scenes, randomized arm, camera pose solved from the arm, board read in
35-40 % of frames):

| Policy | Tip from the servos only | Continuous check |
|---|---|---|
| policy-slow | 6 % | 33 % |
| rel seed 1 | 4 % | 27 % |

The check is the gain; the gap inputs add nothing on top here (48 scenes: +-7 %). So the lab can try it with
policy-slow, no retraining. Sim arm with the real arm's tip error, paced at 60 Hz: the offset the camera found was
within 3 mm of the true error (-2.6 / 2.3 / -1.4 cm vs -2.4 / 2.4 / -1.3).

**Decision (2026-11-30).** Lab runs use policy-slow + `--continuous`. The gap policy (`runs/robustbc_place_rel_s1_*`,
local only) is parked for later: same score with the check, needs `SO101_OBS=rel`, never run on the arm.

## Session 18 · 2026-11-30 · board swap, continuous check on the arm, stop-and-look is the best config

**Current best config:**
`real_place.py --port /dev/tty.usbmodem5B901033001 --camera 0 --gripper-check --vial-id plain` with policy-slow
(default), the plain (unmarked) vial, a fresh corner-drag `camera.json` (the arm-solved pose,
`lift/camera_arm.json.bak`, was 1.8 cm off by ruler vs the drag's 2.4 cm: a tie, the drag is easier). The check stops
4.5 cm above the grasp / release (servos' numbers; the real tip is ~1.7 cm lower, so 2.5-3.5 cm touched the vial) with
the jaws nearly shut (`CHECK_JAW`: open jaws knocked the vial / rack). Struggles with rotated vials: grasps only seen
with the cap at -11 to -13 deg (0 = pointing away from the robot); keep the cap at 0 to -30 deg, widen later.

**Hardware.** Follower 1's Waveshare board lost its USB-C port (connector ripped off, pads not making contact); it now
runs on the Seeed board taken from follower 2, port `/dev/tty.usbmodem5B901033001`. Calibration unchanged. Order a
Waveshare Bus Servo Adapter (A) (SKU 25514). A loose connector is a plausible cause of session 17's servo bus drop
(-> arm dropped -> base / pan horn shifted -> 0/7). One run printed "servo peaks: 150 deg C": a glitched reading
(the health watch didn't stop it), watch for it.

**Continuous check on the arm (`--continuous`): 1 grasp in 5.** The board was read in 72-87 % of frames, but:
- the one that grasped placed ~2 cm left of the hole; the stop-and-look check later measured the slot -2.0 cm left;
- per-run grasp geometry (jaws vs believed vial) was the same in hits and misses: the camera's vial / tip were off by
  1-2 cm, not the policy's aim; still frames are sharper and have no frame-to-joint timing error;
- using only still frames (arm < 0.5 deg in 0.1 s; `WallTip.STILL`) read 156/156 frames, but the correction then
  jumps mid-approach and policy-slow circled above the vial. It was never trained with a tip estimate that changes
  during an episode: continuous needs a re-copied policy (demos with the estimate nudged mid-run).
- Tried and stashed (`git stash`): rack marker found at 720p (detector tuned for 640) and the marker plane for the
  vial / slot; the plane raised the lying vial from 2.7 to 3.3-3.5 cm and policy-slow closed early, too high.

**Stop-and-look (`--gripper-check`): placed** (8 wrist markers at 0.8-1.2 px; vial moved +0.9 fwd / -1.1 left, slot
+2.1 / -2.0, tip height -1.7 mat / -1.0 rack).

**Later the same day.** Base board (2x2 ids 2-5, printed at 25 mm squares) taped flat beside the robot's base on its
foam, recorded right after a fresh corner-drag (`vision.py table --camera 0 --size 2.5`: all 4 markers, centre -2.4
fwd 13.0 left, height -2.1 cm vs the mat top, ~1 cm off: the drag's error, baked in). Runs now take the camera pose
from it. First run with it placed (8 wrist markers at 1.0 px at the 4.5 cm stops; vial +1.2 / -0.5, slot +2.3 /
-1.1, tip height -2.0 / -1.8 cm). Fixed `vision.py table` (used `cam` before setting it). Replacement Waveshare
board ordered. **The continuous check is parked** (low on time): stop-and-look is the config for the demo.

**Failure demo recorded** (`real_runs/20261130-130128`): cap at 84 deg (placed at ~90, the robot's left), vial 20.6
fwd / -6.0 left, rack 16.3 / 5.7. Policy-slow missed the grasp; both checks read; the sim preview placed it (triage:
"sim gap"). In sim, policy-slow is weakest with the cap toward the robot's left (43-59 % for 0 to +135 deg vs
67-81 % elsewhere).

## Offline · 2026-11-30 night · failure loop on the sideways failure

`failure_loop/loop.py real_runs/20261130-130128 --all-failures` (`runs/loop_sideways90.log`): 929 of 1500 extra
script demos around the failure kept (4553 total), 3 copies, scored on 400 random scenes / 200 failure variations:

| Policy | Random | Failure variations |
|---|---|---|
| policy-slow (current) | 66.0 % | 43.5 % |
| copy 0 `runs/robustbc_loop_20261130-224939-1fail_s0_20261130-225407` | 67.0 % | 47.0 % |
| **copy 1 (best)** `runs/robustbc_loop_20261130-224939-1fail_s1_20261130-231426` | 63.2 % | **57.0 %** |
| copy 2 `runs/robustbc_loop_20261130-224939-1fail_s2_20261130-233321` | 59.8 % | 57.5 % |

Training data: `demos/loop_20261130-224939-1fail.npz` (policy-slow's demos + the 929 failure variations). Not
installed: policy-slow is still the default; run a copy with `--policy <folder>`.

## Session 19 · 2026-12-01 · the retrained policy on the failure scene: grasped, missed the place

Same scene as the failure demo (vial 19.8 / -5.8, cap 84 deg, rack 16.0 / 6.2), copy 1, `--gripper-check`
(`real_runs/20261201-102304`). **Grasped** (policy-slow missed it), but barely and at an angle; **not in slot**.
- Only the grasp check ran (vial +1.4 fwd / -0.9 left, tip height -1.7 cm). **The release check never ran**: copy 1
  lets go ~20 cm up (servos' numbers; policy-slow ~13.6 cm) and hovers there, so `hover_poses` found no pose 2.5 cm
  above the release and the slot got no correction. The day before, the same scene's release check measured the slot
  +2.7 fwd / -1.9 left: about the size of today's miss.
- Fix: `hover_poses` falls back to the release pose itself when it's already high (`RELEASE_HIGH = 0.15`); both
  runs' previews now give a release stop. Not yet on the arm.
- The tilted grip is a sim-to-real gap (sim grasps cleanly): more demos around this scene won't show it to the policy.

**Copy 1 on the failure scene, overall: 1 grasp in 2** (`105231`: missed grasp, both checks read, vial +1.5 / -0.8;
`104141`: cap 87 deg, preview failed, skipped). Policy-slow: 0 in 1. Each sim preview said "placed": a sim gap, so no
further retraining on this scene. Not retrained since.

**Afternoon: gripper hardware changed, runs not comparable.** To record SmolVLA demos with a standard wrist-camera
mount, the gripper was rebuilt:
- The standard (blue) mount blocked the wrist roll at ~82 deg (a bump hits the wrist bracket); policy-slow asked for
  102 deg and the servo guard stopped the run (wrist_roll 2.24 A, `141019`).
- Back on the tilted mount, the jaws sat 90 deg off the wrist board (`142851` check photo vs 11-30's).
- Then the blue standard fixed jaw (with the camera mount); the wrist ArUco board is the same one in the same spot as
  with the black jaw (which had no board of its own). Policy-slow (`144532` missed grasp, `144715` not in slot,
  placed too far forward): the check's corrections jumped (grasp -3.8 to -4.1 cm sideways vs -0.2 to -1.4; slot
  +2.5 / -3.6 vs +2.1 / -2.0). The check finds the tip from the board through a fixed board-to-tip offset, so the
  jaw tip now sits somewhere else relative to the board: in the check photos the board is right above the jaws on
  11-30 (`124447`) but beside the gripper motor today (`144715`), i.e. the gripper went back on the wrist-roll horn
  at a different angle (or the blue jaw's tip differs). Policy-slow and `--gripper-check` need the 11-30 jaw-to-board
  relation, or a re-measured offset.
- `lift/ghost.py`: live front camera blended over a saved reference frame (`save`, then align to < 2 px) to put the
  camera back after moving it.

Policy-slow later in the afternoon (re-seating the gripper didn't restore the 11-30 relation): `150743`, `151450`,
`153337` not in slot, `152807` crashed; **0 placed in ~6 attempts** today on the changed gripper. The last run's
corrections were back near normal (grasp -0.9 left, slot +2.9 / -1.5) but it still missed. Decision: leave the
hardware as it is (the VLA demos below depend on it) and fix policy-slow in software: re-measure the board-to-tip
offset for this gripper.

**SmolVLA re-recorded: `yfshaikh/so101_place_v2`, 30 demos** (leader 2 `lab_leader` + follower 1 `lab_follower`,
front camera index 0 + wrist camera on the blue standard jaw, 640x480 at 30 fps; task "Pick up the tube and place
it upright in the rack"). The front camera is far from where the earlier 50 (`so101_place_f1`) were recorded, so
those are dropped. Recorded as `so101_place_v2_20261201_155947` (31 episodes; earlier attempts in 3 other folders
had issues); the last episode (30) was recorded while cancelling and is dropped
(`lerobot-edit-dataset ... delete_episodes [30]`) -> 30 episodes (~20 s each; a few hit the 25 s cap). Front-camera reference for putting it back: `lift/ghost_ref.png`
(`lift/ghost.py`). Teammate guide for more demos on this rig: `smolvla/RECORDING.md`. **Freeze the rig** (gripper,
wrist camera, front camera, rack zone) until this model is trained and tested.

## Lab · 2026-12-02 · Hammad, Windows laptop: policy-slow with the gripper check, 1/7 placed

Windows lab laptop: arm on `COM10`, cameras 0 = wall C920 (on a stand), 1 = laptop webcam, 2 = wrist (pass `--wrist 2`;
the default 1 recorded the webcam, so no wrist videos today). Blue jaw, rack taped down. Policy-slow,
`--gripper-check` (runs `20261202-134730`, `-135451`, `-141758`, `-142038`, `-142403`; relabelled `trials_v2.csv`).
- 7 completed attempts: **1 placed** (cap 0.8 cm from the slot, the camera agreed), 1 missed grasp, 2 not in slot,
  2 dropped, 1 stopped by cutting power (`142403` ep4: the open moving jaw caught the rack; policy-slow opens its jaws
  at step 5, 12 cm up). The wall camera's verdict matched the operator's label on every attempt.
- The grasp check's correction was steady at about +1 fwd / **-2.9 left** cm. *Later (session 20): these checks still
  used the old black jaw's tip, so that -2.9 is mostly the jaw, not the servos. Don't compare 12-02 with 12-03 on.*
- What worked: vial ~20-21 cm out, ~1 cm right of centre, cap pointing away, a few cm from the rack.
- Fix: a crashed or guard-stopped attempt now saves its wall / wrist videos (they were written only at a normal end,
  so the `142403` ep4 crash has none). Videos stay local, not in git.

## Offline · 2026-12-02 · round 2 of the failure loop (A/B/C with a 50 % mixture)

`run_abc.ps1 -Mix 0.5` on the laptop GPU (RTX 5080, ~21 min per copy): A uniform, B 125 sim failures, C 20 real
failures (55 logged attempts, 12-02 included). All 7 policies on the same sim scenes (`failure_loop/compare.py`,
`failure_loop/results/compare_20261202-*.json`, graphs in `failure_loop/results/figs/`, PR #4):

| Scene set | policy-slow | A | B | **C** |
|---|---|---|---|---|
| Random held-out (400) | 69.8 | 71.2 | 70.5 | 68.8 |
| Real failures C learned from (200 variations) | 53.0 | 52.0 | 51.5 | **85.5** |
| All real failures (200) | 59.0 | 57.0 | 61.5 | **76.5** |
| Random + tip error (200) | 17.5 | 15.5 | 24.0 | 22.0 |

Over rounds on C's failures: C 53 -> 70.5 -> 85.5 %, B 53 -> 66 -> 51.5, A flat. The mixture fixed round 1's loss on
random scenes (C 61.5 -> 68.8). Copy for the arm: `policy-C-r2/`; held-out real test list `scenes/eval_s2.csv`
(15 scenes x policy-slow / policy-C-r2, shuffled). **Not yet run on the arm** (run it under the 12-03 jaw tip).

## Offline · 2026-12-02/03 night · training with the tip error (`failure_loop/tip_train.py`): no gain

Question: does a copy trained on an arm with a tip error, told what the gripper check would tell it, do better under
that error? `TipCheckEnv`: real-arm view, a random tip error per episode around `tip_error.json` (offset +-1.5 cm,
slope x0.6-1.4, 20 % none), vial / slot / tip height corrected as `check_episode` does (3 mm check noise). Copy **T** =
policy-slow's demos + 3000 such scenes (2127 kept); control **T0** = the same 3000 scenes with no tip error. All
through `run_place` on `PlaceSimArm` at speed 1.0, 200 test scenes each, % placed (+-5-7):

| Policy | Exact arm | Tip error, no check | Tip error + check | 12-02 error + check |
|---|---|---|---|---|
| policy-slow | 65.0 | 22.5 | 25.5 | 22.0 |
| A round 2 | 69.5 | 16.5 | 15.5 | 17.0 |
| C round 2 | 70.0 | 24.5 | 31.0 | 30.5 |
| T0 (control) | **70.5** | **31.0** | **36.5** | **31.5** |
| T (tip error) | 62.5 | 14.0 | 32.0 | **31.5** |

- **T doesn't beat T0**: the error left after a hover check (it changes ~2 cm between the 8.5 cm check and the mat in
  the fitted model) is invisible to the policy, so randomizing it only adds noise. Same as the 11-15 attempt.
- T0 (extra demos in the real-arm view) is ahead everywhere, one seed: a hint, not a result.
- "12-02 error" was built from the 12-02 check reading, which used the old jaw tip (session 20): treat that column
  as a larger sideways error, not the real arm. The fitted model itself is from 7 touches before the jaw change.
- `PlaceSimArm._belief_offset` diverged under the larger sideways error (53 cm off, every policy 0 %): same bug Yusuf
  found for policy-cont. Fixed in place: if the 3 plain steps end > 2 mm off, damped steps from the last dq and from
  zero, keeping the closest; where the plain steps converge nothing changes (tip_test rows unchanged).
- Copies `runs/robustbc_tiptrain_*`, results `runs/tip_eval_20261202-235147.json` / `-235907.json` (not in git).
- Next lever is what the policy sees near the vial (wrist-camera vial `--wrist-vial`, live check `--continuous` /
  policy-cont), not more sim training on the error.

## Plan · 2026-12-03 · lab day (time unknown: timeboxed, most important first)

**Before leaving (Mac, 5 min):**
- `origin/main` is merged into `robot-board` but **not committed** (Hammad's camera fixes, round 2). Say "commit" or
  run `git commit` yourself, else the lab machine won't have them if it pulls.
- Overnight result: `tail lift_and_place/runs/cont_overnight.log`. The last lines are the sim eval, four rows:
  policy-slow / policy-cont x (no check, live fix), measured tip error, 100 scenes. **Gate for testing policy-cont on
  the arm: its "live fix" row beats policy-slow's "live fix" row by >= 10 points.** Else skip it.
- Push-T needs printed things (see 4). Print them before you go if you can.

**Order (updated 2026-12-03 morning).** Vial work first, because Push-T moves the wall camera (after that the vial
setup is gone). Start the Push-T GPU fine-tune (1) on arrival if a GPU is free, so it's ready later.

| # | What | Time | Skip if |
|---|------|------|---------|
| A | Hammad's fixes: policy-slow, `--gripper-check`, 5+ attempts (section 2) | 40 min | never: the baseline |
| B | YOLO vial: same command + `--yolo`, 3-5 attempts | 25 min | `yolo/check.log` says it isn't better than colour |
| C | policy-cont, `--continuous`, 3 attempts (section 3) | 20 min | A or B ran long |
| D | Evaluate: label every attempt in trials.csv, commit the real_runs logs, note what failed | 10 min | never |
| E | Push-T (section 4) | 2-2.5 h | never: the presentation task |
| F | SmolVLA | 30 min+ | anything above ran long |

Pause the background training jobs while the arm runs: `pkill -STOP -f "robust_bc.py|yolo_vial.py"`
(`pkill -CONT ...` to resume).
**YOLO (B):** `uv run --no-sync python real_place.py --port /dev/tty.usbmodem5B901033001 --camera 0 --gripper-check --intrinsics wall_720.json --yolo --episodes 5`.
Check the `ep*_vial_map.jpg` it saves: the vial outline should sit on the vial.

**1. Push-T fine-tune (lab GPU).** In Hammad's repo (github.com/Hammadomar1/Sim2Real2Sim), folder `s2r2s/`. First the robot
model (not in git; his `scripts/setup.ps1` fetches it, Windows only). On Linux, from `Sim2Real2Sim/`:
`git clone --filter=blob:none --no-checkout https://github.com/google-deepmind/mujoco_menagerie.git assets/menagerie`,
`git -C assets/menagerie sparse-checkout set robotstudio_so101`, `git -C assets/menagerie checkout 4d038b3feae26ec82b46a4d586379114012a8ac7`.
```
uv sync
uv run python -m s2r2s.train --run tee_flat_v1 --init runs/tee_v1/best.pt --no-curriculum --minutes 30 --set scene.lightbox=false rand.joint_offset_deg=1.0 rand.backlash_deg=1,1,1,1 rand.table_friction=0.2,0.9 rand.obs_latency_steps=0,3
```
His lightbox recipe (`LIGHTBOX.md`) with `scene.lightbox=false`: the flat table plus +-1 deg calibration, backlash,
friction, camera delay. Result: `runs/tee_flat_v1/best.pt`. Lab machine is Linux: `/` slashes, and `uv run` (plain `python` is the system 3.9).

**2. Hammad's fixes (merged: IPPE mirror-pose fix, auto-exposure wait, vial beside the rack, `--retry`).**
```
cd lift_and_place
uv run python real_place.py --port /dev/tty.usbmodem5B901033001 --camera 0 --gripper-check --intrinsics wall_720.json --episodes 5
```
Optional: set the vial/rack from his held-out list so attempts count for his comparison:
`uv run python failure_loop/scene_list.py show scenes/eval_s2.csv eval-01 --camera 0`, then add `--scene-id eval-01`.
Watch for: does the check read the board (8+ markers, ~1 px), is the correction steady (12-02 was -2.9 cm left every
time: if it's still there, that's calibration, tell Hammad), grasp, place. Commit the real_runs logs after.

**3. policy-cont (only if the sim gate passed).**
```
uv run python real_place.py --port /dev/tty.usbmodem5B901033001 --camera 0 --continuous --policy policy-cont --intrinsics wall_720.json --episodes 3
```
Needs the saved camera pose (`--camera-from-arm` once, if the camera moved since). Good = it doesn't circle, it
grasps. If it works, tell Hammad (the recipe, `cont_bc.py`, works for any policy). If not, drop it.

**4. Push-T (Hammad's `s2r2s/HARDWARE.md`, the real list is longer than "move the camera").**
- Need: the pusher rod (30 mm, dia 12 mm, else set `pusher_tip_z` / `pusher_radius` in `s2r2s/scene.py`), the T
  printed in a saturated matte colour (blue; no yellow/orange/black/white), his calibration prints
  (`python -m s2r2s.hardware.camera_calibrate boards`: ChArUco board + 8 mat markers, print at 100 %).
- Steps, with time:
  1. LeRobot calibration under his id `s2r2s_follower` (or copy our follower's calibration file to that name): 5 min.
  2. Joint map. Our `real_cal.json` converts to `sign [1,1,1,1,1]`, `offset_deg [7.93, 1.11, 12.28, -8.45, -4.88]`
     (`offset_deg = -degrees(offset)`), *if* both models share Menagerie's zeros. But our calibration leaves 2-4 cm
     of tip error near the mat, the thing that hurts the vial. Push-T needs ~1 deg. **His 9-point touch tool is one
     command with a pass/fail (RMS < 2 mm), ~15 min. Do it.** `python -m s2r2s.hardware.calibrate --robot so101 --port <port> --verify --no-fit-rod`
  3. Camera at the back wall (he measured no loss from there, side wall 69 %), ~25 cm up, whole mat in view:
     `camera_calibrate settings`, `intrinsics` (25 board views), `extrinsics` (the 8 markers on the mat; from the back
     wall it sees 3-7), `colours`, `check --expect ...` (pass: <= 2 mm / 2 deg): 40 min.
  4. `python -m s2r2s.hardware.safety --robot so101 --port <port> --map calibration/joint_map.json --wiggle`: 5 min.
  5. Runner with `tee_flat_v1` (or `tee_v1`), 10 trials, log each: 30-45 min.
- Ask Hammad to be on call for this one: it's his stack.

**5. SmolVLA** (`yfshaikh/so101_place_v2`, trained on the lab machine): only with time left, same held-out scenes.

**policy-cont result (2026-12-03, rerun after a sim-arm fix): borderline, optional on the arm.** `cont_bc.py`, 8000
scenes -> 2998 demos, copied on the CPU in 35 min. Bug found on the way: `PlaceSimArm._belief_offset` (warm-started
Gauss-Newton) can jump to a far solution in fast moves (pan 0.5 / elbow -0.7 rad off for a 3 cm error; the
self-collision guard then refuses moves). `cont_bc.Arm` re-solves from zero each step. `failure_loop/compare.py`'s
tip-error rows use the unfixed one: tell Hammad. Sim, fitted tip error, 100 scenes each:

| Policy | No check | Live fix (`--continuous`) | Stop-and-look (`--gripper-check`) |
|---|---|---|---|
| policy-slow | 12 % | 16 % | 13 % |
| policy-cont | 7 % | 26 % | 19 % |

policy-cont + live fix is +10 over policy-slow + live fix (the gate, just). But the fitted error model (7 touch
readings) puts ~2 cm of change between the 4.5 cm hover and the mat, so no hover-based check can work in it; the real
arm placed 9/18 with stop-and-look. Other error models, policy-slow, 60 scenes: perfect arm 72 % (55 % with the
check: one noisy reading per stop), constant 3 cm offset 0 % -> 28 % with the check. So the tip-error sim rows (ours
and compare.py's) are likely pessimistic. Real stop-and-look attempts are worth more than any of these numbers.

**YOLO vial detector (`yolo_vial.py`):** 144 hand-labelled wall frames (cap middle + bottom end), training on the Mac;
`check` compares it with the colour detector on 24 held-out frames (`yolo/check.log`). Use on the arm with `--yolo`
(`uv run --no-sync`), only if `check` says it beats the colour detector.

## Session 20 · 2026-12-03 · lab day (paused)

**For Hammad: what changed today (summary).**
- **The gripper check was still using the old black jaw's tip.** Since the blue jaw went on (12-01), `seen_tip` found
  the tip from the wrist board through the model's tip, because `lift/gripper_tip.json` was never saved
  (`tip_board/readings.json` had 1 reading; `fit` needs 2+). So 12-02's runs (steady ~-2.9 cm corrections, 1/7) had it
  too. Today: measured with `tip_board.py` and saved, one tip for jaws down (the grasp check) and one for jaws turned
  (the release check: 1.2 cm apart along the jaw). `seen_tip` picks by the jaw direction.
- **Unchanged:** both policies, `real_cal.json` (servos), camera files (`camera.json`, `wall_720.json`, table board),
  scene lists, `failure_loop/`. The only new saved calibration is `lift/gripper_tip.json`.
- `tip_board/readings.json`: the 12-02 reading was dropped (1.7 cm off today's, other session);
  `readings_with_1202.json` keeps it.
- **Opt-in only** (off unless passed): `--yolo` (YOLO vial; colour's centre sits 1-2 cm toward the cap),
  `--check-dz-offset`, `--slot-shift` (workarounds tried before the tip was measured; not needed now),
  `camera_eval.py`, `policy-cont`.
- **Your 12-02 runs used the old tip, so they don't compare with runs from today on.** For the eval_s2 head-to-head,
  run policy-slow and policy-C-r2 under today's setup:
  `real_place.py --port <port> --camera 0 --gripper-check --intrinsics wall_720.json [--yolo] --policy policy-C-r2 --scene-id eval-XX`.
  Same `--yolo` choice for both policies.

**Camera check, offline (`lift_and_place/camera_eval.py`, run on each run's saved wall frame).** Rack: the yellow
outline's slot vs the rack marker's centre, same pixel-to-rack-top mapping: **2-4 mm on all six 12-01 frames.** The
rack is found well. (The marker sits over a different slot from the one `RACK_MARKER`'s comment says: the slot under it
is 6 cm from slot 3. Harmless: nothing uses it for the slot.) Vial: colour vs YOLO centres differ by 12-34 mm, mostly
forward (a steady ~15 mm on the 12-01 frames). One of them is biased; neither is the truth, so this needs a reference
(placement template, see below) before deciding.

**Push-T fine-tune done** (`tee_flat_v1`, 30 min, 99.5 M samples, lab machine `~/Documents/Sim2Real2Sim/s2r2s/runs/tee_flat_v1/best.pt`):
flat table with +-1 deg calibration, backlash, friction, camera delay. Eval, 512 fixed scenes: **98.6 % success**, 1.0 mm / 1.3 deg
mean (p90 2.2 mm / 4.0 deg), 1.0 % failures, 4.6 s to goal. (tee_v1 without the errors: 96.6 %, 79.8 % with backlash.)

**Push-T setup on the Mac (in progress).** Hammad's repo at `~/Desktop/Projects/so101/Sim2Real2Sim` + pinned Menagerie.
His `uv sync` can't install on macOS (torch pinned to the CUDA 12.8 index: Linux/Windows wheels only), so his code runs
from our venv: `env PYTHONPATH=. ../../so101-rl/.venv/bin/python` in `s2r2s/`. **His arm model and ours are identical**
(gripper pose matches to 0.0 mm / 0.0 deg at 5 poses), so our `real_cal.json` converts exactly:
`calibration/joint_map.json` = sign [1,1,1,1,1], offset_deg [7.93, 1.11, 12.28, -8.45, -4.88] (`-degrees(offset)`).
LeRobot calibration copied to id `s2r2s_follower`. Offline safety self-test 10/10. His tools fail with the arm when run
as `python -m s2r2s.hardware.safety` ("SO101Robot needs a SafetyGuard": the module loads twice, as `__main__` and as
`safety`, so isinstance fails); run as `python -c "from s2r2s.hardware.safety import main; main()" <args>`.
Concern: our servo calibration's tip error is 0.7-2.1 cm (today's tip_board readings); Push-T wants ~1 deg.

**Paused here (2026-12-03, midday). Where things stand / next:**
- Vial: grasp fixed (blue-jaw tip measured). Release: per-orientation tip in place; replay says the check now corrects
  +2.4 fwd instead of +3.4, ~0.8 cm still to go. **Next: one test run with the new tips** (command above, `--yolo`, no
  offsets); if it lands ~1 cm forward, 2-3 tip_board readings with the jaws as horizontal as possible, refit, replay.
- Push-T: Mac setup done up to the safety test with the arm (`python -c "from s2r2s.hardware.safety import main;
  main()" --robot so101 --port <port> --map calibration/joint_map.json --wiggle`; not run yet). Then: decide on
  the joint map (converted ours, or refit offsets from the 8 tip_board readings + 2-3 at mat height: our tip error is
  1.5 cm rms), move the camera to the back, his `camera_calibrate settings / intrinsics / extrinsics / colours /
  check`, then the runner with `tee_flat_v1` (download from `yfshaikh/push-t-tee-flat-v1` if the upload ran).
- policy-cont: skipped today (see above). SmolVLA: model saved on the lab machine, untested.

**Runs.** (filled in as they happen)
- `20261203-103039` ep0: skipped, sim preview failed (missed grasp in sim). Vial 23.9 fwd / -4.6 left = ~24 cm from
  the pan axis, near policy-slow's 26 cm edge: move vials to ~18-20 cm fwd. Camera: rack found (no rack marker today),
  vial found, cap direction right; colour centre 22 mm toward the cap vs YOLO. The colour mask misses the clear conical
  tip (`CAP_SHIFT` = 12 mm was measured in sim, where the tip renders grey), so the colour centre is likely ~1-2 cm
  toward the cap on the real vial. Along the vial, so the grasp tolerates it best.
- `20261203-105218` ep0: "no vial found" at runtime, yet the saved frame detects fine (colour 677 cap px, YOLO, 40/40
  with added noise, rack 2 mm from its marker). Not reproduced; ep1 same scene found it.
- `20261203-105218` ep1 (policy-slow, `--gripper-check`, vial ~20 fwd / -3 left, cap away): **missed grasp.** The
  video: the moving jaw came down at the cap end and pushed the vial ~3 cm toward the robot, then closed beyond it.
  Grip target = vial centre + 3.5 cm toward the cap; the colour centre was 11 mm further toward the cap than YOLO's,
  so the jaws aimed ~4.6 cm out, at the wider cap. Same bias as above: next runs with `--yolo`.
  (The wrist video shows the laptop's own webcam: the wrist camera index is wrong today.)
- `20261203-110401` ep0 (`--yolo --gripper-check`, vial 17.0 fwd / -1.4 left, cap -1 deg, preview placed): **missed
  grasp.** Checks: 9 wrist markers at 0.9-1.0 px; vial moved +1.4 fwd / -0.6 left, tip -2.6 cm (camera - servos);
  slot +2.9 fwd / -0.6 left, tip -2.2. (An earlier note here blamed a -3 cm sideways check error: wrong, it read the
  tracker's logged vial, not the check. Also: the wall video spans the checks and the swing back, so policy steps
  can't be mapped to video frames by proportion; the 105218 frame reading above may be off too.)
- **Both misses (105218 ep1 colour, 110401 ep0 YOLO), as seen by Yusuf: aim good (slightly toward the cap, centred
  across), jaws closed too high.** The check's tip height (-2.6 / -2.2 cm) is larger than the touch measurement on 11-30
  (~-1.7), and height is the camera's weakest axis from the side. New flag `--check-dz-offset CM` (+ = lower), applied
  only to checks that read the board. Trying +1.0.
- **Root cause: the check still used the old black jaw's tip.** Hammad's `lift/tip_board.py` (merged) measures the
  blue jaw's tip, but `gripper_tip.json` was never saved (1 reading). Today: spots from the table board, readings at the
  rack marker's 4 corners (9 wrist markers, 1.0-1.3 px; spots 1-2 hung / board not visible). The old 12-02 reading
  disagreed by 1.7 cm (other session) and was dropped (`tip_board/readings_with_1202.json` keeps it). Fit, 4 readings:
  tip - spot rms servos 1.5 cm, board + old tip 1.5 cm (always ~0.6 cm low, ~1 cm left), **board + fitted tip 0.5 cm**.
  New tip 1.4 cm from the model's (-1.1, -0.7, +0.4 cm in the gripper frame), saved to `lift/gripper_tip.json`.
  Caveat: all four spots are at one height and within 4 cm; a low spot would pin the fit better.
- `20261203-111825` ep0 (`--yolo --gripper-check`, new jaw tip): **grasped correctly**, then missed the hole on the
  place: **the vial came down upright but ~3 cm too far forward** of slot 0 (over the gap toward the far holes; photos
  from Yusuf, no tilt). Checks: grasp +1.0 fwd / +0.1 left, tip -1.7 cm (was -2.6 with the old tip; matches 11-30's
  touch ~-1.7); release slot **+3.4 fwd** / 0.0 left, tip -1.0. So the release check's forward correction overshot.
  Likely: the tip fit's readings all had the jaws pointing down; at the release the gripper is turned (vial upright),
  so the fit's leftover error lands forward there. Proper fix: tip_board readings with the gripper turned as at the
  release. Workaround: `--slot-shift FWD LEFT` (cm after the release check): `--slot-shift -3 0`.
- **Root cause of the release overshoot (measured, no offsets):** the release check sees the tip with the gripper
  turned (jaws horizontal), the tip was fitted with the jaws down. 4 more tip_board readings with the gripper turned
  (spots 5-8): each orientation fits itself to 0.4-0.5 cm, but the two tips differ by 1.2 cm along the jaw and 0.9 cm
  across (one tip for both: 0.9 cm rms). `gripper_tip.json` now holds both (`tip_in_gripper` jaws down, `tip_turned`);
  `real_place.seen_tip` picks by the jaw direction (down if its z < -0.7). Replaying 111825's release check on its saved
  photo: +3.4 fwd with the down tip (= what the run did), **+2.4 with the turned tip**. The turned readings' own servo
  error is ~+1.6 fwd, so ~0.8 cm remains: those readings had the jaws ~17 deg below horizontal (z -0.3), the release
  check is horizontal (z 0.0). Next: 2-3 readings with the jaws as horizontal as possible, refit, replay.
  Rack detection itself is fine: yellow slot vs rack marker 2-4 mm on today's frames. Vial: going with YOLO (colour's
  centre sits 1-2 cm toward the cap: its mask misses the clear tip).
- **policy-cont (`--continuous`) not tested today (decision).** Stop-and-look with policy-slow is the config being
  fixed and is what the presentation needs; Push-T is still untouched (2+ h). policy-cont's sim gain was borderline
  (26 vs 16 %, under a tip-error model now known to be off). It wouldn't fix today's problem: `--continuous` reads the
  tip from the same wrist board (`seen_tip`, so it inherits the per-orientation tip fix), and the board blurs in motion
  (reads only on near-still frames: 1 grasp in 5 before). What it would add: no stops, correction at every height, and
  the report's contribution story. Try it (3 attempts, ~15 min) after Push-T or on another lab day.

## Offline · 2026-12-03 · compare.py with the gripper check (Yusuf's request)

`compare.py` now has `tip_test_check` / `tip_real_check`: an exact-arm sim preview gives the two hover poses, the
tip-error arm stops there, seen = true tip + N(0, 0.5 cm), believed = `Kin(arm.read())`, `real_place.corrected()`
moves the vial / slot and sets the tip heights (`sim_check`). Same scenes with and without it, % placed
(`runs/compare_20261203-150914.json`; `--sets` picks columns):

| Policy | Random + tip error | **+ check** | Logged real scenes (79) + tip error | **+ check** |
|---|---|---|---|---|
| policy-slow | 15.5 | 17.5 | 21.5 | **49.4** |
| A round 2 | 14.0 | 17.5 | 8.9 | 24.1 |
| B round 2 | 26.0 | 28.5 | 22.8 | **54.4** |
| C round 2 (`policy-C-r2`) | 23.0 | 29.0 | 20.3 | **55.7** |

- On the scenes we actually set up on the arm, the check more than doubles placement (~20 -> ~50 %, +-11): it closes
  much of the gap there. On random scenes (more of them far out or near the rack) it adds only 2-6 points: the
  fitted model's error left below the 4.5 cm stop is what remains.
- The real arm with the check: 9/18 (session 18), and today's first policy-C-r2 attempt placed (below). The sim's
  ~50 % on logged scenes is now in the same range.

## Lab · 2026-12-03 afternoon · Hammad, Windows laptop: round-3 collection with policy-C-r2

Rig as Yusuf left it (blue jaw, `lift/gripper_tip.json`, wall camera unmoved, rack taped at 19.2 fwd / 7.0 left, 1-2
deg). **New collect list `scenes/collect_s3.csv`** (ids `c3-01`..`c3-25`, seed 3): `collect_s1`'s rack positions are
from before the rack was taped (collect-01's was 2.5 cm off, its vial too close to the real rack), so this one fixes the rack
at its taped spot (`--rack-box 19.1 19.3 6.9 7.1 --rack-deg 1.5 1.5`); the overlay's rack outline then sat on the real
rack within ~0.5 cm. **The wrist camera is not connected** (Windows sees only the C920 and the laptop webcam): runs use
`--wrist -1`; wall videos only. No `--yolo` (ultralytics not installed on this laptop): colour detector.
Command: `real_place.py --port COM10 --camera 0 --wrist -1 --gripper-check --intrinsics wall_720.json --vial-id plain
--retry --policy policy-C-r2 --episodes 1 --scene-id c3-NN`.
- `20261203-124339` c3-01 (vial 19.0 / -7.4, cap -9): **placed**, first try, cap 1.0 cm from the slot. Grasp check
  +0.6 fwd / +0.3 left, tip -1.7 cm (8 markers, 0.9 px); release check slot +2.2 fwd / -0.7 left, tip -0.2. A servo
  peaked at 75 deg C (limit 60, cut-out 70): ~3 min cool-down between attempts.
- `20261203-151834` c3-02 (vial 20.5 / -7.9, cap -6): **placed**, first try, cap 0.6 cm from the slot. No grasp check
  (the preview had no pose above its grasp to stop at: camera vial alone); release check slot +2.4 fwd / -0.4 left,
  tip -0.4. Servo peak 33 deg C (so c3-01's 75 was likely a bad reading).
- `20261203-152238` c3-03 (vial 21.3 / -4.5, cap 0): **not in slot**: grasped, let go a little off the slot, the vial
  ended lying (camera: cap 15.9 cm from the slot). Checks as on the placed runs (grasp +0.4 / -0.2, tip -1.8; slot +2.3
  / -0.4, tip -0.4); sim preview placed. Servo peak 59 deg C: cool 3-4 min before the next.
- `20261203-152630` c3-04 (camera: vial 23.7 / -8.0, cap -44; the list asked 21.2 / -7.1, cap -30): **placed**, first
  try, cap 0.4 cm from the slot. No grasp check (no preview pose above the grasp); slot +2.3 / -0.7, tip -0.2. 40 deg C.
- `20261203-153017` c3-05: **skipped** (arm didn't move): camera read the vial at 25.1 fwd (list 22.4), the sim preview
  failed. **Every attempt today the camera read the vial 1.5-2.7 cm further out than the overlay it was placed on**
  (c3-01..05: +1.5, +0.6, +1.7, +2.5, +2.7): the colour detector's centre sits toward the cap (Yusuf, session 20), and
  these caps point away. YOLO (`--yolo`) isn't installed on this laptop; workaround: place ~2 cm nearer the robot.
- `20261203-153222` c3-05 again (placed ~2 cm nearer; camera 21.3 / -2.1, cap -7; preview placed): **dropped**: grasped,
  slipped out of the jaws early in the lift (step 225). Checks: vial +0.7 / -0.3, tip -1.6; slot +2.3 / -0.9. Retry
  accepted but the camera found no vial where it lay: skipped. 34 deg C.
- `20261203-153737` c3-06 (placed ~2 cm nearer; camera 19.2 / -8.9, cap -9): **placed**, first try, cap 0.9 cm from
  the slot. Grasp +0.4 / +0.2, tip -1.9; slot +2.4 / -0.6 (4 markers, 1.6 px). **Servo peak 66 deg C** (over the 60
  limit; the guard needs repeated hot readings): 5 min cool-down.
- So far today: policy-C-r2 **4 placed of 6 completed** (1 not in slot, 1 dropped), 1 skipped by the preview.

**Held-out test, free placement (`eval-free-NN`).** Hammad wants the vial placed anywhere (the camera finds vial and rack;
no scene-list overlay), so the paired test is: vial anywhere in the working area, its spot taped, policy-slow and
policy-C-r2 on that spot (alternating which goes first), each run even if its sim preview fails (`run`). Ids start
with `eval` so `fail2sim` keeps them out of training. (`scenes/eval_s2_taped.csv`: eval_s2 with the taped rack, for
the overlay; unused now.)

| Scene | policy-slow | policy-C-r2 | Notes |
|---|---|---|---|
| eval-free-01 | missed grasp (`155204`; preview failed, run anyway) | **placed** (`155703`, cap 0.5 cm) | camera: 24.3 / -3.4, cap -31 vs 25.0 / -4.5, cap -4: angle not matched on the re-place (tape both ends next time) |
| eval-free-02 | not run: its sim preview refused the spot 3 times (`160939`, `161111`, `161327`; 25.7-25.9 / -3.1, cap -33) |  missed grasp, retry missed too (`160400`; `160237` skipped, preview failed) | vial 26.2 / -2.7, cap -28 (reach edge). **The check's corrections jumped**: grasp +1.9 / -2.5 (was ~+0.5 / 0), slot +2.9 / -1.9 and +3.3 / -2.9 (was +2.3 / -0.6); rack read unchanged; Hammad checked the gripper: tight, nothing moved. So likely the reach: at 26 cm the arm is nearly straight and its error is larger there (earlier runs today 19-21 cm). From here, vials 19-23 cm out |
| eval-free-03 | not in slot (`162537`; `162029`, `162359` skipped, preview refused at 24+ cm): gripped near the cap end, so the vial hung lower and its bottom hit the rack top | missed grasp, retry missed too (`163537`): jaws closed above the vial; the miss pushed it ~12 cm right (15.9 / -15.6), and the retry's preview had no grasp to check above, so it ran on hand corrections and missed | C: camera 21.3 / -3.7, cap -20; grasp check +0.6 / -2.6, tip -2.0 (same as the placed runs today: -1.4 to -2.6); servo 34 °C. Both policies failed this spot | vial moved closer: 20.6 / -3.5, cap -27; preview placed. Corrections still large: grasp +0.9 / -2.2, tip -1.9; slot +3.2 / -2.5, tip -0.6. Servo peak 52 °C. The policy places the gripper, not the vial bottom, so a high grip leaves the vial too low |

Stopped after eval-free-03 (held-out so far: C 1 placed of 3, policy-slow 0 of 3; too few to call).

## Offline · 2026-12-03 evening · round 3 (condition C, all real failures)

- New logs brought into the training format: 27 folders from 11-30, 12-01 and 12-03 (eval runs left out) got
  `trials_v2.csv` (`relabel.py --write`) and sim replays (`replay.py`, each run's own policy; the two 12-01 runs of
  `robustbc_loop_20261130-224939-1fail_s1` replayed with policy-slow, that policy isn't on this laptop).
- **The replay is broken for gripper-check runs:** every replayed attempt fails 0/10, real placements included (e.g.
  c3-01..c3-06, whose live previews placed). It gives the sim arm the check's corrected aim (`check_*` columns), but
  the sim arm has no real-arm error for that correction to cancel, so it aims 2-6 cm off. So the triage of these runs
  (and of 12-02's, which round 2 counted as 10 "policy weaknesses") means nothing. Fix later: replay with
  `--clean`, or with `--tip-from-check` so the sim arm carries the error.
- So round 3 uses every real failure, no triage: `loop.py <77 real folders> --all-failures --mix 0.5 --policy
  policy-C-r2` (same 1500 extra scenes as round 2, base `demos/place_slow.npz`; the copies are judged against
  policy-C-r2). Ran 16:52-19:30 (the laptop slept 17:12-18:28).
- Result (`runs/loop_20261203-165202-62fail-mix50/report.json`; 62 failures, 1076/1500 extra demos kept; placed % on
  400 random validation scenes / 200 fresh failure variations, real-arm view):

  | Policy | random | failure variations |
  |---|---|---|
  | policy-C-r2 (in use) | 64.5 | 83.0 |
  | r3 copy 0 | 47.0 | 68.0 |
  | **r3 copy 1 (best)** | 66.8 | 85.0 |
  | r3 copy 2 | 60.8 | 75.5 |

  Best copy `runs/robustbc_loop_20261203-165202-62fail-mix50_s1_20261203-184301`: +2 points on both, inside the
  ±5-point noise, so **no clear gain over policy-C-r2**; not installed. The copies spread 20 points by seed alone.
- compare.py, same scenes for both (`runs/compare_20261203-194101.json`; tip_real_check now 85 logged scenes):

  | Policy | test | tip_test_check | tip_real_check |
  |---|---|---|---|
  | policy-C-r2 | 68.8 ± 4.5 | 29.0 ± 6.3 | 56.5 ± 10.5 |
  | r3 copy 1 | 67.8 ± 4.6 | **19.0 ± 5.4** | **35.3 ± 10.2** |

  **r3 is worse where it matters** (with the tip error + gripper check, as the real arm runs): -10 and -21 points.
  Training on every failure, sim gaps included, taught it scenes the sim can't fix. **Keep policy-C-r2 on the arm;
  r3 not installed.** Before another round: fix the replay (above) so the triage can pick real policy weaknesses.

## Offline · 2026-12-03 night · replay fixed for gripper-check runs

- Tested on the 44 completed attempts that used the gripper check (11-25 .. 12-03, eval runs excluded). Score =
  how many real placements the replay also places:
  - "told as the run" (check shifts on the exact sim arm): 0 of 16. Every attempt 0/10.
  - `--tip-error --tip-from-check` (the sim arm carries the error the check measured): 2 of 16. Useless.
  - **clean aim on the exact arm: 15 of 16** (near-replays 5-10/10 on every real placement).
- `failure_loop/replay.py`: a check run on the exact sim arm (no `--tip-error`) now gets the clean aim, still with
  its own policy, steps and speed; source text "...: clean aim on the exact arm". All 44 re-replayed with it.
- New triage over all 85 real attempts: **sim gap 40, borderline 18, policy weakness 4**, placed 23 (was 25 / 10 /
  27 with the broken replay). So 22 failures are trainable (C's default: weakness + borderline). The other 40 fail
  on the real arm only: the arm's accuracy (gripper check, kinematics), not the policy.
- Round 2's 12-02 triage was wrong too (its 10 "policy weaknesses" were the bug). A clean round 4 =
  `loop.py <real folders> --include-borderline --mix 0.5` on the 22, not `--all-failures`.

## Offline · 2026-12-03 night · round 4 (condition C, 22 trainable failures)

- `loop.py <77 real folders> --include-borderline --mix 0.5 --policy policy-C-r2` (`runs/loop_20261203-213605-22fail-mix50`):
  1035/1500 extra demos kept. Copies (random / failure variations): s0 52.2 / 46.5, s1 64.5 / 42.5, s2 53.8 / 52.0;
  policy-C-r2 on the same scenes 64.5 / 80.0.
- compare.py (`runs/compare_20261203-223657.json`; real_C = fresh variations of the 22):

  | Policy | test | real_C | tip_test_check | tip_real_check |
  |---|---|---|---|---|
  | policy-C-r2 | 68.8 ± 4.5 | 78.5 ± 5.7 | 29.0 ± 6.3 | 56.5 ± 10.5 |
  | r4 s1 | 68.8 ± 4.5 | 44.5 ± 6.9 | 26.0 ± 6.1 | 27.1 ± 9.4 |
  | r4 s2 | 59.0 ± 4.8 | 54.0 ± 6.9 | 24.0 ± 5.9 | 45.9 ± 10.6 |

  **Worse again, even on the failures it trained on. Keep policy-C-r2; r4 not installed.**
- Why: seed spread. With the same data, round 2's copies scored 48.5 / ? / 83.5 on their failure variations, and
  round 3's and round 4's spread 20-35 points. policy-C-r2 is round 2's best seed, picked from three. A new round
  of three copies rarely beats a lucky best-of-three. So best-of-3 can't tell the conditions apart. Fix for the
  A/B/C claim: more seeds per condition (e.g. 5), and report the mean and spread, not the best copy.

## Offline · 2026-12-04 night · A vs B vs C, 5 copies each

- Copies 3 and 4 added from the saved demos (same data as copies 0-2: the scenes are seeded): A =
  `demos/loop_20261202-164147-uniform`, B = `loop_20261202-173757-125fail-mix50`, C = round 4's
  `loop_20261203-213605-22fail-mix50` (the fixed triage). All 15 copies + policy-slow on the same scenes
  (`runs/compare_20261204-000852.json`; graph `runs/figures/abc_5seeds_20261204.png`). Mean ± sd over the 5 copies:

  | | test | real_C | sim_B | tip_test_check | tip_real_check |
  |---|---|---|---|---|---|
  | A random | 68.1 ± 2.9 | 59.2 ± 8.6 | 39.4 ± 1.7 | 25.6 ± 7.4 | 40.9 ± 9.7 |
  | B sim failures | 66.7 ± 2.3 | 50.0 ± 12.3 | 37.1 ± 3.3 | 25.8 ± 2.9 | 42.6 ± 14.8 |
  | C real failures | 63.9 ± 5.6 | 57.5 ± 13.2 | 38.1 ± 5.8 | 24.7 ± 3.5 | 37.9 ± 10.5 |
  | policy-slow | 69.8 | 50.5 | 38.0 | 17.5 | 50.6 |

- **No difference between A, B and C** on any set: the gaps (1-9 points) are smaller than the copy-to-copy spread
  (up to ±15). Even on C's own failures C is not ahead of A (57.5 vs 59.2). Best-of-3 results before (C r2 etc.)
  were seed luck.
- All three add ~8 points over policy-slow on random scenes with the tip error + check, but lose ~10 on the logged
  real scenes. 1500 extra demos on 3600 base doesn't move this policy; the real-arm failures are mostly arm accuracy
  (40 of 62 are sim gaps).
- **Figure across rounds:** `lift_and_place/failure_loop/results/figs/accuracy_rounds_r4.png` (`failure_loop/plots.py`,
  numbers in `figures_data.csv`; compare files copied to `failure_loop/results/`, round 1 scored on the check sets in
  `compare_20261204-r1.json`). Success rate of the copy each round picked, start .. R4, plus the 5-copy means:

  | Set | start | C R1 | C R2 | C R3 | C R4 | A R2 | B R2 | 5 copies A / B / C |
  |---|---|---|---|---|---|---|---|---|
  | random scenes | 69.8 | 61.5 | 68.8 | 67.8 | 68.8 | 71.2 | 70.5 | 68.1 / 66.7 / 63.9 |
  | random + error + check | 17.5 | 25.5 | 29.0 | 19.0 | 26.0 | 17.5 | 28.5 | 25.6 / 25.8 / 24.7 |
  | 85 real scenes + error + check | 50.6 | 37.6 | 56.5 | 35.3 | 27.1 | 24.7 | 57.6 | 40.9 / 42.6 / 37.9 |

  Real-arm panel (first tries with the check, 11-25 .. 12-03): policy-slow 10/36 practice, 0/2 held-out;
  policy-C-r2 4/6 practice, 1/3 held-out (small counts, different days and scenes).

## Offline · 2026-12-06 · the expert is the ceiling: re-planning expert

- **Related work** (Real2Worlds2Real, arXiv 2611.31098; screen recording in `related work video/`). Its big jumps
  are sim numbers: 76→87 % on seen scenes and 49→73 % on unseen ones (Stack Cups, Diffusion Policy, demos + DAgger),
  17→71 % from more worlds, LIBERO-Pro 52.9→82.2 %. On the real robot (Dexmate, Sharpa hands, ACT on real demos +
  residual RL in sim) it gets 70-100 % over 30 tries per task. The lesson for us: a copy is capped by the expert
  that teaches it, and DAgger needs an expert that can act from any state.
- **Our expert's ceiling:** new `lift_and_place/expert_eval.py` plays an expert exactly as demos are recorded
  (PlaceEnv, 840 steps, executed-action noise 0.1) and labels each failure. The script behind policy-slow
  (`imitate.demo` replaying `script_timeline` open-loop) places **72.2 %** of the 400 test scenes (74.0 % without
  noise). policy-slow's 69.8 % is already at that ceiling, which explains why no A/B/C round moved it. Of the
  script's 111 failures: 73 rack shoves (41 in the first 2.5 s: the first joint glide sweeps the gripper through
  the rack), 21 missed grasps, 10 drops, 7 missed slots.
- **New `so101/expert.py` (PlaceExpert):** decides every step from the live sim state, with the same action
  interface as the demo tracker:
  - The arm's moves are planned against the rack (all wall and cell geoms, `mj_geomDistance`) and detour over the
    tightest point when they would pass closer than 12 mm.
  - When the normal grasp would hit the rack or the arm, the expert first picks the vial another way, sets it down
    3-13 cm away, and re-plans.
  - The aim over the slot is corrected from where the vial's lower end really is (integral).
  - Missed grasps, drops and vials stuck on the rim get retried.
  - After opening, a vial still hanging on the fixed jaw is set on the slot floor and the jaw slid off it.
- Results (400 scenes each, `lift_and_place/runs/expert_*_20261206-*.json`):

  | Scenes | script | re-planning expert |
  |---|---|---|
  | test 10000+ (the expert was tuned on these) | 72.2 ± 4.4 | **94.0 ± 2.3** |
  | fresh 40000+ (not used for tuning) | 72.2 ± 4.4 | **90.0 ± 2.9** |
  | test 10000+, no noise | 74.0 | 93.2 |
  | median steps to place | 631 | 432-441 (p90 680) |

  Fresh-scene failures: rack shoves 66 → 20, missed grasps 18 → 8, drops 15 → 2, missed slots 9 → 0, still
  holding at the end 2 → 9. The remaining shoves are mostly vials lying against the rack, where every grasp touches
  it, plus 2-4 scenes whose start pose is already in the rack. No model trained yet; files not committed.
- What it means: a copy of this expert can aim for ~90 % in sim instead of ~70 %. It does not touch the real-arm gap
  (40 of 62 real failures are arm accuracy). The expert's choices come from what it sees each step, but it keeps an
  internal phase. DAgger labels would need that phase worked out from the state.

## Offline · 2026-12-06 evening · copies of the re-planning expert: worse than policy-slow

- Demos: `robust_bc.py collect --expert replan` (new flag) on the same 5000 demo scenes as policy-slow kept 4552
  (script: 3624), 2.14 M steps -> `demos/place_replan.npz`. A second set records the real-arm view (TrackedPlaceEnv)
  while the expert still acts on the true state (`--view tracked` -> `demos/place_replan_tracked.npz`, same
  episodes). 3 copies each on the laptop GPU (~15 min each, 3 in parallel): `runs/robustbc_place_replan_s{0,1,2}_
  20261206-164612`, `runs/robustbc_place_replan_tracked_s{0,1,2}_20261206-173421`.
- compare.py (400 test scenes; tip sets 200 random + 85 logged real scenes, as in the 12-04 table):

  | | test | tip_test_check | tip_real_check |
  |---|---|---|---|
  | policy-slow | **69.8** | **17.5** | **50.6** |
  | replan, state demos s0 / s1 / s2 | 59.0 / 59.2 / 55.5 | 0.5 / 1.5 / 0.0 | 0.0 / 0.0 / 2.4 |
  | replan, real-arm-view demos s0 / s1 / s2 | 29.0 / 34.2 / 41.0 | 1.0 / 2.5 / 1.0 | 4.7 / 2.4 / 4.7 |

  **Worse everywhere that matters; nothing installed, not for the arm. Keep policy-slow.** Recording the real-arm
  view made it worse still.
- Plain sim (true state, as recorded) the copies match policy-slow: 76.8 % (s0) and 75.0 % (s2) vs 74.5 %. Their
  expert places 94 % there, so the copy loses ~18 points (policy-slow's copy loses none against its script). The
  real-arm view's error sources, one at a time (s0 vs policy-slow): quant 74.0 / 75.2, track 71.2 / 72.0,
  detect+track 63.7 / 69.8, all 59.0 / 69.8. Their main failure there is dropping the vial (60 vs 25).
- Through the arm's own control code (`real_place.run_place` on PlaceSimArm, exact arm, 200 test scenes):
  policy-slow 65.5 %, replan s0 **12.0 %** (with the tip error: 15.5 vs 1.0). Of s0's failures, 113 run out the
  840-step clock, 37 stop at "released", 21 at "one try". The self-collision guard held the arm in 43 of 200 runs
  (policy-slow: 59); targets sat on the 0.35 rad LEAD clamp in 6.1 % of steps (policy-slow: 1.3 %).
- Why, as far as checked: the expert was built and scored in PlaceEnv. Its retries and vial moves read the vial's
  true position every step, which the real-arm view doesn't give after the first look (the tracker assumes the vial
  rides in the jaws). The run_place loop also allows one grasp, ends the run at the first release (a vial move
  releases), and clamps fast target moves. The clock running out in 113 runs is not explained yet.
- Next, if this goes on: score the expert itself inside run_place on PlaceSimArm (its ceiling where the policy will
  actually run), make it obey that loop (one grasp, no set-down moves, slower moves) and act on the tracker's vial
  estimate rather than the truth, then record demos from that.

## Offline · 2026-12-06 night · the expert inside the arm's control loop, and copies of it

- **Deploy mode** in `so101/expert.py` (`PlaceExpert(env, deploy=True, guard=real_place.Guard())`). The expert acts
  only on what `run_place` gives a policy: the 37 inputs (12-bit readings, the tracker's vial estimate, the slot
  top), the targets the loop last sent, and the rack's pose at the start. It follows the loop's rules:
  - one grasp: no retries and no vial moves;
  - no plan through poses the self-collision guard would hold;
  - it lets go 12 mm above the slot floor.
- New `lift_and_place/expert_loop_eval.py` scores the expert, or any policy folder, in `run_place` on PlaceSimArm
  (5 physics substeps a step). Arms: exact, tip (`tip_error.json`), and tip_check (tip error + compare.py's
  gripper check). `--real` plays the 85 logged real scenes.
- Two fixes made the difference (200 test scenes, exact arm):
  - **Release.** After opening, the fixed jaw stayed under the cap's lip, and the lift pulled the vial back out
    (73 of 200 runs, 57.0 %). Now the hand slides 10 mm across the jaws, away from the vial, then rises: 66.0 %.
    Backing out along the fingers instead knocked vials over (34.5 %).
  - **Carry.** The vial creeps in the closed jaws while held: 36 → 43 mm along the jaws, then a ~10° tilt within
    ~100 steps. The tracker can't see this, so the vial misses the hole. Placed rate by carry speed:

    | Carry speed (m/s) | 0.07 | 0.10 | 0.15 | **0.20** | 0.25 |
    |---|---|---|---|---|---|
    | Placed (%) | 49.0 | 59.5 | 66.0 | **75.5** | 73.5 |

    Kept 0.20.
- Expert vs policy-slow, same harness (`expert_loop_eval.py`):

  | | exact | tip | tip_check |
  |---|---|---|---|
  | 200 test scenes: policy-slow | 65.5 | 15.5 | 17.5 |
  | 200 test scenes: deploy expert | **75.5** | **26.0** | **44.0** |
  | 85 logged real scenes: policy-slow | 81.2 | **16.5** | **41.2** |
  | 85 logged real scenes: deploy expert | **85.9** | 8.2 | 32.9 |

  On the logged real scenes with the tip error, the expert loses to policy-slow. Most of its failures there are
  drops and missed grasps (35 + 17 with the check). It aims its grasp tightly at where it believes the vial is, so a
  1-2 cm tip error puts the jaws on the vial's edge.
- **Demos.** New `robust_bc.py collect --expert replan --view loop` runs the expert in deploy mode inside
  `run_place` (exact arm, executed-action noise 0.1, clean action recorded). Of 6000 demo scenes, 4885 were
  placed: 2.37 M steps → `demos/place_loop.npz`. Three copies on the laptop GPU (~16 min, 3 in parallel):
  `runs/robustbc_place_loop_s{0,1,2}_20261206-193224`.
- **Copies:**

  | | loop exact | loop tip | loop tip_check | test | tip_test_check | tip_real_check |
  |---|---|---|---|---|---|---|
  | policy-slow | **65.5** | 15.5 | 17.5 | **69.8** | 17.5 | **50.6** |
  | loop demos s0 | 42.5 | 16.5 | 16.0 | 35.8 | 18.0 | 7.1 |
  | loop demos s1 | 61.0 | 25.0 | **26.0** | 62.0 | **22.5** | 36.5 |
  | loop demos s2 | 44.0 | **33.5** | 22.5 | 40.0 | 19.0 | 3.5 |

  The "loop" columns come from `expert_loop_eval.py` (200 test scenes). The last three columns are compare.py
  (`runs/compare_20261206-195801/195948/200139.json`).

  **Not for the arm; keep policy-slow.** The copies are far better than the 12-06 evening ones (12 % in the loop →
  42-61 %) and beat policy-slow on random scenes with the tip error. They lose in the real-arm view (test) and on
  the logged real scenes, and the seeds disagree widely. Their main failure in the loop is a missed grasp, which
  ends the run ("one try": 23-43 of 200 on the exact arm; the expert has 3).
- **Harness noise.** On the same 85 logged real scenes, policy-slow places 50.6 % in compare.py and 41.2 % in
  `expert_loop_eval.py`. Cause: `PlaceSimArm.read()` warm-starts its tip-error solve from the previous call, so one
  extra reading at the start changes the whole run. Scenes flip both ways, and each harness repeats its own result
  exactly. Only compare numbers from the same harness; on 85 scenes, ±10 points is noise.
- Nothing committed. Changed files:
  - `so101/expert.py` (deploy mode, release slide, carry speed);
  - `lift_and_place/robust_bc.py` (`record_loop`, `--view loop`);
  - new `lift_and_place/expert_loop_eval.py`.
- Next, if this goes on:
  - **The expert's grasp with a tip error.** Open wider or aim to tolerate ±2 cm, since that is where it loses to
    policy-slow on the real scenes.
  - **Better copies.** Copies miss grasps the expert makes. More demos near the grasp, or DAgger in the loop. DAgger
    needs the expert's internal phase worked out from the state first.

## Offline · 2026-12-06 late · the deploy expert's grasp vs the tip error

- **Why it lost on the logged real scenes.** With the tip error and the gripper check, the expert's real jaws
  landed with a spread of 38 mm across the vial (policy-slow: 12 mm). In most drops the fixed jaw came down on top
  of the vial and pinched only its upper edge (true tip 6-17 mm above the vial's centre line; without the tip error,
  5 mm below it). Two causes:
  - **The check had nothing to stop at.** It stops on the way down at least 4.5 cm above the grasp and 8.5 cm up.
    The expert's pre-grasp was 3-6 cm up, so in 24 of 85 real scenes there was no correction (2 of them placed).
  - **What the check leaves is still too much.** The check reads the error 8.5+ cm up, but in `tip_error.json` it
    changes with height (b ≈ -0.32 / +0.27 / -0.35 per m). From there down to the grasp it moves ~2 cm sideways, and
    the vertical error flips sign. The fixed jaw starts only 9 mm from the vial's edge (the open moving jaw: 33 mm).
- **Changes to the deploy grasp** (`so101/expert.py`):
  - A stop 9 cm straight above the grip point. The jaws tilt if the arm can't point them down that high; the IK
    starts from several poses, because from the grasp's own angles the elbow pinned on its limit for far vials. The
    descent turns the jaws down on the way.
  - Feel for the vial: if the arm stops 16+ mm shorter of its target than at the top of the descent, a jaw is on
    the vial. Free grasps stop ~10 mm short (the jaws on the mat); a jaw on the vial, 19-25 mm. The expert then rises
    3 cm, moves 15 mm toward the moving jaw's side (the second time 15 mm the other way) and comes down again.
  - Tried and dropped:
    - Aiming the vial further toward the moving jaw. -20 mm got 77.6 % on the real scenes, but the exact arm fell to
      20.5 %: the closing jaw shoves the vial across the mat. It only cancelled the real scenes' common error
      direction.
    - Gripping closer to the vial's middle (2.0 or 1.0 cm instead of 3.5): within noise.
- **Results** (`expert_loop_eval.py`, placed %):

  | | exact | tip | tip_check |
  |---|---|---|---|
  | 200 test scenes: policy-slow | 65.5 | 15.5 | 17.5 |
  | 200 test scenes: expert before | **75.5** | 26.0 | 44.0 |
  | 200 test scenes: expert now | 74.0 | **35.5** | **49.0** |
  | 85 logged real scenes: policy-slow | **81.2** | 16.5 | 41.2 |
  | 85 logged real scenes: expert before | **85.9** | 8.2 | 32.9 |
  | 85 logged real scenes: expert now | 78.8 | **60.0** | **69.4** |

  The plain-sim expert (deploy off) is unchanged: 94.0 % of the 400 test scenes (`expert_eval.py`).
- **Still failing.**
  - Random scenes with the check: the jaws land 2-4 cm toward the moving jaw, which then shoves the vial; or
    1.5-3.5 cm too far along it, onto the cap. Neither shows up in the joint readings. The along-vial error also
    makes the tracker's in-hand estimate wrong, so some of these miss the slot.
  - Real scenes with the check: 11 missed grasps, 10 drops.
- Nothing committed; no demos or copies from this version yet. Its demos would teach a copy to feel for a jaw on the
  vial: in the policy's inputs it shows as the tip stopping above the vial (the copy sees no targets).

## Offline · 2026-12-07 · before the lab: the feel-for-the-vial retry vs the real arm

- **Most of the expert's gain is the retry.** With the retry off (`DEPLOY_UNSTICKS = 0`), the 85 logged real
  scenes with the tip error and the check: **37.6 %** (43 drops), vs 69.4 % with it and policy-slow's 41.2 (same
  scorer). Exact arm unchanged, 78.8 % (the retry never fires there).
- **The signal it needs is unproven on the real arm.** From the logged real runs (~100 grasps, policy-slow and the
  loop's copies, `q` vs `target` in each `ep*.npz`): the tip's reading minus its target, at the close, relative to the
  same at 8 cm up. In sim a jaw on the vial reads +19-25 mm and a free grasp ~+10. On the real arm the reading sags
  **8-15 mm below** the target on the way down (median), with a spread of about ±20 mm. 0 of 33 missed grasps went
  over +16 mm, and 3 of 23 placed runs did (a needless retry). Caveat: these policies may stop pushing down once at
  grasp height, so a jaw resting on the vial need not show; the expert keeps aiming at its grip point, 5 mm below the vial's centre line.
- So on the real arm the retry would run in log-only mode first: record the signal on every grasp, compare it with
  the outcome, then set a real threshold (or drop the retry). Without it, expect the expert near policy-slow.

## Lab · 2026-12-07 · Hammad, Windows laptop: the deploy expert on the arm

Arm on `COM10`; cameras 0 = wall C920, 1 = laptop webcam, no wrist camera (`--wrist -1`). New
**`real_place.py --policy expert`**: the deploy-mode `PlaceExpert` as the policy, a fresh one per run on the camera's
scene rebuilt in sim (preview and real run), fed the loop's own targets. Its retry is log-only unless `--expert-retry`;
each grasp's stall goes in `trials.csv` (`expert_stall_mm`, `expert_retries`), the descent trace and phases in
`epNNN_expert.json`. Through the script in sim (`--sim`): 3 of 4 placed, audits clean. The expert plans its grasp in one
step at the top of the first rise: 0.06-0.36 s, the arm holds still meanwhile.
- `20261207-121328` watched test (`--stop-after 80`, not an attempt): vial 24.8 / -6.7, cap -10; **rack corner 16.4 /
  6.3** (12-03's tape: 19.2 / 7.0), -1 deg; preview placed. The grasp check read the wrist board at the expert's
  stop (8 markers, 0.9 px): vial +1.0 fwd / +0.3 left, tip -1.4 cm; release check: slot +1.5 / -0.2, tip -0.7.
  Planning pause 0.31 s at step 15; the crossing took 62 steps (preview 48), so step 80 was the top of the descent
  (tip 9.6 cm up), where it held as asked. Servo peak 66 deg C.
- `20261207-121736` attempt `eval-free-05` (vial 24.2 / -6.5, cap -10; rack corner 15.9 / 6.8): **stopped by pulling
  the power**. Checks: vial +0.7 / +0.3, tip -1.6; slot +1.4 / -0.4, tip -1.1. Grasped (stall 9.9 mm, log-only) and
  carried, but over the slot the arm couldn't come down: **the elbow stopped at 81.6 deg while its target asked
  91** (sim preview: 92, placed). The expert's aim kept correcting, the shoulder lift ran to its -100 deg limit,
  then the IK changed branch (shoulder lift -99 -> +6 deg, wrist flex +25 -> -82): the arm swept the held vial 7 cm
  sideways along the rack, re-aligned and pushed again, shoulder lift and wrist flex at the LEAD clamp (20 deg),
  until Hammad pulled the power at step 794 ("behaving aggressively: it hit the rack and kept trying").
- **Sim gap found: the real elbow stops at ~81.7 deg.** Every real log tops out at 81.5-82.9 (the model and the
  calibration allow 96.8). Policies hit it too: 6 of 127 real runs had a joint stuck behind its target for 1+ s,
  nearly always the elbow. Today's rack sat 3 cm nearer than 12-03's tape, so slot 0 needed the deeper fold.
- **Fixes (same day):**
  - `real_place.py`, any policy: a **push check**: a joint 6+ deg behind its target and moving < 0.5 deg in 10 steps,
    60 steps in a row, holds the arm where it is and stops the run (as the servo guard). On today's log it stops at
    step 389, before the sweep; no placed real run would have tripped it (longest 50 steps). The **preview flags**
    a plan that needs the elbow past 81.7 deg (so it reads FAILS and asks before the real run).
  - `so101/expert.py`, deploy: IK keeps the elbow <= 80 deg; an IK answer jumping > 0.15 rad on a joint in one
    step (another branch) is refused, the arm holds; the aim over the slot drifts <= 2.5 cm.
  - Today's scene in sim with the cap (exact and tip + check): rack at 15.9 or 17.5 fwd: no place, it holds instead
    of pushing; **at 19.2 / 7.0 (12-03's tape): placed**. So the rack goes back on its tape.
  - Follow-up (real-to-sim): give the sim's elbow the real stop (preview, replays, training), not only these checks.
  - But the capped expert in sim (`expert_loop_eval`, same sets as 12-06): real scenes tip + check **12.9 %**
    (was 69.4), exact 34.1 (78.8); test tip + check 24.5 (49.0), exact 56.0 (74.0). Mostly "never let go" (it freezes
    holding the vial). Which of the three changes does it was not run down.
- `20261207-123045` `eval-free-06` with the expert: skipped (preview FAILS; vial 26.7 / -3.2, cap -35; rack still at
  16.4 / 6.5).
- `20261207-124405` 5 expert tries (`--expert-retry`, free placement, `eval-expert-free`): **all 5 skipped, the arm
  never moved**: every sim preview "never let go" (the capped expert freezes over slot 0). The rack was still at
  16.2-16.6 fwd / 6.5-6.8 left (12-03's tape: 19.2 / 7.0); vials 26.5, 26.4, 22.9, 23.0, 20.7 fwd.
- `20261207-124651` the same 5 with the **rack back on its tape** (camera 19.3 / 7.0): **2 placed of 2 completed**,
  2 skipped by the preview, 1 not counted:
  - ep0 (vial 20.5 / -1.8, cap -2): preview fails, skipped. ep2 (25.3 / -0.5, cap 104): preview fails, skipped.
  - ep1 (20.4 / -2.1, cap -2): **placed**, but the vial's bottom hit the rack's rim and slid into the slot. Checks:
    vial +1.0 / +0.1, tip -1.3; slot +2.4 / +0.1, tip +0.1. Labelled "not in slot" (Enter kept the camera's guess);
    the operator's note says placed and the video's end shows it standing in slot 0: fixed in `trials.csv`
    (original kept as `trials.before-label-fix.csv`).
  - ep3 (22.3 / -2.2, cap 0): **placed**, the same way (bottom on the rim, then slid in). Checks: vial +1.1 / -0.2,
    tip -1.1; slot +2.4 / +0.2, tip 0.0.
  - ep4 (24.6 / +3.2, cap -79; rack read 18.6 / 9.1, -6 deg): the operator moved the vial mid-run, power pulled at
    step 158. Not counted. Its release check read only 1 wrist marker.
  - **The camera's placed-check was wrong both times** (cap 6.9 and 6.3 cm from the slot, vial standing in it):
    answer y / n yourself today, don't press Enter.
  - **The stall at a good grasp reads -16.0, -12.3, -12.3 mm on the real arm** (sim +10): the sag, as the logs
    said. The retry (on, `--expert-retry`) never fired. A real threshold would sit near 0, but no jaw-on-vial case
    has been seen yet.
  - No IK jumps refused; the elbow peaked at 70-71 deg; the align and lower took longer than in the preview (align
    37-55 steps vs 22).
- `20261207-153942` policy-C-r2, `free-c` ep0 (vial 25.2 / 0.1, cap -8, **lying against the rack's far side**; rack
  19.3 / 7.5): preview placed; checks vial +1.9 / -0.1 (aim column +2.5 / -2.7), tip -1.9; slot +2.3 / -0.2. The
  jaws came down on the rack's far-left hole next to the vial (tip ~31 fwd, 3.4 cm up; the policy's vial 27.7 /
  -2.6); power pulled at step 164. Out of the working area (12-03's and the expert's vials: 19-23 fwd, clear of the
  rack): don't feed it to tonight's retrain as a normal failure.
- `20261207-154901` policy-C-r2 again: ep0 (vial 24.7 / -2.3) preview fails, skipped; ep1 (24.8 / -2.3, cap -16;
  rack 19.0 / 6.9) preview placed; power pulled at step 63 as it "went for the rack" (tip 25.4 fwd, 11 cm up, still
  above the rack's height). Its preview at that step was at 33.9 fwd: **C-r2's approach swings ~9 cm past the vial at
  12-17 cm up, then comes back down onto it** (153942's preview too: out to 34.1, back to 28.5). With the vial beside
  the rack's far half that swing passes over the rack, and seen from the wall camera the gripper looks to be over
  it. 12-03's places: vials 19.0-23.7 out. **New preview flag: a vial more than 24 cm out reads FAILS** ("move it
  nearer the robot").
- **Decision for Wednesday's demo: policy-C-r2, the expert parked** (made before the expert's 2 places above; to
  revisit with C-r2's 5). The expert never completed a real place and
  its sim lead rested on the unproven retry and on elbow range the arm doesn't have. policy-C-r2 is the only policy with
  real places on the taped rack (12-03: 4 of 6 practice, 1 of 3 held-out). Its 12-03 previews stayed at or below
  81.4 deg on the elbow, so the new elbow flag and push check don't touch those scenes. Plan: rack back on its tape
  (camera ~19.2 / 7.0), C-r2 attempts on `collect_s3` from `c3-07` (failures logged for the loop), one retrain
  round overnight, swap only if a copy beats C-r2 on the arm in a paired test on Tuesday.
- `20261207-155627` / `155810` policy-C-r2, grasp-height baseline (`--session grasp-height`, `grasp-dz0`, no offset):
  all 4 tries skipped by the preview, arm never moved: vial 24.7-24.9 out (past 24), then the rack at 16.0 (off its
  tape: elbow 9 deg past the real stop).
- `20261207-155918` the same, rack on its tape (18.9 / 7.1), vial 19.5 / -3.7, preview placed: **both checks read
  -5.4 cm sideways** (grasp +0.8 / -5.4, tip -1.8; slot +5.1 / -5.4), over the 4 cm limit, so the check was ignored and
  the hand corrections used; the arm stopped answering at step 66 (power / USB; motor 1 timed out). Not counted.
- **Why C-r2 "got worse": the check's sideways reading, not the policy or the code.** policy-C-r2's files and every
  calibration file match the 12-03 commit (no diff); `real_place.py`'s 12-07 changes only add stops (push check,
  elbow / 24 cm preview flags) and `--policy expert`, so a policy run acts the same. But in every run with the check:
  - 12-03 12:05-15:37 (c3-01..c3-06, 5 placed of 7): grasp check -2.6 to -4.2 cm left, release -2.5 to -3.4.
  - 12-03 16:04 on (eval-free-02, -03: all failed): grasp **-5.9 / -6.2**, release **-4.4 to -5.2**.
  - 12-07 12:13-15:39 (expert's 2 places included): grasp -2.7 to -3.4, release -2.1 to -3.0.
  - 12-07 15:59 (above): **-5.4 / -5.4**.

  The rack read the same on its tape throughout (18.9-19.6 / 6.5-7.1), so the camera and mat agree with each other;
  the arm reads ~2.5 cm off from them sideways at both stops (a base that turned ~6 deg or slid ~2.5 cm fits). Past
  4 cm the check is dropped (`CHECK_MAX`), so the arm aims ~5 cm to the side: the same jump happened on 12-03 at 16:04
  (then put down to the 26 cm reach, but eval-free-03 at 20.6 cm read -5.9 too). Next: check the arm's base clamp /
  position against the mat, then a check-only run (`--stop-after 1`): grasp should read about +1 / -3, release
  +2.9 / -2.8, before C-r2 attempts resume.
- `20261207-160646` check-only run (`--stop-after 1`, `base-check`) after Hammad checked the base: **still +0.8 / -5.1
  (grasp), +5.0 / -4.9 (release)**. Offline, on every saved check frame since 12-03:
  - table board (the check's camera pose): steady, -1.5..-1.9 cm vs camera.json in every frame, good or bad;
  - rack marker plane (the check's target height): steady, tilt 1-6 deg, slides the vial -2.4..-3.6 left in every
    run, good or bad (the sticker got turned on the rack this afternoon; harmless);
  - one-joint fit to the jump (good 12-07 midday -> bad, grasp and release together): **shoulder pan -6.4 deg**
    explains it (1.2 cm left over of 4.2); no other joint does.
  - the wall camera's frame of the **parked arm**: same at 12:46 and 15:39, visibly turned at 15:49 and 16:06 (mat and
    table board unmoved). So the arm turned at the base / shoulder-pan horn during `153942` (jaws on the rack, power
    pulled at step 164), as on 11-30 after a bus drop. The 12-03 16:04 jump is likely the same.
- **Fix: `lift/real_cal.json` shoulder-pan offset -6.4 deg** (-0.1384 -> -0.2501 rad; the old value is in the file's
  `pan_note`). Expected check readings after it: about -2.4 / -2.3 cm sideways (under the 4 cm limit). Not verified
  yet: the next two check-only tries (`161620`, `161719`) were refused by the preview: rack at 16.0 again (3 cm short
  of 12-03's 19.2; elbow 9 deg past the real stop) and once the vial at 24.5.
- New **`lift_and_place/place_guide.py`** (launch.json "place-guide", port 8770; read-only, wall camera only): the live
  wall frame with the 12-03 rack target (19.2 / 7.0) in green, the rack found now in orange, the vial band (19-23 fwd,
  -9 to -2 left) in cyan, and which way to move each, read as real_place.py reads them (matches its 16.0 / 18.7 on
  saved frames). Stop it before real_place.py (one process per camera). It also takes a `collect_s3` scene
  (`--scene c3-07`, or the page's picker): that scene's rack corner, and its vial within 1 cm and cap within 20 deg.
- **`20261207-1624` check-only with the pan fix** (guide: rack 19.0 / 7.0, vial 20.5 / -3.3; preview placed): **grasp
  +0.9 / -2.5, tip -1.8; release +3.5 / -2.5, tip -0.5**: both trusted again (predicted -2.4 / -2.3), back in 12-03
  midday's range (grasp +0.8..1.1 / -2.6..-4.2, release +2.6..3.0 / -2.5..-3.4; release forward 0.5 higher). Fix
  verified. Next: C-r2 attempts on `collect_s3` from `c3-07`, the 12-03 command (`--vial-id plain --retry`).
- `20261207-164019` **c3-07, policy-C-r2: placed** on the first try (683 steps). Vial 20.5 / -3.2, cap -6 (1.7 cm
  farther out than c3-07's 18.8 / -2.6; set with the guide); rack 19.0 / 7.0, 2 deg. Checks: grasp +1.0 / -2.5, tip
  -1.8; release +3.5 / -2.6, tip -0.5. Operator: "picked aggressively, did a good job putting the vial into the
  slot". The grasp matches 12-03's places (close at step 137 vs 136-139; peak joint speed 132 deg/s vs 127-264; lag
  at the 20 deg LEAD clamp, as then): C-r2's usual fast swoop, not a change. **First real place since the pan fix.**
- `20261207-164827` **c3-08, policy-C-r2: placed** on the first try (683 steps). Vial 21.0 / -1.8, cap -18 (on
  c3-08's spot); rack 19.2 / 6.7, 1 deg. Checks: grasp +1.2 / -3.1, tip -1.6; release +3.7 / -3.4, tip -0.1.
  Operator: "worked but not accurate enough". At the open (step 615, tip 13.9 cm up) the believed tip was 1.8 cm
  from the aimed slot (+1.6 fwd / +0.9 left); c3-07 and 12-03's four places: 1.1-1.3 (+0.5..0.8 fwd / +0.9..1.1
  left). Also today's release checks read +3.5 / +3.7 forward vs 12-03's +2.6..3.0. Two runs: watch it; if a vial
  lands forward of the slot, try `--slot-shift -0.7 0`.
- `20261207-165814` **c3-09, policy-C-r2: missed grasp** (221 steps; "it picked nothing"). Vial 21.9 / -6.5, cap
  +1 (c3-09: 22.1 / -6.1, cap -16); rack 19.1 / 6.9. **No grasp check**: the preview's approach never passed 4.5 cm
  straight above its grip point (0 such steps; checked runs: 14-44), so the grasp aimed at the camera's raw vial
  (`vial_shift` None), not the checked aim (today's checked runs: +1.5 / -6.6 from the camera's vial, the marker-plane
  slide included). Release check read +3.9 / -3.5. The believed tip closed +3.6 / -0.4 from the camera's vial (as
  12-03's unchecked c3-02 / c3-04, which placed: +3.5 / -0.8, +2.3 / -2.9); the jaws reopened empty and **the vial
  ended up off the mat** (beyond its far right edge, `ep001_scene.jpg`), so the retry was skipped ("no vial found").
  Unchecked grasps so far: 12-03 2 placed of 3 (c3-02, c3-04; eval-free-01 missed), today 0 of 1.
- `20261207-170556` **c3-10, policy-C-r2: missed grasp** (221 steps; "it went to the left of the vial to pick, it
  is not accurate"). Vial 21.4 / -6.0, cap -21; rack 19.2 / 6.9. No grasp check again (preview: no stop above);
  release check +4.0 / -3.4: over 4 cm, dropped. Retry declined.
- **Correction: the -6.4 deg pan fix was half the jump.** The "good" check readings above (-2.6..-4.2 etc.) were the
  logged columns, which include the rack-marker-plane slide (vial: -1.8..-3.5 left; recomputed per run from each saved
  check frame); the on-screen shift (the 4 cm limit's input) is column - slide. On-screen shifts:

  | | grasp fwd / left | release fwd / left |
  |---|---|---|
  | 12-03 midday (C-r2 placed) | +0.5..0.7 / +0.1..-1.1 | +2.2..2.5 / -0.5..-1.5 |
  | 12-07 midday | +0.8..1.2 / 0..-0.9 | +1.5..2.4 / -0.1..-0.9 |
  | 12-07 16:00, before the fix | +0.8 / -5.1..-5.4 | +5.0 / -4.9..-5.4 |
  | after the -6.4 deg fix (5 runs) | +0.9..1.2 / -2.5..-3.1 | +3.5..4.0 / -2.5..-3.5 |
  | 12-03 16:04+ (eval-free-02/-03, all failed) | +0.7..2.1 / -2.9..-3.3 | +3.0..3.4 / -2.2..-3.3 |

  So after -6.4 the arm sat where 12-03's failing afternoon did. Refit (shoulder pan only, both stops): the rest
  -5.8 deg (0.9 cm left over of 3.8); the whole jump -11.6 deg (1.0 of 7.3). **`real_cal.json` offset[0] now -12.2
  deg from the 12-03 value (-0.3513 rad)**; near one spline tooth (14.4 deg): likely the pan horn slipped a tooth.
  12-03 16:04's own jump (~-3 cm) was likely a smaller slip of the same kind. Expected on screen now: grasp ~+1.0 /
  -0.4, release ~+2.3 / -0.5. Not run yet.
- `20261207-171633` **check-only with the -12.2 deg fix** (vial 22.6 / -0.3, cap -26; rack 19.6 / 7.3): **grasp +1.5 /
  -0.5, tip -1.6; release +2.7 / -0.9, tip -0.4** (on screen). Back in 12-03 midday's range (grasp +0.5..0.7 /
  +0.1..-1.1, release +2.2..2.5 / -0.5..-1.5; grasp forward ~0.8 higher). **Fix verified.** c3-07..c3-10 ran with the
  half fix (-6.4): their arm was ~2.5-3 cm off sideways; c3-09 / c3-10 (no grasp check) missed to the vial's left.
  Treat them as calibration failures (sim gap), not C-r2 weaknesses.
- `20261207-172418` **c3-11, policy-C-r2: placed** on the first try (682 steps; "it worked correctly placing the vial
  in the slot"). Vial 18.4 / -2.7, cap -5 (c3-11: 18.1 / -2.5, -7); rack 19.6 / 6.9. Checks (on screen): grasp +1.3
  / -0.5, tip -1.7; release +2.8 / -1.1, tip -0.1. First attempt with the full -12.2 deg fix. Servo peak printed
  **150 deg C** (other runs 32-38): a one-off bad register read (the guard needs 2 readings over 60 in a row and
  didn't trip); watch for a repeat.
- `20261207-173026` **c3-12, policy-C-r2: missed grasp** (220 steps; "it went above the vial a bit"; retry declined).
  Vial 20.8 / -6.7, cap -38 (c3-12: 22.1 / -8.3, cap -1: the cap was 37 deg off); rack 19.4 / 7.1, 2 deg (re-seated
  after it was found knocked to 18.3 / 9.4, -11 deg). Checks: grasp +1.6 / -0.1, tip -1.4; release +2.7 / -1.2, tip
  +0.1. Believed tip at the close 2.8 cm up (today's places 3.1-4.0), so not a high close by the servos' reckoning.
  With the full fix: 1 placed of 2.
- **Free placement from here** (labels `free-07-NN`): vial anywhere in the guide's band (19-23 fwd, -9 to -2 left, any
  cap angle), rack on its tape; `place_guide.py` with no `--scene`. `read_trials` keeps them (not `eval*`).
- `20261207-173713` **free-07-01, policy-C-r2: placed** on the first try (683 steps). Vial 19.8 / -5.8, cap -31; rack
  19.4 / 7.1, 2 deg. Checks (on screen): grasp +1.7 / -0.2, tip -1.7; release +2.6 / -1.1, tip -0.2. Servo peak 57 deg C.
  Note: "it would be better to grab the vial from its center, not near the cap nor near the base." The grip near the
  cap is by design: `place.GRIP_ALONG` = 3.5 cm from the body's centre toward the cap (1.5 cm below the cap). At
  release the vial's bottom is 3 cm above the slot floor, so the grip line sits 11.5 cm above the floor, 4 cm over
  the rack top (hole 7.5 cm). A centre grip would put it 0.5 cm over the rack top: the jaws would hit the rim. Moving
  it means new demos, a new copy and a new release height; not for this loop (it would change C-r2 vs A/B).
  With the full fix: 2 placed of 3.
- `20261207-174228` **free-07-02, policy-C-r2: placed** on the first try (682 steps; "it did a very good job").
  Vial 22.6 / -5.7, cap 6; rack 19.4 / 7.1, 2 deg. **No grasp check** (the preview's approach never passed 4.5 cm
  straight above its grip, as c3-09 / c3-10), so the raw camera vial was used, and it still grasped: with the full
  fix the uncorrected aim is close enough (c3-09 / c3-10 missed with the half fix). Release check +2.6 / -1.0, tip
  -0.2. Servo peak 42 deg C. With the full fix: 3 placed of 4.
- `20261207-174525` **free-07-03, policy-C-r2: placed** on the first try (682 steps). Note: "it hit the vial with the
  gripper but picked it and placed it correctly. it is better to be gently picking the vial." Vial 22.6 / -3.0, cap
  -5; rack 19.3 / 7.3, 3 deg. **No grasp check** again (raw camera vial); release check +2.5 / -0.9, tip -0.3. Servo
  peak 43 deg C. A near miss on the way down: a borderline case for the loop. Both check-less runs today had the vial
  ~22.6 cm out; at 19.8 (free-07-01) the preview passed straight above its grip. With the full fix: 4 placed of 5.
- `20261207-174910` **free-07-04, policy-C-r2: placed** on the first try (682 steps; "it worked correctly and
  accurate"). Vial 21.5 / -3.9, cap -6; rack 19.2 / 6.9, 2 deg. Both checks ran: grasp +1.0 / -0.3, tip -1.7;
  release +2.5 / -1.0, tip -0.3. Servo peak 44 deg C. (So 21.5 out still gets a grasp check; 21.4 at cap -21 did
  not: the cap angle counts too.) With the full fix: 5 placed of 6.
- `20261207-175217` **free-07-05, policy-C-r2: placed** on the first try (682 steps; "it worked correctly and
  accurately"). Vial 22.3 / -4.6, cap 0; rack 19.6 / 6.9, 2 deg. No grasp check (22.3 out); release +2.6 / -1.0,
  tip -0.1. Servo peak 39 deg C. With the full fix: 6 placed of 7 (3 of them without a grasp check).
- `20261207-175526` **free-07-06, policy-C-r2: failed, not in slot** (684 steps; held 472 steps, then the vial ended
  15 cm from the slot). Note: "it picked the vial from the very top so it could not hold it well till placing. When
  it went to place it in the slot, the vial was too long so arm needed extra height then to avoid hitting the rack."
  Vial 22.5 / -1.9, cap -2 (pointing straight out); rack 19.6 / 6.9, 2 deg. Checks: **grasp +2.4 / -0.7, tip -2.2**
  (today's largest on both: other full-fix grasps +1.0..+1.7 fwd, tip -1.4..-1.7); release +2.4 / -1.0, tip -0.5.
  Servo peak 45 deg C. Likely: with the cap pointing out, a forward over-correction slides the grip along the vial
  onto the cap end (the 3.5 cm cap-side grip has ~1.5 cm to spare), so more vial hangs below the jaws and it can't
  clear the rack; a high close (12-03: -2.6 closed ~1 cm high) may add to it. free-07-01 (+1.7, cap -31) also gripped
  near the cap. Grasp forward corrections run ~0.8-1.7 cm above 12-03 midday's (+0.5..0.7): if it repeats, try a
  grasp-side trim like `--slot-shift` (not in the code yet). For the loop: a real failure, triage via replay.
- **12-07 tally, policy-C-r2:** half fix (-6.4) 2 placed of 4 (c3-07, c3-08; c3-09 / c3-10 missed, calibration);
  full fix (-12.2) **6 placed of 8** (c3-11, free-07-01..05 placed; c3-12 missed grasp, free-07-06 not in slot).
  Before the next arm session: `relabel.py --write` and `replay.py` for these runs, then the retrain round.
- **Real-arm progress plot:** `failure_loop/real_progress.py` -> `failure_loop/results/figs/real_arm_progress.png`
  (+ `.csv`), read from the logs (first tries with the gripper check; skipped, crashed, guard stops and tests left
  out). policy-slow **10/38 = 26 %** (95 % 15-42) vs policy-C-r2 **13/21 = 62 %** (41-79), Fisher p = 0.012;
  calibration slips left out 10/37 vs 11/15 (p = 0.004). Not paired: on 12-03, the one day both ran, 5/10 vs 5/9,
  so part of the gap may be the setup maturing. Tuesday's paired test is the controlled comparison; re-run the
  script after it.
  The same script also writes `real_arm_simple.png`: one slide-style chart (success rate so far every 5 attempts,
  two lines, end labels) for the demo; `real_arm_progress.png` stays as the detailed backup.
  And `sim2real2sim_loop.png`: the loop per round (base, R1 15 failures, R2 20): real arm 26 % -> 62 % (round 1
  never on the arm), C in sim on the 200 failure variations 53 -> 70.5 -> 86 %, control A 53 -> 52 -> 52 (sim values
  from `figures_data.csv`, the picked best-of-3 copy). Caveats in its footnote: best of 3, rounds 3-4 lower in sim.
  Not shown there: the 12-04 five-copy test (C ~ A).
  Control line later removed at Hammad's request; today's 12 runs are in round 2's real-arm point (13/21), not a
  "round 3" (same policy). A new real-arm point goes on the chart only after a retrained copy runs on the arm.
- **Overnight in one command:** `failure_loop/overnight.ps1` (from `lift_and_place`; `-DryRun` prints the steps):
  relabel 12-07 (`--write`), replay the day's 22 policy-C-r2 folders, `loop.py` on the 105 real folders with
  trials_v2.csv (`--include-borderline --mix 0.5 --policy policy-C-r2`, 5 seeds), then `compare.py` (policy-slow,
  policy-C-r2, the new copies). Keeps the laptop awake while it runs; log `runs/overnight_<time>.log`. Relabel dry
  run on 12-07: 28 folders, 39 rows (10 placed, 3 missed grasp, 1 not in slot, 5 crashed, 14 skipped, 6 tests).
  Install a copy only if it beats policy-C-r2 on tip_test_check / tip_real_check (rounds 3 and 4 didn't).
- **First overnight run (started 19:3x by Hammad):** steps 1-2 done. Replays of the 12 C-r2 attempts: every one
  places in sim (near-replays 8-10/10), so all four 12-07 failures (c3-09, c3-10, c3-12, free-07-06) are **sim
  gaps**: the policy handles those scenes; the real arm's accuracy failed them. Triage now 44 sim gap / 18
  borderline / 4 weakness, so step 3 (`round 20261207-193555-22fail-mix50`) learns from **the same 22 failures as
  round 4** and should reproduce the 12-04 five-copy result (no gain over policy-C-r2). A new round needs new
  trainable failures, or a sim that reproduces the arm's error so the sim gaps become trainable.
  **Result (done 21:15, `runs/compare_20261207-211538.json`): no copy beats policy-C-r2; keep C-r2 for Tuesday and
  the demo, no round-3 point on the chart.** Placed % (n per column 400 / 200 / 200 / 97 / 97):

  | policy | test | real_C | tip_test_check | tip_real | tip_real_check |
  |---|---|---|---|---|---|
  | policy-slow | 69.8 | 50.5 | 17.5 | 24.7 | 52.6 |
  | policy-C-r2 | 68.8 | 78.5 | 29.0 | 23.7 | 56.7 |
  | new copies s0-s3 | 57.5-68.8 | 44.5-59.5 | 19.0-27.5 | 7.2-9.3 | 26.8-47.4 |
  | new copy s4 (best) | 70.0 | 79.0 | 27.0 | 9.3 | 54.6 |

  s4 only ties C-r2 (best of 5, as on 12-04). All five new copies drop on tip_real (the real failure scenes with the
  tip error, no check): 7-9 % vs 24 %; with the check (how the arm runs) s4 is level. Not installed.

## Lab · 2026-12-08 and 2026-12-10 · demo session: policy-C-r2 on the rack's tape, 4 of 12 placed

*Written 2026-12-16 from the run logs (`real_runs/20261208-*`, `20261210-*`), `real_cal.json`'s `pan_note` and the
commit messages 449fca2 / e68cb3f; Yusuf ran the sessions, so correct anything the logs don't show.*

policy-C-r2, gripper check, plain vial, one attempt per command (`--retry`, session `demo`). First tries, with skipped
previews, check-only runs and the guard stop left out:

| Day | Placed | Failures |
|---|---|---|
| 12-08 | 0 of 1 | dropped |
| 12-10 | 4 of 11 | 3 not in slot, 3 missed grasps, 1 dropped |
| Both | **4 of 12** | One of the three retries placed (`141546` ep1) |

- **The pan horn had gone back to its original tooth**, so 12-07's -12.2 deg offset was now wrong the other way. The release
  check's sideways column jumped from -3.1..-3.7 cm (12-07, after the fix) to +1.7 on 12-08 and +1.4..+5.2 on 12-10, then
  read -2.6..-4.9 from `122123` on, after the offset was set back to -0.1384 rad. Two failures fall in that window
  (`20261208-154450`, `20261210-114453`). They count in every total; `real_progress.py` marks them as a calibration slip.
- **A misread rack marker sent the vial target 7 m away** (`133721`): the arm swung until the servo guard stopped it (shoulder
  pan 1.92 A, limit 1.8). Fix: the marker's height step is ignored if it moves a target more than 15 cm (`PLANE_MAX`).
- **Shallow grasps.** The wall camera's angle had changed and the check read the tip's height slightly wrong. Stopgap:
  `--check-dz-offset 0.8` in the wizard's demo. Drop it after the camera is re-aimed.
- **The wizard has a Demo mode**: the placement guide (Ready / Not ready), a check-only option, a live picture of the sim
  preview, and what the gripper check sees.
- **Two failures are less certain:** `124237` and `145153` are "not in slot" because the camera found no cap near the slot and
  the operator accepted that. On 12-07 the camera was wrong twice in this way. The videos (not in git) would settle it.

**Totals now** (`failure_loop/real_progress.py`, charts redrawn): policy-slow 10 of 38 (26 %), policy-C-r2 **17 of 33 (52 %,
95 % interval 35-67)**, Fisher p = 0.049. With calibration slips left out: 10 of 37 and 15 of 25 (p = 0.017). After the 12-07
pan fix: 10 of 20 (12-07 alone: 6 of 8). These replace the 13 of 21 above. The paired test was never run, and these
failures have not been replayed in sim. The iteration chart (`sim2real2sim_iterations.png`, also slide 9 of the final
deck) keeps 13 -> 75 % with iteration 4 = 12-07 alone (5/38, 10/38, 7/13, 6/8), with 95 % intervals and this session's
4 of 12 printed on it. Iteration 3 is labelled "retrained, jaw-tip fix": policy-C-r2 only ran after the 12-03 tip fix, and
policy-slow placed 5 of 7 the same day once both tips were in. Left off the chart: 5 of 33 (11-12 to 11-23) and the five 11-25 check
attempts whose logs have no options column (4 placed).

## To do (Yusuf), from 2026-11-25

Teammate (Omar) runs the failure-guided loop (conditions A/B/C) in parallel; compare results later.

1. **Why the evening runs failed.** Check the base clamp and the shoulder-pan horn screw; tape the base's outline on
   the table. One attempt: sideways correction should be back under ~1 cm. No re-calibration: Omar's camera-based
   touch fit (`lift/touch_cam.py`) barely helped (2.8 → 2.4 cm rms), and the continuous check (item 3) absorbs a
   steady offset anyway.
2. **Print and fit.** Reprint the snapped right-side shell if wanted (the gripper check only needs the left-facing
   wrist board). Print the base board too, as a backup for item 4.
3. **Continuous gripper check, no pauses.** Read the wrist board on every wall frame while the arm moves (FidEx is
   per-frame too), smooth the correction over a few frames, and feed the corrected vial / slot to the policy each
   step. Replaces both stops and the hard 4 cm cutoff (a correction that grows steadily across many frames is
   trustworthy; one frame jumping is not). To handle: board visibility during the carry (the wrist rolls), frame /
   joint-reading timing, smoothing so the policy's target doesn't jump. Build and test in sim first. Once it works
   on the arm, **remove the stop-above-grasp and stop-above-release checks** (keep them behind a flag as a fallback).
   Why it works: [the arm's own map](https://claude.ai/artifact/PHbeCyN6Hv8U22zpYwQYsg) (the policy gets the vial
   relative to the tip the camera sees, in the arm's own believed coordinates, so the servo error cancels).
   *Built 2026-11-30, tried on the arm the same day (session 18): 1 grasp in 5; parked.* Policy-slow can't take a tip
   estimate that changes mid-run; needs a re-copied policy. Stop-and-look stays.
4. **No calibration by hand: delete `real.py touch`.** The camera estimates its own pose from the wrist board each
   run (via the servos, so ~2 cm rough); the tip-vs-target measurement removes that error, so no corner-drag. Try
   this first; a board fixed to the robot's base (same code as the table board, printed as a backup) is the
   fallback if the first guesses are too rough. Either way, the goal is that touch calibration is never needed:
   once this works on the arm, **remove `real.py touch` and its tape-measured spots completely** (and the hand
   corrections `--tip-dz` / `--vial-shift` that only existed to patch its error). Merge so the team gets it.
   **End goal: no `real.py` at all.** Nobody should need `zero`, `touch` or any other `real.py` command. Its
   runtime parts that place still uses (arm connection, speed / torque limits, self-collision guard, current and
   temperature watch) move into the place runner or a small arm module; then delete `real.py` and every reference
   to it (READMEs, HANDOFF.md, wizard, scripts) so nobody follows the old calibration path by mistake.
   *Done offline 2026-11-29 (not yet on the arm):* `real_place.py --gripper-check --camera-from-arm` shows the
   gripper boards at 5 poses (tip 16–28 cm up) in the first episode, solves the camera pose and saves it to
   `lift/camera_arm.json`; later `--gripper-check` runs reuse it (rerun the flag only after moving the camera).
   With the check on, `--tip-dz` / `--vial-shift` default to off. Sim (`lift/test_camera_from_arm.py`): camera
   ~2.4 cm off with 2–3° servo error, tip-to-target gap still within 1 cm. Left: try it on the arm, then the deletions.
5. **Wizard: wipe it down to the easy way** once 3 and 4 work. Remove the mat corner-drag, the wrist-camera steps
   (vial look, rack look, wrist-only, mount calibration), touch / teach / taught-slot steps and the hand
   corrections. Keep: setup checklist, place the vial and rack (show the zones), one calibration step (the camera
   finds itself from the board), run with the continuous check, label the result.
6. **4 vials.** The policy already handles slots 0–3 (`--slot`). Needed: detect several vials (pick one, mask the
   rest; YOLO fits here), all 4 slots within 22–31 cm, and sim scenes with vials already in the rack / on the mat
   as obstacles, then retrain.
7. **Failure tracking → better policy.** Build on PR #1's logging and triage (rows for every attempt, missed-grasp
   detection, sim replays) rather than redoing it.

**Training: what needs it and what doesn't.**
- *Placing from more spots:* no retraining. `policy-slow` was trained with the vial anywhere within 26 cm and the
  rack anywhere with slot 0 22–31 cm out; the real misses are aim errors. Slots closer than 22 cm fail because the
  script folds the arm (0–30 % in sim): that needs a better script, then a new copy.
- *Continuous check:* try without retraining (the copy was recorded with tracker noise). If the policy reacts badly
  to its target drifting mid-motion, re-record the demos with the target nudged during the episode and re-copy.
- *4 vials:* needs retraining: sim scenes with vials already standing in the rack and others still on the mat, a
  script that avoids them, new demos, a new copy. Plus multi-vial detection (YOLO fits here).
- *Failure-guided loop (teammate):* conditions A/B/C re-copy the policy with extra demos around logged failures,
  now with the arm's tip error in the sim (`failure_loop/`).

