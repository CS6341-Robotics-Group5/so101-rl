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

**Next (home).** Camera check of the held tube before lowering: detect the upright tube's blue cap from above (as `detect_placed` does for a placed tube) and correct the tracker's in-hand offset, so the policy re-aims (sim-test with simulated detection first). Sim-replay each real failure to separate policy failures (kept for condition C) from sim-to-real-gap failures. Fix `loop.py` (base demos file, narrow vs wide judging) and the labeller. Then condition C. Extension idea: [mimicgen.md](2-mimicgen/mimicgen.md).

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
safety / loop / setup). Details: [side-llm-control/](side-llm-control/).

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
[1-real2sim2real/policies.html](1-real2sim2real/policies.html).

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
