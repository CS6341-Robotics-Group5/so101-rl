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
