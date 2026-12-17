# Project directions (discussed 2026-12-02)

> Planning notes, kept as written. The results since then are in the [main README](../README.md).

Deadlines: presentation in ~1 week (one task working is enough), final report in ~2 weeks.

## Where things stand
- **Task 1 (vial), sim-trained (Hammad):** round 2 of failure-guided A/B/C is done in sim (PR #4). C on its own real-failure
  scenes: 53 -> 70.5 -> 85.5 %; random held-out scenes unchanged (~69-71 %). Missing: the 30-attempt real head-to-head,
  policy-slow vs policy-C-r2 on `scenes/eval_s2.csv`, both with `--gripper-check`.
- **The 16-31 % in his table is "real tip error, no gripper check".** `failure_loop/compare.py` `tip_test` / `tip_real` call
  `run_place` without the check. Real runs with the check: 4/6 (11-25), 4/5 cap-away (11-30), 1/7 (12-02, blue jaw).
  Asked him to add a "tip error + check" set: in `tip_episode()`, at the two hover poses, `seen = true tip + N(0, ~0.5 cm)`,
  `believed = real.Kin()(arm.read())[0]`, then `real_place.corrected()` -> new vial / slot -> `run_place`.
  References: `real_place.py` `check_episode()`, `corrected()`, `hover_poses()`, `PlaceSimArm`.
- 12-02 grasp correction was a steady -2.9 cm left: a constant offset looks like calibration / the jaw swap, not backlash.
- **Main vs robot-board:** main has round 2 + his fixes (IPPE mirror-pose fix in `vision.table_pose`, auto-exposure wait,
  vial beside the rack, crash keeps videos). Merge `origin/main` into robot-board before more work.
- **SmolVLA:** `yfshaikh/so101_place_v2` (30 demos) training on the lab machine.

## SmolVLA options
- Fix its failures with **real teleop demos at the failure scenes** (3-5 each + small variations), not its own rollouts
  (BC copies failures) and not MuJoCo demos (it learns from images; MuJoCo doesn't look like the real cameras).
- NVIDIA's SO-101 course: sim data = teleop inside Isaac Sim with heavy randomisation, co-trained with real demos into
  GR00T. Not failure-targeted. Needs Isaac's realistic rendering + an RTX GPU.
- **Doesn't satisfy the proposal by itself** (no simulator in the loop, no condition B). It's a comparison / side piece.
- Possible side experiment: VLA-A (+N random teleop demos) vs VLA-C (+N demos at its failure scenes), same held-out scenes.
- Isaac Sim (reuse NVIDIA's vial/rack scene) or world models (Cosmos) for VLA sim data: future work, not 1 week.

## Second task
- **Best fit: deploy Task 3's Push-T PPO policy on the arm.** The proposal's original task was planar pushing; the
  midterm has it at 98 % in sim with hardware errors modelled, and the hardware stack already matched sim against a sim
  arm. Only real trials are missing. That is zero-shot sim RL. Code is not in our repo: ask the teammate.
- Hanoi via SmolVLA teleop works but is a side piece. Don't start puck or a new sim task alone.

## Push-T (Hammad's repo: github.com/Hammadomar1/Sim2Real2Sim, folder `s2r2s/`)
- Pure RL (PPO from scratch, asymmetric critic), sim only so far; last commit 2026-11-03, no real trials logged.
- Policy inputs are numbers: the T's (x, y, yaw) from the camera, joint angles, goal. Camera modelled as a sensor
  (0-100 ms delay, 1 mm / 1 deg noise, dropouts). Needs <= ~2 mm / 2 deg and <= ~150 ms; long occlusions hurt (side-wall
  camera 69 %, back wall no loss; `tee_occlusion_v1` trained with occlusion, 95.8 %).
- Policies: `runs/tee_v1/best.pt` (flat table, no hardware errors, 96.6 %), `runs/tee_lightbox_v1/best.pt` (lightbox,
  +-1 deg calibration, +-0.5 deg backlash, 98.5 %).
- Plan: no lightbox. Keep the current table, move the camera to the back (opposite the robot, ~25 cm up). Then:
  1. Measure the mat-top height vs the robot's base (one ruler number; wrong height drops it to 23 %).
  2. Fine-tune `tee_v1` for the flat table with the hardware errors (his `train` command with `scene.lightbox=false`,
     ~30 min GPU), ideally with our camera pose for occlusion.
  3. Reuse what we have instead of touch calibration: camera intrinsics (`lift/camera.json`), camera pose from the base
     board, the LeRobot servo calibration. Check his joint map against `lift/real.py`'s mapping before running.
  4. His safety self-test, then `hardware.runner --robot so101`.
- No gripper marker needed: the rod's position comes from the joint angles; the camera only tracks the T. The policy
  already reacts every frame, so no "continuous" retrain.

## Sydekick SYM-1 (the LinkedIn post)
- Blog: https://sydekickrobotics.com/blog/training-robots-for-the-factory-floor . Real2sim2real: sim tuned from a little
  real data, "targeted domain randomization", RL with sparse rewards (one RTX 5090), distilled into small students
  "robust to visual disturbances". No success rates, robot or sensors named. Marketing.
- Why their policies correct themselves: trained on the same live inputs they get on the robot (cameras showing the
  real gripper), so arm error doesn't matter.

## Zero-shot on our arm: what's in the way
1. **Per-point camera error.** Gap inputs (`rel_obs`) cancel the shared camera error, but 5 mm of error on each point
   (tip, vial, slot) takes the rel copy from 68 % to 36 % in sim. Vial and slot come from colour blobs, not markers.
2. **Causal confusion when training with noise.** With noisy gaps and a clean joint state + episode clock, the copy
   learned to replay the script from the clock and stopped watching the vial. Fix: vary the script's speed / pauses per
   demo, drop the progress input, keep noise realistic.
3. **`--continuous` with policy-slow circled:** it never saw a tip estimate change mid-run in training. Needs a copy
   trained with the live correction (TipFix-like: starts off, gets corrected, smoothed, delayed).
4. **Not only tip location:** sideways vials miss the grasp on the real arm while sim says placed; the vial pivots in
   the jaws; calibration shifts after hardware changes.

## Why the gripper marker isn't enough (and what policy-cont does and doesn't fix)
Three points decide a place: the **tip** (jaws), the **vial**, the **slot**. Each is measured differently:
- **Tip:** the wrist board (markers after wrist_roll), read by the wall camera. Good to ~0.5 cm. This is the one the
  marker fixes. It's also the biggest error: the servos' idea of the tip is 2-4 cm off near the mat, ~1 cm at 9 cm up
  (`tip_error.json`), and it changes with height.
- **Vial:** a colour blob (blue cap) in the wall camera, put on the mat through the camera pose. ~0.5-2 cm.
- **Slot:** *not* from the rack marker. `vision.detect_rack` finds the **yellow** of the rack (colour mask on a
  top-down map made through the camera pose), takes a corner + yaw, and `rack_slot` adds the slot's offset
  (3-9 cm from the corner). The rack marker (id 1, 4 cm, over slot 3) is only used for the **height of the plane**
  (`rack_plane` -> `on_plane`) in `--gripper-check` / `--continuous`. Only `--rack-look` took the slot from the marker,
  with the wrist camera (0/5, 11-23). So the slot carries the colour edge's error, the yaw error times the 3-9 cm lever,
  and the camera pose's error.
- Most of the big "slot +2-3 cm fwd" corrections in sessions 17-18 were the **arm's** error at rack height, not the
  slot's; the release check fixes those.
- **Correction (2026-12-03): the slot is probably fine.** The yellow outline is found cleanly (e.g.
  `real_runs/20261201-153337/ep000_vial_map.jpg`). Turning pixels into table positions goes through the camera pose,
  but the gripper check measures the tip with the same camera and uses only the gap (target - seen tip), so that
  shared error cancels. What's left for the slot is small. A marker-based slot (`rack_plane` already solves the
  marker's full pose) is a nice-to-have, not a priority.
- "The marker gives the plane's height": a pixel is a direction, not a distance. To get a 3D point you meet that
  ray with the table. Without the marker the table's position comes from the estimated camera pose (a small tilt
  moves every point); with it, the camera measures the table surface directly in its own coordinates.

**What policy-cont changes:** only the **tip** side. Nothing about the vial or rack measurement changes.
- Stop-and-look (`--gripper-check`) measures the tip error at two stops (4.5 cm above the grasp and the release) and
  moves the vial/slot target to compensate. Between and after those stops it's blind, and the error changes with
  height (~1.5 cm between the 4.5 cm hover and the grasp).
- `--continuous` corrects the tip input on every still frame. policy-slow never saw its tip input change mid-run,
  so it circled (1 grasp in 5). policy-cont is trained on that (sim tip error, sim TipFix, a script that starts off and
  corrects), so it should react to the correction instead of circling.
- So: policy-cont can at best remove the arm's error everywhere, without stops. The camera's vial/slot error stays.
  That's what YOLO (vial) and the marker-based slot (above) are for. All three together = every point measured.
- Why bother if stop-and-look works: it's the transferable part. Any policy whose tip input is corrected live
  (incl. Hammad's C-r2 if retrained the same way) gets it, and it's the "marker-relative zero-shot" contribution below.

## Contribution idea
"Zero-shot sim-to-real on a hobby arm through marker-relative observations": the policy sees only gaps (jaws -> vial,
vial -> slot), each measured from markers every frame, trained in sim with that measurement modelled. Builds on
`rel_obs` and `--continuous`; the failure loop can sit on top.
- Markers on the vial (cap) and rack as well as the wrist, so every point is measured the same, precise way.
- Camera placement: consider overhead (even mm-per-pixel over the table), with the wrist board facing it.

## Order
1. SmolVLA test (held-out scenes, logged like Hammad's).
2. Push-T code from the teammate -> real deployment.
3. Marker-relative + live-correction copy, if time.
