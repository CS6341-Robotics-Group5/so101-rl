# Models: reference card

Every model and policy in this project, as of 2026-11-17. For whoever takes over.

**Arm names (from 2026-11-17):** follower 1 = `lab_follower` ("old follower" below), follower 2 = `lab_follower2`
("new follower"); leader 2 = `lab_leader`, leader 1 = the leader added 2026-11-17 for follower 1.

**Use:** place = `lift_and_place/policy-slow/`, lift only = `lift/policy-tracked/`. Retired policies and code moved to
[`archive/`](../archive/README.md) on 2026-11-15 (lift-v1, place-v3, residual RL, lift-robust, the old place trainer);
that README says why each was retired. Folder paths below are where each one lives now.

Sources: [lift ledger](1-real2sim2real/lift-ledger.md), [place ledger](1-real2sim2real/place-ledger.md),
[real-arm ledger](real-ledger.md), [policies.html](1-real2sim2real/policies.html), the policy READMEs, the run folders.
Numbers here are copied from those; "not recorded" means we couldn't find one.

## How to read the numbers

- **Test scenes** are seeds 10000+, **validation** 20000+ (used to pick between copies), training 0+, demos 100000+.
- **True state**: the policy sees the exact vial and rack pose from the simulator (`LiftEnv`, `PlaceEnv`).
- **Real-arm view**: the policy sees what the real arm would know: one noisy camera detection, a tracker once gripped,
  12-bit joints, rack detection (`TrackedLiftEnv`, `TrackedPlaceEnv`, or `real.py run --sim`).
- **Narrow scenes**: rack on its fixed mark (±2 / ±1 cm). **Wide scenes**: vial and rack anywhere on the mat
  (`place.sample_place` since 2026-10-19). Old narrow numbers aren't comparable with wide ones.
- **Real**: attempts on the physical arm, from `lift/real_runs/` and `lift_and_place/real_runs/`.

## Servo voltage

| Thing | Arm servos | Gripper |
|---|---|---|
| Sim, until 2026-10-15/16 | 2.94 N m (12 V STS3215 rating) | 2.94 N m |
| Sim, from 2026-10-15 (place-v2) / 10-16 (lift-tracked v2) | 2.94 N m | 1.47 N m (LeRobot's 50 % limit, `scene.GRIP_FORCE`) |
| Randomized sim (lift-robust, place residual, `RobustPlaceEnv`) | 1.6–2.3 N m | 0.9–1.47 N m |
| Old follower `lab_follower` | 12 V, 2.94 N m (STS3215 C018) | LeRobot 50 % |
| New follower `lab_follower2` | 12 V, 2.94 N m | LeRobot 50 % |

Both followers have 12 V servos, the rating the sim models. All RL / BC policies ran on the old follower; SmolVLA's
demos and the LLM controller use the new one. The randomized sim's weaker servos (1.6–2.3 N m) are below the real arm.

## Summary

| Model | Task | Method | Voltage trained for | Best sim | Real | Status |
|---|---|---|---|---|---|---|
| reach | reach a point | PPO from scratch | 12 V (arm 2.94, gripper 2.94) | 0.3 cm mean final distance (prototype) | never run | superseded (tutorial) |
| lift runs 1–7 | lift | PPO from scratch | 12 V, gripper 2.94 | 0–48 % test | never run | failed |
| lift-v1 | lift | PPO from scratch (run 8) | 12 V, gripper 2.94 | 94 % true state (200 test) | not run directly | superseded, archived |
| lift-tracked v1 | lift | PPO fine-tune of lift-v1 | 12 V, gripper 2.94 | 63/100 real-arm view (old sim) | sessions 1–3 (see below) | superseded |
| lift-tracked v2 | lift | PPO fine-tune of v1 | 12 V, gripper 1.47 | 61/100 real-arm view (test) | part of 19/52 | **current** lift |
| lift-robust | lift | PPO fine-tune of v2, randomized | 12 V; trained with weaker servos (arm 1.6–2.3, gripper 0.9–1.47) | 38 % / 12 % randomized (50 val); v2 on the same scenes 34 % / 10 % | none | no gain, archived |
| place PPO runs 1–10 | pick and place | PPO from scratch / resumed | 12 V, gripper 2.94 | best 12 % true state (run 10) | never run | failed |
| place run 11 | pick and place | BC copy + PPO fine-tune | 12 V, gripper 2.94 | copy 80 % → 46 % after PPO | never run | failed |
| place-v1 | pick and place | BC of the script (run 12) | 12 V, gripper 2.94 | 94 % true (50 test), 67 % real-arm view (val) | 1/7 (10-15) | superseded |
| place-v2 | pick and place | BC of the script | 12 V, gripper 1.47 | 77.5 % real-arm view, narrow (200 test) | not run on its own | superseded |
| place-v3 | pick and place | BC, + failure-scene demos (cond. B) | 12 V, gripper 1.47 | 78.5 % real-arm view, narrow (200 test); 31 % on wide | most of 4/31 (10-20..28) | superseded, archived |
| place-wide | pick and place, anywhere | BC of the script | 12 V, gripper 1.47 | 54 % real-arm view, wide (200 test); 63.5 % `real_place.py --sim` | not recorded | superseded; kept as the baseline |
| place-slow v1 | pick and place, anywhere | BC of the script at its own speed | 12 V, gripper 1.47 | 77 % real-arm view (400 val); 75–76 % `real_place.py --sim`; holder on the rack in 58 % | not run | superseded 2026-11-16, archived |
| place-slow | pick and place, anywhere | BC of the script at its own speed, holder on top, release at 3 cm | 12 V, gripper 1.47 | 66 % real-arm view (400 val); holder on the rack in 6 % | 0/2 (11-17) | **current** place |
| place residual | pick and place | residual PPO on frozen place-wide | 12 V; trained with weaker servos (arm 1.6–2.3, gripper 0.9–1.47) | 2 % / 4 % randomized (base alone 66.5 % / 10.5 %, 200 val) | none | failed, archived |
| SmolVLA | pick and place, from images | VLA fine-tune | 12 V (new follower demos) | n/a (no sim) | not yet | **training** (lab GPU) |
| LLM controller | pick and place | one-shot prompting, no training | 12 V (new follower) | n/a | Sonnet 1/6, Haiku 0/1 | experiment |

Real place totals across policies: 5/38 up to 2026-10-28, then 0/5 on 2026-11-12. Real lift total: 19/52
(`docs/directions.md`, up to 2026-10-28), then 1/3 on 2026-11-12.

**Hardware warning:** the old follower's shoulder-lift gears failed on 2026-11-12. Don't run any `--port` command on
it until that servo is replaced and recalibrated (`lerobot-calibrate`, then `real.py zero` and `real.py touch`).
Servo-side torque / acceleration limits and a temperature / current stop were added on 2026-11-13/15 (`lift/real.py`). See [real-ledger.md](real-ledger.md), session 9.

---

## reach

- **Folder:** `lift_and_place/runs/reach_s0_20260924-152309`, `reach_s0_20260924-153504`; an early run `lift_and_place/runs/nb02`.
- **Method:** PPO from scratch. Tutorial task: move the gripper tip to a random point.
- **Training:** `uv run python train.py --task reach --envs 16 --steps 3e6 --seed 0` (from the plan). Reward
  `-‖tip − target‖ − 0.001·‖action‖²`.
- **Results:** spec target < 2 cm mean final distance; the prototype reached 0.3 cm in about 5 min. Scores of the two
  run folders: not recorded (each has an `eval.mp4`).
- **Learned:** an action-cost weight of 0.01 made the policy stop ~8 cm short; 0.001 works.
- **Run:** no CLI evaluator. Load `model.zip` + `vecnormalize.pkl`
  with `ReachEnv` as in the policy READMEs. Never run on the real arm.
- **Voltage:** sim 2.94 N m everywhere (before the gripper limit).

## Failed lift runs (lift ledger runs 1–7)

- **Folders:** `lift/runs/lift_s0_20260924-163655` to `lift_s0_20261004-095431`.
- **Method:** PPO from scratch (run 5 and 7 resumed earlier runs).

| Runs | Test | What went wrong |
|---|---|---|
| 1 | 10 % | Success measured at the vial centre; "36 %" under its own rule, mostly flung or upright vials |
| 2–4 | 0 % | Stuck at "reach and touch"; lifting found by luck or never |
| 5 (`--pregrasp 0.3`) | 0 % | Reward hack: stood the vial on end to raise its centre |
| 6 (lower-end height) | 42 % | First real lifts, but the arm jittered (actions flip ±1 every step) |
| 7 (action-change cost, resumed) | 48 % | Resumed at a low learning rate: couldn't unlearn the jitter |

- **Voltage:** 12 V, gripper 2.94. Never run on the real arm.

## lift-v1

- **Folder:** `archive/lift/policy/` (was `lift/policy/`) = the 38M checkpoint of `lift/runs/lift_s0_20261004-113258` (lift ledger run 8).
- **Method:** PPO from scratch.
- **Training:** fresh, 50M steps, 2.2 h, `--pregrasp 0.3` (30 % of episodes start grasped), success height at the
  vial's lower end, action-change cost `SMOOTH = 0.1` from the start. Learning rate 3e-4 decaying to 0. Command
  (from `lift/`): `uv run python train.py --task lift --pregrasp 0.3 --steps 5e7 --seed 0` (env count not recorded).
- **Results (sim, true state):** 94 % on 200 test poses (38M); final 92 % on 50. Through the real-arm loop: 51/100
  (old sim), ~4/10 once the sim jaw was slowed to the real speed.
- **Learned:** the three fixes in "Why run 8 worked" in the lift ledger: un-fakeable success check, pregrasp starts,
  smoothness cost from the start. Open issues: curls the arm back toward the base; presses joints against limits;
  folds the wrist camera mount into the upper arm (it broke on 2026-10-08), now blocked by `real.py`'s
  self-collision guard.
- **Run (from `lift/`):** sim `uv run python real.py run --sim --episodes 20 --policy ../archive/lift/policy --truth`.
- **Archived (2026-11-15):** it needs the true vial pose; lift-tracked is this policy fine-tuned on the real arm's view.
- **Voltage:** 12 V, gripper 2.94.

## lift-tracked v1

- **Folder:** `lift/runs/lift-tracked_s0_20261007-152658` (was `lift/policy-tracked/` until v2 replaced it).
- **Method:** PPO fine-tune of lift-v1, 10M steps (38M → 48M) in `TrackedLiftEnv` (one noisy detection, then the
  `VialTracker`). `train.py --task lift-tracked --resume policy ...` (then `lift/policy/`, now `archive/lift/policy/`; other flags not recorded).
- **Results:** sim real-arm loop 63/100 (lift-v1: 51/100) in the old sim; 57/100 validation in the slow-jaw sim.
- **Real (old follower):** session 1 (10-08): 2/11, 0/3, 0/7 logged by pose (many successes not logged). Session 2
  (10-14): 4/4 and 2/5 typed poses, then 5/10 with the camera. Session 3 (10-15): 5/9 with camera and video.
- **Learned:** half speed breaks it (5/30 in sim at 0.025); the real arm presses 1.6–3 cm "below" the mat; the real
  jaw closes at half the sim's speed, so the tracker needed the real grasp rule (`REAL_HOLD_Q`).
- **Voltage:** 12 V, gripper 2.94.

## lift-tracked v2 (current lift)

- **Folder:** `lift/policy-tracked/`, from `lift/runs/lift-tracked_s0_20261016-230945` (final model).
- **Method:** PPO fine-tune of v1 for the real gripper.
- **Training (from `lift/`):** `uv run python train.py --task lift-tracked --resume policy-tracked --pregrasp 0.3 --envs 8 --steps 3e7 --seed 0`
  (48M → 78M). Sim gripper at 1.47 N m (closes at the real speed); tracker uses the real grasp rule.
- **Results (sim, real-arm view, narrow):** 61/100 test; 60/100 validation (v1: 57). Mostly holds v1's level under
  the slower jaw. With realistic per-episode errors (2026-11-12): 40 → 10 % (20 scenes).
- **Real:** session 4 (10-20) 1/2; session 9 (11-12) 1/3 (policy folder not recorded). Total with v1: 19/52.
- **Learned:** brittle to servo strength and calibration; lift-robust tried to fix that, with no gain.
- **Run (from `lift/`):**
  - sim: `uv run python real.py run --sim --episodes 20` (`--policy policy-tracked` is the default) (add `--camera sim` to find the vial in the rendered image)
  - real: `uv run python real.py run --port /dev/tty.usbmodem5A7A0563651 --camera 0 --policy policy-tracked`
- **Voltage:** arm 12 V (2.94), gripper 1.47.

## lift-robust (archived: no gain)

- **Folder:** code `archive/lift/robust.py` (`RobustLiftEnv`; was `lift/robust.py`). Its `train.py --task lift-robust`
  entry was removed on 2026-11-15.
- **Method:** PPO fine-tune of lift-tracked v2 with domain randomization: per episode arm servos 1.6–2.3 N m, gripper
  0.9–1.47, each arm joint reads off by N(0, 2°), shared 1 cm camera offset on the vial, strain penalty when a target
  leads its joint by more than 0.1 rad. 20M steps.
- **Results:** 38 % / 12 % (no randomization / randomized, 50 validation); lift-tracked v2 on the same scenes 34 % / 10 %.
- **Why archived:** no real gain over lift-tracked v2 (real-ledger.md).
- **Voltage:** 12 V arm; trained with weaker simulated servos (see the table at the top).

## Failed place runs: pure PPO (place ledger runs 1–10)

- **Folders:** `lift_and_place/runs/place_s0_20261004-192211` … `place_s0_20261008-224325`.
- **Method:** PPO from scratch (runs 6, 8, 10 resumed earlier ones). Head starts: `--pregrasp`, `--prehover`
  (vial over the slot), `--prescript` (start partway through the hand-written script).
- **Results (true state, 50 test, normal start):** 0, 0, 4, 10 (12 at 46M), 2, 8, 0, 0, 0, **12 %**. Run 10 =
  run 4 resumed with `--prescript 0.4`, +30M.
- **What went wrong:** each reward fix created a new place to stall. Hovered over the slot (descending lost reward);
  lifted the vial back up (brushing the rack was penalised); stalled at the rim (leaning 7–8° or 10 mm off);
  parked the vial 13 cm from the slot and held it there (runs 7–9). Seed-to-seed luck was as large as the changes.
- **Voltage:** 12 V, gripper 2.94. Never run on the real arm.

## Failed place run 11: BC copy + PPO fine-tune

- **Folder:** `lift_and_place/runs/place_s0_20261009-104220` (BC prototypes: `place_s0_20261009-092535` to `-103009`).
- **Method:** behaviour cloning of the script (771 demos, 256×256 net, previous action hidden), then PPO fine-tune.
  `--bc demos/place.npz`, PLACED reward 1000, LR 1e-5, KL limit 0.01, observation scaling frozen, 10M steps.
- **Results:** copy alone 80 % (40/50 test), 76 % on 200; after fine-tune **46 %**.
- **What went wrong:** PPO eroded the copy. Early tries collapsed 17 → 4/50 in 2M steps because `VecNormalize`
  kept updating and shifted the copy's inputs; freezing it helped (21/50 after 1M) but erosion stayed. Also: the copy
  "copycats" the previous action unless that input is hidden (`NoPrevAction`: 7 → 33/50).
- **Voltage:** 12 V, gripper 2.94.

## place-v1

- **Folder:** was `lift_and_place/policy/` (place ledger run 12); exact run folder not recorded.
- **Method:** BC of the hand-written script, no PPO.
- **Training (from `lift_and_place/`):** `uv run python -m so101.imitate --demos 3000` (2273 kept), then
  `uv run python train.py --task place --steps 0 --bc demos/place.npz --seed 0` (that trainer is now
  `archive/lift_and_place/train.py`); best of 3 copies on validation.
  New: episode progress (t / 600) as the 37th observation. Without it, copies varied 0–83 %.
- **Results:** true state 94 % (47/50 test), 90 % (179/200). Real-arm view 67 % (200 validation, 2026-10-14).
  In the new scene (real rack, 50 % gripper): 0 %.
- **Real:** 1/7 on 2026-10-15, that one after nudging the rack. Vial pivoted in the jaws when turned upright; grasps
  missed with camera error; 1–2 cm off at rack height.
- **Voltage:** 12 V, gripper 2.94.

## place-v2

- **Folder:** run `lift_and_place/runs/place_s1_20261015-192707` (seed 1; folder matched by name). Was `policy/`
  until place-v3.
- **Method:** BC of the script, retrained for the real rack (7.9 cm, 45 mm holes), the 50 % gripper, and a grip
  aimed 4 mm toward the moving jaw (`GRIP_SIDE`; script under 5 mm / 3° camera error: 68 → 83 %).
- **Training:** `python -m so101.imitate --demos 3000` (1980 kept), `train.py --task place --steps 0 --bc ... --seed 1`;
  best of 3 copies on 400 validation scenes in the real-arm view (60.8 / **74.8** / 65.2 %).
- **Results (narrow, 200 test):** true state 89 % (94 % on 50); real-arm view **77.5 %**. `real_place.py --sim`: 24/30.
- **Real:** no attempts recorded with v2 alone (place-v3 replaced it before the next session).
- **Voltage:** arm 12 V, gripper 1.47.

## place-v3 (archived)

- **Folder:** `archive/lift_and_place/policy/` (was `lift_and_place/policy/`), from `lift_and_place/runs/place_s1_20261017-152554`.
- **Method:** BC; place-v2's demos + 752 demos in scenes rebuilt around 61 of place-v2's own sim failures (one round
  of the failure-guided loop, condition B): `fail2sim.py --from-sim 200`, then `loop.py`.
- **Results (narrow, 200 test):** true 89.5 %, real-arm view **78.5 %**. Near-failure validation 62.5 % (v2: 58 %).
  Condition A (same compute, random scenes) averaged 67.7 / 52.7 % vs B's 73.1 / 58.8 %. On wide scenes: 26.2 % true /
  23.5 % real-arm view (validation), 31 % on 2026-11-12's wide scenes.
- **Real (old follower):** 2026-10-20 first fully automatic success (camera verdict); 10-22 0/6 (camera and arm
  disagreed by several cm); 10-27/28 2/16 with the rack measured by the arm. Release aim scatters ~3 cm between grasps.
  Sessions 4–7 together: 4 of 31 (derived from the 5/38 total minus place-v1's 1/7).
- **Learned:** failure-scene data beats random data (one round, promising not proof). The script succeeds in only half
  the failure scenes, which caps the copy. Cap-toward-robot vials get gripped on the cap edge.
- **Run (from `lift_and_place/`):**
  - sim, real-arm view: `uv run python tracked_place.py --policy ../archive/lift_and_place/policy --steps 600`
  - sim, full loop: `uv run python real_place.py --sim --episodes 20 --policy ../archive/lift_and_place/policy --steps 600`
- **Archived (2026-11-15):** trained only for the rack on its mark (31 % with the rack anywhere); place-slow covers both.
- **Voltage:** arm 12 V, gripper 1.47.

## place-wide (superseded; the baseline)

- **Folder:** `lift_and_place/policy-wide/`, from `lift_and_place/runs/place_s1_20261019-071156`.
- **Method:** BC of the script with vial and rack anywhere (`place.sample_place`: rack turned ±5°, slot 22–31 cm out).
- **Training:** `python -m so101.imitate --demos 5000 --out demos/place_wide.npz` (2366 kept), then
  `train.py --task place --steps 0 --bc demos/place_wide.npz --seed 1` (now `archive/lift_and_place/train.py`); best of 3 copies (35.8 / **62.7** / 33.5 %
  real-arm view on 400 wide validation).
- **Results:** wide test (200) 64 % true / **54 %** real-arm view; old narrow setup 71 % real-arm view. 2026-11-12:
  67.5 % on 40 wide validation scenes; with realistic per-episode errors **15 %** (arm servos alone 48 %, camera 32 %,
  calibration 28 %, arm + gripper weaker 10 %).
- **Real:** not recorded (policies.html lists none; the policy used for the 0/5 on 2026-11-12 was not logged).
- **Learned:** the script places 0 % with the slot < 14 cm from the base and ~50 % of wide scenes overall: it caps the
  copy. Copies vary a lot by seed.
- **Run (from `lift_and_place/`):**
  - sim: `uv run python tracked_place.py --policy policy-wide --steps 600`; `uv run python real_place.py --sim --episodes 20 --policy policy-wide --steps 600`
    (`--sim` uses PlaceEnv's own scene sampler; 63.5 % on 200, 2026-11-14)
  - real: `uv run python real_place.py --port /dev/tty.usbmodem5A7A0563651 --camera 0 --slot 0 --policy policy-wide --steps 600`
- **Superseded (2026-11-14)** by place-slow: the 1.5x speed-up it was copied at was the brittle part. Kept as the
  baseline the failure loop's results are compared against.

## place-slow (current place, 2026-11-16)

- **Folder:** `lift_and_place/policy-slow/`, from `lift_and_place/runs/robustbc_place_slow_top_s0_20261116-070738` (seed 0 of 3).
- **Method:** BC of the script played at its own speed in 840-step (14 s) episodes, wide scenes. The script grips
  with the wrist-camera holder on top (`place.SIDES = (-1,)`) and lets go 3 cm above the slot floor
  (`place.RELEASE_UP`). No PPO after the copy.
- **Training (from `lift_and_place/`):** `caffeinate -i uv run python robust_bc.py collect --demos 5000` (3624 kept ->
  `demos/place_slow.npz`), then `uv run python robust_bc.py train --seed 0`.
- **Results (real-arm view):** 66 % on 400 validation scenes (seeds 0-2: 66, 66, 63; v1 77 %). Holder pressing on the
  rack: 6 % of 100 scenes (v1 58 %); any gripper part 19 % (v1 64 %). The script places 79 %: the copy loses ~13 points.
- **Real (2026-11-17, follower 1, recalibrated):** 0/2 (dropped; missed grasp). Commands in range; the arm's tip was
  centimetres from where its kinematics said (real-ledger.md, session 11).
- **Calibration:** needs the wrist roll calibrated with its range centred on the sim zero: this grip turns
  wrist_roll to ~+2.77 rad, `lab_follower`'s range ends at +1.61 (`RealArm.write` clips there). Check with `--dry-run`.
- **Run (from `lift_and_place/`):** it must run 840 steps (its progress input is t / 840; `real_place.py`'s default).
  - sim: `uv run python tracked_place.py`; `uv run python real_place.py --sim --episodes 20`
  - dry run (real arm and camera read, never driven): `uv run python real_place.py --port /dev/tty.usbmodem5A7A0563651 --camera 0 --slot 0 --dry-run`
  - real: `uv run python real_place.py --port /dev/tty.usbmodem5A7A0563651 --camera 0 --slot 0`
    (optional `--rack FWD LEFT` to take the rack corner from the arm, `--pause-release`, `--tip-dz`)
  - improve from failures: `failure_loop/` (`fail2sim.py`, `loop.py`)
- **Voltage:** arm 12 V, gripper 1.47.

## place-slow v1 (archived 2026-11-16)

- **Folder:** `archive/lift_and_place/policy-slow-v1/`, from `runs/robustbc_place_slow_s1_20261114-082455` (seed 1 of 5);
  demos `demos/place_slow_v1.npz` (3852/5000).
- **Results:** 77 % (400 val, real-arm view), 16.5 % randomized; `real_place.py --sim` 75–76 %; failure variations 50 %.
- **Why archived:** its wrist-camera holder hung past the vial's bottom and pressed on the rack in 58 % of scenes
  (up to ~30 N), copied from the script. Never run on the real arm.

## place residual (archived: failed)

- **Folder:** `lift_and_place/runs/residual_s0_20261112-222209`, log `lift_and_place/runs/residual_train.log`.
  Code `archive/lift_and_place/residual.py` (was `lift_and_place/residual.py`; its randomized sim `RobustPlaceEnv`
  now lives in `lift_and_place/tracked_place.py`).
- **Method:** residual PPO. place-wide is frozen; PPO learns a correction added to its action
  (action = base + 0.3 × correction). Starts at zero, so step 0 is exactly place-wide and the copy can't erode.
  (The docstring's opening says place-v3; the code's base is `policy-wide`.)
- **Training (from `lift_and_place/`):** `caffeinate -i uv run python residual.py train --steps 40e6` (defaults:
  8 envs, seed 0, `--prescript 0.2`, 256×256 net, LR 1e-4 decaying to 0, `log_std_init -1`). Same randomization as
  lift-robust plus the camera offset on the rack; strain penalty 20 per rad² of target lead beyond 0.1 rad.
  Checkpoints every 1M steps.
- **Results:** 2 % / 4 % placed (no randomization / randomized, 200 validation); place-wide alone 66.5 / 10.5 %. It
  learned to hover over the slot: holding there paid every step, and success was too rare to outweigh it.
- **Why archived:** failed; the failure loop (behaviour cloning on failure scenes) is the route the project takes.
- **Voltage:** 12 V arm; trained with weaker simulated servos (see the table at the top).

## SmolVLA (training on the lab GPU)

- **Folder:** on the lab machine: `outputs/smolvla_place/checkpoints/`, log `~/smolvla_place.log`. Script
  `smolvla/train.sh`. Dataset `yfshaikh/so101_place` (Hugging Face, private): 30 teleop episodes, 18,351 frames.
- **Method:** fine-tune of `lerobot/smolvla_base` (450M parameters) on real demos. Works from camera images (front →
  camera1, wrist → camera2, camera3 empty), so no camera-to-arm calibration chain.
- **Training (lab machine, GPU 1):** `HF_USER=<user> STEPS=20000 bash train.sh` (batch 64; `train.sh` saves every
  5,000 steps, the run's notes say every 2,500). 1.04 s/step, 19.6 GB, ~5.8 h. Resume commands in
  [3-foundation-model/README.md](3-foundation-model/README.md).
- **Results:** none yet. No real-arm test; no runner written in this repo.
- **Caveat:** demos are tied to the new follower's calibration and wrist camera view. On the old arm, expect worse;
  record 10–20 demos there and continue training from the checkpoint.
- **Voltage:** 12 V (all demos on `lab_follower2`).

## LLM controllers (not trained)

- **Folder:** `oneshot/` (`llm_control.py`, `session.py`, `results.csv`, `runs/<time>_<model>/`).
- **Method:** one recorded demo (episode 25) shown as keyframes; the model drives the arm through tools (move tip,
  turn wrist, open/close jaw). No weight updates.
- **Results (new follower, 2026-11-12):** Claude Sonnet 5.5 1/6 one tube, 0/3 two tubes ($3.28); Haiku 5.5 0/1 and
  0/1 ($0.02); Qwen too slow. The one success was luck: the tube tilted in the jaws because every later move
  re-commanded the jaw to its stalled position. Fixed (tools version 2), not re-tested.
- **Run (from `oneshot/`):** `uv run python llm_control.py --dry-run --model manual` (no robot, no API);
  `uv run python session.py --model anthropic/claude-sonnet-5.5 --provider claude-on-aws` (all 10 spots, new
  follower, `--id lab_follower2` by default). API key from the `OPENROUTER_API_KEY` environment variable.
- **Voltage:** 12 V.

---

## Lessons across models

1. **Pure PPO on long tasks stalls or hacks the reward.** Lift tipped vials upright to fake a lift; place hovered,
   lifted back up, or parked the vial. Check success videos before trusting a number.
2. **Head starts help short skills, not the long middle.** `--pregrasp` made lift learnable; place head starts
   taught insertion but plateaued at 12 %.
3. **Reward fixes need a fresh run.** Resuming keeps old habits at a learning rate too low to unlearn them.
4. **One seed per run is noisy.** ±6 % is 3 of 50 episodes; place copies varied 0–83 % on the same data.
5. **BC copycat.** With the previous action as input, the copy repeats it instead of looking at the vial. Hide it.
   A clock input (episode progress) fixed "hold still" vs "move on".
6. **VecNormalize shifts inputs.** Its statistics are part of the policy: freeze them when fine-tuning or evaluating.
7. **PPO erodes a BC copy** (80 → 46 %). Residual RL keeps the copy frozen instead.
8. **The teacher caps the copy.** The script places ~50 % of wide scenes, so BC can't do better there.
9. **Fast swings strain the servos.** The sim's 2.94 N m is the real 12 V rating, and the real shoulder lift still
   lags 11–19° on fast swings, at full torque (it stripped its gears on 2026-11-12). The gripper too: real jaw slower and weaker than the early sim.
10. **Brittle to calibration.** 2° of joint error or 1 cm of camera offset cuts place-wide from 67.5 % to 28–32 %; the rack hole allows
    ±7 mm. Every real session lost time to drifting calibration.
11. **Hardware wear.** Full-torque swings (`LEAD` 20°, ~170°/s) wore out the old shoulder-lift gears. Lower `LEAD`
    and set servo-side limits before running again.
12. **Model the robot's real parts.** The policy used the wrist camera mount as a lever and snapped it; the
    self-collision guard exists because of that.
