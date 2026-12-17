# Direction 3: foundation model (SmolVLA)

Fine-tune a pre-trained vision-language-action model on real teleoperated demos, then collect the next demos where it
fails.

**Arm names (from 2026-11-17):** follower 1 = `lab_follower` ("old follower" below), follower 2 = `lab_follower2`
("new follower"); leader 2 = `lab_leader`; leader 1 arrived 2026-11-17 and pairs with follower 1.

The datasets and models named here are private on Hugging Face (`yfshaikh/...`), so the commands need access to them.

**Latest:** `smolvla_place_f1` placed 2 of 2 on follower 1 (2026-11-19). The gripper and wrist camera changed on 12-01, so 30 new
demos were recorded (`yfshaikh/so101_place_v2`) and a model was trained on them; as of 12-03 it had not been tested on the arm
([real-ledger.md](../real-ledger.md), sessions 19 and 20).

## Status (2026-11-13, updated 11-19)

| Step | State |
|---|---|
| Leader + follower | New pair (session 8). Follower `lab_follower2`, **12 V servos** |
| Teleop demos | **30**, all on the new 12 V follower: tube placed upright in the rack's nearest hole, tube position and heading varied. Front (index 0) and wrist (index 1) cameras, 640×480, 30 fps |
| Dataset | `yfshaikh/so101_place` on Hugging Face (private), LeRobot v3.0, 30 episodes, 18,351 frames |
| Training | Started 2026-11-12 on the lab GPU machine (2× RTX 6000 Ada, GPU 1): `smolvla/train.sh` settings, batch 64, 20k steps planned (~5.8 h at 1.04 s/step), checkpoints every 2,500 steps in `outputs/smolvla_place/checkpoints/`, log `~/smolvla_place.log` |
| Real-arm test | First test 2026-11-13 on the new follower, from the laptop: reaches and grasps, does not place yet (below) |
| **Follower 1 model** | `yfshaikh/smolvla_place_f1` (private): continued from the model above on `yfshaikh/so101_place_f1` (50 demos on follower 1 with leader 1, 2026-11-17, 31,320 frames), 20k steps (5 h 54 min, ended 2026-11-18 19:56). Lab machine: `~/outputs/smolvla_place_f1/`, log `~/smolvla_place_f1.log` |
| **Follower 1 test** | 2026-11-19: **2/2 placed** end to end (below) |

Cameras: SmolVLA's base model expects `camera1-3`; front → camera1, wrist → camera2, camera3 left empty
(`--policy.empty_cameras=1`).

## First real-arm test (2026-11-13, new follower)

Run from the laptop (MacBook Air, model on its GPU) with `lerobot-rollout`. The checkpoint is the last one saved
before training was paused (step not recorded; `ls outputs/smolvla_place/checkpoints/` on the lab machine).

| Start pose | Tube | What happened |
|---|---|---|
| Compact (folded) | none, 10 s dry run | Moved forward, closed on nothing. Ran cleanly |
| Compact | on the mat | Missed the tube and kept retrying |
| The demos' start pose | lengthwise (pointing away from the arm) | Picked it up, but near the top, then missed the hole |
| The demos' start pose | sideways | No grasp: the gripper never turned |

What this says:
- **Start pose matters.** Every demo starts with the arm turned ~68° to the side and partly raised (pan −77..−60°,
  lift −47..−12°, elbow 22..66°). From the compact pose the model is outside what it saw.
- **Too few sideways demos.** The wrist rolled more than 45° in only 11 of the 30 episodes (median 33°).
- **Grip point not consistent enough** in the demos for the model to learn one.
- Motion was not fast: the per-step cap never looked like the limit.

### Running it (laptop)

**Follower 1 (`lab_follower`, model `yfshaikh/smolvla_place_f1`), the current setup:**

1. Rack at the demos' spot. Remove the ArUco sticker from the rack (not in the demos). In the `so101-rl` env,
   `cd lift && uv run python vision.py live --camera 0` (yellow mat outline must sit on the mat, else the camera
   moved), then `uv run python vision.py detect --camera 0` and slide the rack until it prints the near-right corner
   at **19.6 fwd / 8.8 left (±0.3), turned ~1°**. That is demo 0's first frame run through today's `camera.json`; the
   ledger's 23.5 / 8.8 came from an older calibration. "Left" is toward the front camera.
2. Cameras: `lerobot-find-cameras opencv`; 0 = front, 1 = wrist (jaws in its picture in
   `outputs/captured_images/`).
3. Start pose: pose the limp arm by hand near demo 0's start (LeRobot degrees: pan −78, lift −11, elbow 28, wrist
   flex −3, roll 77, gripper 11; demos span pan −88..−67, lift −31..3, elbow 10..44, wrist flex −10..7, roll 75..93,
   gripper 3..16). Or teleop with leader 1 (`--teleop.id=lab_leader1`), which prints the joint values.
4. Tube lying on the mat inside the demo area; target is slot 0 (all demos).
5. Dry run with no tube (`max_relative_target=2`, `--duration=30`: the first ~15 s is model warm-up), then real runs
   (`max_relative_target=5`, `--duration=45`). Hand on the power.

```
source ~/smolvla/bin/activate
lerobot-rollout --strategy.type=base --policy.path=yfshaikh/smolvla_place_f1 \
  --robot.type=so101_follower --robot.id=lab_follower --robot.port=/dev/tty.usbmodem5A7A0563651 \
  --robot.cameras='{front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}, wrist: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30}}' \
  --robot.max_relative_target=5 \
  --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' \
  --task="Pick up the tube and place it upright in the rack" \
  --duration=45 --display_data=true
```

Don't run `lerobot-calibrate` on `lab_follower` or `lab_leader1`: the model learned their joint numbers.
Uploading a new checkpoint (lab machine; the output dir has no timestamp if `train.sh` predates the stamp):
`hf upload yfshaikh/smolvla_place_f1 ~/outputs/smolvla_place_f1/checkpoints/last/pretrained_model --private`.

**Follower 2 (`lab_follower2`, model `yfshaikh/smolvla_so101_place`), first setup:**

```
uv venv ~/smolvla && source ~/smolvla/bin/activate
uv pip install "lerobot[smolvla,dataset,feetech,core-scripts,viz]==0.6.1"
hf auth login
lerobot-find-cameras            # today: 0 = front, 1 = wrist, 2 = the laptop's own camera

lerobot-rollout \
  --strategy.type=base \
  --policy.path=yfshaikh/smolvla_so101_place \
  --robot.type=so101_follower --robot.id=lab_follower2 \
  --robot.port=/dev/tty.usbmodem5B901033001 \
  --robot.cameras='{front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}, wrist: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30}}' \
  --robot.max_relative_target=5 \
  --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' \
  --task="Pick up the tube and place it upright in the rack" \
  --duration=45 --display_data=true
```

- Model: uploaded from the lab machine with
  `hf upload yfshaikh/smolvla_so101_place outputs/smolvla_place/checkpoints/last/pretrained_model --private`.
- Safeguards: `max_relative_target` caps each joint's target at 5° per step (use 2 and `--duration=10` with no tube
  for a dry run); LeRobot limits the gripper to 50 % torque; a hand on the power switch. The arm joints have no
  torque limit yet.
- The task sentence must match the demos'. Don't recalibrate `lab_follower2`: the model learned its joint numbers.
- At the end of `--duration` LeRobot returns the arm to where it started.
- The demos are on the laptop: `~/.cache/huggingface/lerobot/yusuf/so101_place_20261110_133722/` (one video per
  camera with all 30 episodes; episode 0 is the first 20.8 s). Replay one with
  `lerobot-replay --robot.type=so101_follower --robot.id=lab_follower2 --robot.port=... --dataset.repo_id=yusuf/so101_place_20261110_133722 --dataset.episode=0`.

## Follower 1 test (2026-11-19)

Model `yfshaikh/smolvla_place_f1`, started by hand near the demos' start pose, rack realigned to the demos (below),
`max_relative_target=5`, 45 s.

| Tube | What happened |
|---|---|
| none, 10 s dry run (cap 2) | Barely moved: the first inference on the Mac (MPS) takes ~15 s, so only one step ran |
| none, 30 s dry run (cap 2) | Reached toward a spot, closed, turned toward the rack |
| ~23 fwd / −4 left, lengthwise (cap away), as in demo 0 | **Placed**, slot 0; grasped mid-tube |
| Another spot, tube angled | **Placed**. The wrist did not roll all the way to the tube's angle; the tube still fell between the jaws and was turned straight by the closing jaws (some luck) |

### Why this policy is not hurt by camera or joint calibration, and the RL policies are

| | RL policies (`lift/`, `lift_and_place/`) | SmolVLA |
|---|---|---|
| Trained in | Simulation: true positions in metres, true joint angles | Real demos on this arm, with this camera |
| Sees the tube as | A position in metres, computed from the camera via `camera.json` | Raw pixels from the front and wrist cameras |
| Commands | Sim joint angles, converted to the real arm through `real_cal.json` / `touch` | This arm's own LeRobot joint numbers, as recorded in the demos |
| Camera calibration error | Becomes a tube-position error (1–3 cm measured, session 13) | Not used: pixels go straight to joint commands |
| Joint offset error | The tip lands somewhere else than the sim says (2–4 cm before `touch`) | Same offset in the demos and at rollout, so it cancels |

The RL policies are only as good as two conversions: camera → metres and sim angles → real joints. Every error in
either one is a miss on the real arm, and those errors change with pose and position, so no single correction
removes them (session 13). SmolVLA never makes either conversion: it learned "this image → these joint numbers"
on the same camera and the same arm, so whatever is off in their calibration was already off in every demo.

What it needs instead: nothing may change between the demos and the rollout. Moving the camera or the rack, or
re-running `lerobot-calibrate`, breaks it the way a calibration error breaks the RL policies. The cost is data: 50
teleop demos per arm and setup, where the RL policies train in sim for free.

## Next steps

1. ~~Record 50 demos on follower 1 and continue training~~ (done: `smolvla_place_f1`, 2/2 placed).
2. Test more fixed tube spots (sideways, near the edges of the demo area) and log each one; the wrist roll falling
   short of the tube's angle is the first weakness to watch.
3. Add torque / current limits on the arm joints before longer runs.

## Stopping and resuming training (lab machine)

```
tail -3 ~/smolvla_place.log; ls outputs/smolvla_place/checkpoints/    # where it is
pkill -f lerobot-train                                                  # stop (keeps saved checkpoints)
source ~/smolvla/bin/activate
CUDA_VISIBLE_DEVICES=1 nohup lerobot-train \
  --config_path=outputs/smolvla_place/checkpoints/last/pretrained_model/train_config.json \
  --resume=true > ~/smolvla_place.log 2>&1 &
```

## Using it on the other arm

The demos and the policy are tied to the new 12 V follower: its calibration (joint numbers) and its wrist camera
view. The old follower (`lab_follower`) has its own calibration, a replaced elbow and a different wrist camera
mount, so expect the policy to do worse there. Try the checkpoint first; then record 10–20 demos on the old arm and
continue training from the checkpoint on old + new demos (no need to start over). If the wrist view keeps failing,
train front camera only.
