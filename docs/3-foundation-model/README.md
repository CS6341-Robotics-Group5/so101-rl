# Direction 3: foundation model (SmolVLA)

Fine-tune a pre-trained vision-language-action model on real teleoperated demos, then collect the next demos where it
fails. Plan and comparison with the other directions: [../directions.md](../directions.md).

**Arm names (from 2026-11-17):** follower 1 = `lab_follower` ("old follower" below), follower 2 = `lab_follower2`
("new follower"); leader 2 = `lab_leader`; leader 1 arrived 2026-11-17 and pairs with follower 1.

## Status (2026-11-13)

| Step | State |
|---|---|
| Leader + follower | New pair (session 8). Follower `lab_follower2`, **12 V servos** |
| Teleop demos | **30**, all on the new 12 V follower: tube placed upright in the rack's nearest hole, tube position and heading varied. Front (index 0) and wrist (index 1) cameras, 640×480, 30 fps |
| Dataset | `yfshaikh/so101_place` on Hugging Face (private), LeRobot v3.0, 30 episodes, 18,351 frames |
| Training | Started 2026-11-12 on the lab GPU machine (2× RTX 6000 Ada, GPU 1): `smolvla/train.sh` settings, batch 64, 20k steps planned (~5.8 h at 1.04 s/step), checkpoints every 2,500 steps in `outputs/smolvla_place/checkpoints/`, log `~/smolvla_place.log` |
| Real-arm test | First test 2026-11-13 on the new follower, from the laptop: reaches and grasps, does not place yet (below) |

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

## Next steps

1. Record a new set on the **old follower** (`lab_follower`), once its shoulder-lift servo is replaced: 50 or more
   demos, at least half with the tube sideways or angled, the same grip point (mid-tube) every time, every episode
   from the pose the policy will be started from, cameras fixed.
2. Continue training from the current checkpoint on the new demos (no need to start over), and note the step count.
3. Add torque / current limits on the arm joints before longer runs.
4. Test on fixed tube spots and log each attempt, so failures can guide the next demos.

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
