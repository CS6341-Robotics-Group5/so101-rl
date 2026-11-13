# Direction 3: foundation model (SmolVLA)

Fine-tune a pre-trained vision-language-action model on real teleoperated demos, then collect the next demos where it
fails. Plan and comparison with the other directions: [../directions.md](../directions.md).

## Status (2026-11-12)

| Step | State |
|---|---|
| Leader + follower | New pair (session 8). Follower `lab_follower2`, **12 V servos** |
| Teleop demos | **30**, all on the new 12 V follower: tube placed upright in the rack's nearest hole, tube position and heading varied. Front (index 0) and wrist (index 1) cameras, 640×480, 30 fps |
| Dataset | `yfshaikh/so101_place` on Hugging Face (private), LeRobot v3.0, 30 episodes, 18,351 frames |
| Training | Started 2026-11-12 on the lab GPU machine (2× RTX 6000 Ada, GPU 1): `smolvla/train.sh` settings, batch 64, 20k steps planned (~5.8 h at 1.04 s/step), checkpoints every 2,500 steps in `outputs/smolvla_place/checkpoints/`, log `~/smolvla_place.log` |
| Real-arm test | Not yet |

Cameras: SmolVLA's base model expects `camera1-3`; front → camera1, wrist → camera2, camera3 left empty
(`--policy.empty_cameras=1`).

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
view. The old follower (`lab_follower`, 7.4 V) has its own calibration, a replaced elbow and a different wrist camera
mount, so expect the policy to do worse there. Try the checkpoint first; then record 10–20 demos on the old arm and
continue training from the checkpoint on old + new demos (no need to start over). If the wrist view keeps failing,
train front camera only.
