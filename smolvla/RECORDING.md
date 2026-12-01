# Recording teleop demos on follower 1 (for SmolVLA)

Rig: **leader 2** (`lab_leader`) drives **follower 1** (`lab_follower`, Seeed board). Two cameras: the front camera on
its stand and the wrist camera on the blue jaw. The vial dataset `yfshaikh/so101_place_v2` (30 demos, 2026-12-01)
was recorded on exactly this rig, so anything recorded here can be trained alongside it.

## 1. Setup (once per laptop)

```
uv venv ~/smolvla && source ~/smolvla/bin/activate
uv pip install "lerobot[smolvla,dataset,feetech,core-scripts,viz]==0.6.1"
```

Copy the arms' calibration files from this repo (`lift/calibration/`) to where LeRobot looks for them. Skip
`lerobot-calibrate` on these arms: every policy and dataset depends on these exact files.

```
mkdir -p ~/.cache/huggingface/lerobot/calibration/robots/so_follower ~/.cache/huggingface/lerobot/calibration/teleoperators/so_leader
cp lift/calibration/lab_follower.json ~/.cache/huggingface/lerobot/calibration/robots/so_follower/
cp lift/calibration/lab_leader.json   ~/.cache/huggingface/lerobot/calibration/teleoperators/so_leader/
```

## 2. Every session: ports, cameras, camera position

- **Ports.** `lerobot-find-port` (unplug / replug when it asks). On the lab Mac: follower `/dev/tty.usbmodem5B901033001`,
  leader `/dev/tty.usbmodem5B901019411`. Yours may differ.
- **Cameras.** `lerobot-find-cameras opencv`, then look at the saved pictures in `outputs/captured_images/`: front =
  the whole mat from the stand, wrist = the two jaw tips at the top of the picture. The laptop's own camera also gets
  an index; indices can swap after replugging, so check every session.
- **Front camera in the same place.** If it was bumped: `cd lift && uv run python ghost.py --camera <front index>`
  (in the `so101-rl` env) shows the live view over the reference picture `ghost_ref.png`; nudge it until the number
  turns green (< 2 px). Keep the existing reference (no `save`).

## 3. Record

```
source ~/smolvla/bin/activate
lerobot-record \
  --robot.type=so101_follower --robot.id=lab_follower --robot.port=<follower port> \
  --robot.cameras='{front: {type: opencv, index_or_path: <front>, width: 640, height: 480, fps: 30}, wrist: {type: opencv, index_or_path: <wrist>, width: 640, height: 480, fps: 30}}' \
  --teleop.type=so101_leader --teleop.id=lab_leader --teleop.port=<leader port> \
  --dataset.repo_id=<hf user>/<dataset name> --dataset.single_task="<task text>" \
  --dataset.num_episodes=30 --dataset.episode_time_s=40 --dataset.reset_time_s=20 \
  --dataset.push_to_hub=false --display_data=true
```

- Keys: **→** ends an episode early (once the task is done), **←** re-records the current one, **Esc** stops.
- Crashed or stopped early: run the same command with `--resume=true` to keep adding to the same dataset.
- Saved to `~/.cache/huggingface/lerobot/<hf user>/<dataset name>`. Upload:
  `hf upload <hf user>/<dataset name> ~/.cache/huggingface/lerobot/<hf user>/<dataset name> --repo-type=dataset --private`,
  then tag it with the format version (training refuses an untagged dataset):
  `python -c "from huggingface_hub import HfApi; HfApi().create_tag('<hf user>/<dataset name>', tag='v3.0', repo_type='dataset')"`.
  After re-uploading, delete and re-create the tag so it points at the new upload.
- A bad episode you notice later can be dropped with
  `lerobot-edit-dataset --repo_id <hf user>/<dataset name> --new_repo_id <hf user>/<new name> --operation.type delete_episodes --operation.episode_indices "[3, 7]"`.

**Task text.** One fixed sentence per kind of demo, same wording every time; the model is conditioned on it.
Vial: `Pick up the tube and place it upright in the rack` (the existing dataset's wording). Tower of Hanoi:
record **one ring move per episode**, named by ring and pegs, e.g. `Move the small blue ring from the left peg to the
middle peg` (rings: small blue, medium red, large grey; pegs: left / middle / right as seen from the robot). A planner
then chains the moves; a whole game in one episode is too long for this model.

## 4. Important

- **The follower snaps to the leader's pose when recording starts.** Before pressing Enter (and between episodes), hold
  the leader in the same pose the follower is in, close to the usual start pose (arm turned to the side, partly raised;
  copy it from the follower). A big mismatch makes the follower jump hard.
- **Same start pose every episode.** Bring the leader back to it during the reset time.
- **Smooth, deliberate motion.** Steady movements and one clean grasp make the best demos (re-grasps only if the demo
  is about recovering). Grip the object the same way each time. If an episode goes wrong, press ← and redo it; bad demos teach
  the bad motion.
- **Hands out of both camera views** while an episode runs. Move objects only during the reset time.
- **Keep everything else fixed:** the front camera, the wrist camera and its mount, the gripper (as mounted), the mat, the lighting and the background (nothing coming and going on the table). For Hanoi, **keep the base in
  one marked spot** (tape its outline); vary only which rings are where. For the vial, keep the rack in its taped zone.
- **Vary what the model must generalise over:** object positions and orientations spread over the work area, not the
  same spot every time.
- **Wrist roll limit check:** turn the gripper by hand (torque off) past ~±120 deg before a session; nothing should block
  it. If something blocks it, fix that before recording.
- **Watch for overheating:** if a servo gets hot or the arm sags, stop and let it cool. Switch the follower's power off
  when not recording.
- **Log the session:** date, dataset name, number of episodes, anything odd, in `docs/real-ledger.md`.
