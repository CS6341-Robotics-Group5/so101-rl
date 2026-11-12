# Fine-tune SmolVLA on the 30 teleoperated place demos. Run on the GPU machine (no sudo needed).
#
#   curl -LsSf https://astral.sh/uv/install.sh | sh        # if uv is missing; installs to ~/.local
#   uv venv ~/smolvla && source ~/smolvla/bin/activate
#   uv pip install "lerobot[smolvla]==0.6.1"
#   hf auth login                                           # the dataset is private
#   HF_USER=<your hf username> STEPS=200 bash train.sh      # timing test first; then STEPS=20000
#
# The base model was pre-trained on cameras named camera1-3: front -> camera1, wrist -> camera2, camera3 left empty.
# Out of GPU memory: BATCH=32. No system FFmpeg: VIDEO=pyav.
set -e
: "${HF_USER:?set HF_USER}"
lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --dataset.repo_id="$HF_USER/so101_place" \
  --dataset.video_backend="${VIDEO:-torchcodec}" \
  --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' \
  --policy.empty_cameras=1 \
  --policy.device=cuda \
  --policy.repo_id="$HF_USER/smolvla_so101_place" \
  --batch_size="${BATCH:-64}" \
  --steps="${STEPS:-20000}" \
  --save_freq=5000 \
  --output_dir="outputs/smolvla_place_$(date +%m%d_%H%M)" \
  --job_name=smolvla_place \
  --wandb.enable=false
