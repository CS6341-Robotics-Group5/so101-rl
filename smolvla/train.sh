# Fine-tune SmolVLA on the 30 teleoperated place demos. Run on the GPU machine (no sudo needed).
#
#   curl -LsSf https://astral.sh/uv/install.sh | sh        # if uv is missing; installs to ~/.local
#   uv venv ~/smolvla && source ~/smolvla/bin/activate
#   uv pip install "lerobot[smolvla]==0.6.1"
#   hf auth login                                           # the dataset is private
#   HF_USER=<your hf username> STEPS=200 bash train.sh      # timing test first; then STEPS=20000
#
# Follower 1's 50 demos (2026-11-17), starting from the model trained on follower 2's 30:
#   HF_USER=<user> DATASET=so101_place_f1 BASE=<user>/smolvla_so101_place NAME=smolvla_place_f1 bash train.sh
#
# The base model was pre-trained on cameras named camera1-3: front -> camera1, wrist -> camera2, camera3 left empty.
# Out of GPU memory: BATCH=32. No system FFmpeg: VIDEO=pyav.
set -e
: "${HF_USER:?set HF_USER}"
lerobot-train \
  --policy.path="${BASE:-lerobot/smolvla_base}" \
  --dataset.repo_id="$HF_USER/${DATASET:-so101_place}" \
  --dataset.video_backend="${VIDEO:-torchcodec}" \
  --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' \
  --policy.empty_cameras=1 \
  --policy.device=cuda \
  --policy.repo_id="$HF_USER/${NAME:-smolvla_so101_place}" \
  --policy.push_to_hub=false \
  --batch_size="${BATCH:-64}" \
  --steps="${STEPS:-20000}" \
  --save_freq=2500 \
  --output_dir="outputs/${NAME:-smolvla_place}_$(date +%m%d_%H%M)" \
  --job_name="${NAME:-smolvla_place}" \
  --wandb.enable=false
