# SO-101 RL in MuJoCo

Tutorial notebooks + code for our Sim2Real2Sim project. Background: `docs/project-context.md`.

## Setup (macOS / Linux / Windows)
1. Install uv: https://docs.astral.sh/uv/
2. `uv sync`
3. Open `notebooks/01_scene.ipynb` in VS Code (pick the `.venv` kernel) or run `uv run jupyter lab`.

## Long training runs (lab workstation, headless Linux)
```bash
export MUJOCO_GL=egl          # render without a display
tmux new -s train             # survives SSH disconnects
uv run python train.py --task reach --envs 16 --steps 3e6 --seed 0
```
Outputs land in `runs/<task>_s<seed>_<time>/` (model.zip, vecnormalize.pkl, eval.mp4, TensorBoard logs).
Watch: `uv run tensorboard --logdir runs`.

## Rules
- The notebooks write `so101/*.py`. Edit the notebook cell, then re-run it; don't edit the `.py` files directly.
- `assets/so101/scene_lightbox.xml` is generated. Don't edit it by hand.
- Interactive 3D view: `uv run python view.py`
