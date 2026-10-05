# SO-101 RL in MuJoCo

Tutorial notebooks + code for our Sim2Real2Sim project. Background: `docs/project-context.md`.

## Setup (macOS / Linux / Windows)
1. Install uv: https://docs.astral.sh/uv/
2. `uv sync`
3. Open `notebooks/01_scene.ipynb` in VS Code (pick the `.venv` kernel) or run `uv run jupyter lab`.

## Training runs

Laptop: `uv run python train.py --task reach --envs 8 --steps 3e6 --seed 0` (about 5 min on an M-series Mac).

Tasks: `--task reach` (notebook 02), `--task lift` (notebook 03) or `--task place` (notebook 04; lift and place take hours: the lab machine, or a Mac overnight with `caffeinate -i` in front). Algorithm: `--algo ppo` (default) or `--algo sac`.

Lift options: `--pregrasp 0.3` starts 30 % of episodes with the vial already grasped (without it, runs got stuck at reach-and-touch). `--resume runs/<folder>` keeps training that run's policy; `--steps` then counts the extra steps.

Place options: `--pregrasp 0.2 --prehover 0.2` (another 20 % of episodes start holding the vial upright above the target slot). Record every run in `docs/place-ledger.md`.

### Lab workstation (headless Linux)
One-time setup, after copying the repo over (`git clone` or `scp`) and installing uv:
```bash
uv sync                                 # same package versions as everyone else (from uv.lock)
export MUJOCO_GL=egl                    # render on the GPU without a display (add to ~/.bashrc)
uv run python -m so101.checks           # expect four "ok" lines
uv run python -m so101.lift_checks      # expect seven "ok" lines
uv run python -m so101.place_checks     # expect six "ok" lines (~30 s)
```
Start a run:
```bash
tmux new -s train                       # a session that keeps running after you disconnect
uv run python train.py --task lift --envs $(nproc) --steps 5e7 --seed 0 --pregrasp 0.3
```
- Detach (training keeps running): **Ctrl+b**, then **d**. Log out if you like.
- Come back later: `tmux attach -t train`
- Stop a run: **Ctrl+c** in the tmux session. The model is still saved and evaluated, so you can set `--steps` high and stop when the curve flattens.

Outputs land in `runs/<task>_s<seed>_<time>/`: `model.zip` + `vecnormalize.pkl` (keep both), `eval.mp4`, TensorBoard logs, and `checkpoints/` (a saved model every 1M steps).

### Watch a run live
```bash
uv run tensorboard --logdir runs        # then open http://localhost:6006
```
For the lab machine, connect with a tunnel so TensorBoard opens in your laptop's browser:
`ssh -L 6006:localhost:6006 you@lab-machine`, run the tensorboard command there, then open http://localhost:6006 locally.
Key curves: reach → `rollout/ep_rew_mean` rises toward 0 as the arm gets closer. Lift → `rollout/success_rate` (the reward passes 450 per episode once it starts grasping).

## Rules
- The notebooks write `so101/*.py`. Edit the notebook cell, then re-run it; don't edit the `.py` files directly.
- `assets/so101/scene_lightbox.xml` is generated. Don't edit it by hand.
- Interactive 3D view: `uv run python view.py`
