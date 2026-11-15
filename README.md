# SO-101 RL in MuJoCo

Code for our Sim2Real2Sim project. Background: `docs/project-context.md`.

One `.venv` for everything (`uv sync` at the repo root). The sim code is shared; each task folder has its own scripts and policies. `cd` into a task folder before running its scripts:

| Folder | What | Start here |
|---|---|---|
| `so101/`, `assets/` | The shared sim: the MuJoCo scene, the arm model, `LiftEnv`, `PlaceEnv`, the hand-written script and behaviour cloning. `uv sync` installs `so101` into `.venv`, so `from so101 import ...` works from any folder | this README |
| `lift_and_place/` | Pick a vial up and place it in the rack. `policy-slow/` is the policy to use (76 % on the real-arm path in sim); `real_place.py` runs it | this README |
| [`lift/`](lift/README.md) | Grasp-and-lift only (`policy-tracked/`), plus the real-arm code both tasks use: `real.py` (arm connection, calibration, the 60 Hz loop), `vision.py` (camera), the calibration files | `lift/README.md` |

`docs/` (project context, ledgers, specs) is shared. For the physical setup: [docs/workspace.md](docs/workspace.md) (measurements), [docs/real-ledger.md](docs/real-ledger.md) (lab sessions), and [`share/so101_lightbox.py`](share/so101_lightbox.py), a standalone MuJoCo scene of the lightbox with the arm, to give to anyone starting their own sim (`pip install mujoco && python share/so101_lightbox.py`).

## Setup (macOS / Linux / Windows)
1. Install git and uv (https://docs.astral.sh/uv/getting-started/installation/):
   `curl -LsSf https://astral.sh/uv/install.sh | sh` (macOS / Linux) or
   `powershell -c "irm https://astral.sh/uv/install.ps1 | iex"` (Windows).
2. Get the code and install everything (Python 3.11+, MuJoCo, PyTorch, SB3) into `.venv`, with the exact versions in `uv.lock`:
   ```bash
   git clone <repo-url> so101-rl && cd so101-rl
   uv sync
   ```
3. Check the install (each prints "ok" lines; the place checks take ~30 s):
   ```bash
   uv run python -m so101.checks           # four "ok"
   uv run python -m so101.lift_checks      # seven "ok"
   uv run python -m so101.place_checks     # eight "ok"
   ```
4. Read `so101/` in this order: `scene.py`, `env.py`, `lift.py`, `place.py`, `imitate.py`.

## Training runs (lift_and_place)

Run these from `lift_and_place/`; runs land in `lift_and_place/runs/`. Laptop: `uv run python train.py --task reach --envs 8 --steps 3e6 --seed 0` (about 5 min on an M-series Mac).

Tasks: `--task reach`, `--task lift` or `--task place` (lift and place take hours: the lab machine, or a Mac overnight with `caffeinate -i` in front). Algorithm: `--algo ppo` (default) or `--algo sac`.

Lift options: `--pregrasp 0.3` starts 30 % of episodes with the vial already grasped (without it, runs got stuck at reach-and-touch). `--resume runs/<folder>` keeps training that run's policy; `--steps` then counts the extra steps.

Place, the recipe that works (place-v2 in `lift_and_place/policy/`: 94 % on the test scenes, 77.5 % with what the real arm knows): record the hand-written pick-and-place and copy it (behaviour cloning). Train a few seeds and keep the one that scores best on validation scenes (seeds 20000+), never on the test scenes.
```bash
uv run python -m so101.imitate --demos 3000      # ~2270 successful demos -> demos/place.npz (~20 min)
uv run python train.py --task place --envs 8 --steps 1e7 --seed 0 --bc demos/place.npz
```
The copy is saved as `bc_model.zip` + `bc_vecnormalize.pkl` in the run folder before PPO starts, and its real test is printed. So far the PPO fine-tune only makes it worse (80 % → 46 %), so the copy is the policy. Without `--bc`, `--prescript 0.4` starts 40 % of episodes partway through the hand-written pick-and-place (reward alone; stalled at 12 %). Record every run in `docs/1-real2sim2real/place-ledger.md`.

### GPU machine (Linux + NVIDIA, e.g. the lab workstation)
What the GPU does here: it trains the policy network (`--device cuda`) and renders the eval videos without a display (`MUJOCO_GL=egl`).
The physics (MuJoCo) always runs on the CPU, one process per `--envs`, and that is most of the time. So set `--envs` to the number of CPU cores; the GPU adds a modest speed-up at best (the policy is a small 2×64 network).

One-time setup:
```bash
nvidia-smi                              # the NVIDIA driver must be installed; this lists the GPU
sudo apt install libegl1 tmux           # EGL for headless rendering; tmux to keep runs alive
uv sync                                 # on Linux this installs PyTorch with CUDA
uv run python -c "import torch; print(torch.cuda.is_available())"    # expect True
echo 'export MUJOCO_GL=egl' >> ~/.bashrc && source ~/.bashrc
uv run python -m so101.place_checks     # expect eight "ok" lines
```
If `torch.cuda.is_available()` prints False, the driver is missing or too old for the installed PyTorch; update the driver (`nvidia-smi` shows the highest CUDA it supports).

Start a run:
```bash
tmux new -s train                       # a session that keeps running after you disconnect
uv run python -m so101.imitate --demos 3000 && uv run python train.py --task place --envs $(nproc) --steps 1e7 --seed 0 --bc demos/place.npz --device cuda
```
- Detach (training keeps running): **Ctrl+b**, then **d**. Log out if you like.
- Come back later: `tmux attach -t train`
- Stop a run: **Ctrl+c** in the tmux session. The model is still saved and evaluated, so you can set `--steps` high and stop when the curve flattens.
- `--resume runs/<folder>` works across machines and devices: copy the run folder over and add `--device cuda`.

On a Mac, `--device mps` uses the Apple GPU, but for a network this small the CPU default is usually as fast or faster.

Outputs land in `runs/<task>_s<seed>_<time>/`: `model.zip` + `vecnormalize.pkl` (keep both), `eval.mp4`, TensorBoard logs, and `checkpoints/` (a saved model every 1M steps).

### Watch a run live
```bash
uv run tensorboard --logdir runs        # then open http://localhost:6006
```
For the lab machine, connect with a tunnel so TensorBoard opens in your laptop's browser:
`ssh -L 6006:localhost:6006 you@lab-machine`, run the tensorboard command there, then open http://localhost:6006 locally.
Key curves: reach → `rollout/ep_rew_mean` rises toward 0 as the arm gets closer. Lift → `rollout/success_rate` (the reward passes 450 per episode once it starts grasping).

## Rules
- `so101/*.py` are plain modules: edit them directly. (They were first written from notebooks, removed 2026-11-13; see git history.)
- `assets/so101/scene_lightbox.xml` is generated by `scene.save_scene()`. Don't edit it by hand.
- Interactive 3D view: `uv run python view.py` (repo root)
