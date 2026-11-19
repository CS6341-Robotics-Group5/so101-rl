# SO-101 pick-and-place: sim-to-real

Pick a lying vial up and stand it in a rack with an SO-101 arm. Background: `docs/project-context.md`.
Everything older (lift-only PPO, retired policies, side experiments) is on the branch `yusuf-full`.

## Two policies, one task

| | SmolVLA (foundation model) | `policy-slow` (trained in sim) |
|---|---|---|
| What | Vision-language-action model fine-tuned on 50 teleop demos | Behaviour clone of a scripted expert in MuJoCo (37 numbers in, joint targets out) |
| Real arm (follower 1) | **2/2 placed** (2026-11-19) | grasps ~3 cm left of the vial, no place yet |
| Needs | the cameras and arm exactly as in the demos | camera + joint calibration (`lift/camera.json`, `lift/real_cal.json`) |
| Improve it with | more demos where it fails | RL / Fail2Sim in sim: `lift_and_place/failure_loop/` |
| Start here | [docs/3-foundation-model/README.md](docs/3-foundation-model/README.md) | this README, then `lift_and_place/policy-slow/README.md` |

**Why policy-slow misses on the real arm (2026-11-19):** it gets the vial's position in robot coordinates and
moves there through the arm's joint angles. In the grasp pose (arm stretched, wrist rolled ~160°) the cheap servos
and hand calibration put the jaws ~3 cm from where the model thinks they are. Both cameras agree with a tape
measure to ~1.5 cm, so it isn't the cameras. The fix in progress: measure the vial from the **wrist camera**
(ArUco markers taped on the cap, `lift/vial_markers.png`, `lift/vial_cap_strips.png`) close to the grasp, so the
error cancels; this needs a wrist camera mount tilted to see the cap during the grasp, then retraining policy-slow
with the vial measured from the jaw. Full lab history: [docs/real-ledger.md](docs/real-ledger.md).

## Folders

| Folder | What |
|---|---|
| `so101/`, `assets/` | The sim: MuJoCo scene, arm model, `PlaceEnv`, the scripted expert, behaviour cloning |
| `lift_and_place/` | `policy-slow/`, `robust_bc.py` (make it), `tracked_place.py` (sim with the real arm's view), `real_place.py` (run it on the arm), `failure_loop/` (real failures → sim scenes → retrain), `real_runs/` (every real attempt) |
| `lift/` | Real-arm and camera code both use: `real.py` (connection, calibration, 60 Hz loop), `vision.py` (cameras, ArUco), plus every calibration file. Setup and calibration steps: [lift/README.md](lift/README.md) |
| `smolvla/` | SmolVLA training script |
| `docs/` | Project context, workspace measurements, lab ledger, the place training ledger |

Arms: follower 1 = `lab_follower` + leader 1 (`lab_leader1`); follower 2 = `lab_follower2` + `lab_leader`.
LeRobot calibration backups for all four are in `lift/calibration/`.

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

## Making the policies

**Place** (`lift_and_place/`, behaviour cloning, CPU only): record the hand-written pick-and-place at its own speed, copy it into a network, keep the best of a few seeds on validation scenes (seeds 20000+), never on the test scenes. This is how `policy-slow/` was made:
```bash
cd lift_and_place
caffeinate -i uv run python robust_bc.py collect --demos 5000        # ~3600 kept -> demos/place_slow.npz (~1 h)
uv run python robust_bc.py train --seed 0                            # copy + score; repeat for seeds 1-2
uv run python robust_bc.py video policy-slow --scene 0               # film the script and the copy
```
No RL after the copy: every PPO fine-tune of a copy made it worse (80 % → 46 %). To improve the policy from its failures, use `lift_and_place/failure_loop/` (the project's experiment). Record every run in `docs/1-real2sim2real/place-ledger.md`.

**Run policy-slow on the real arm** (follower 1, from `lift_and_place/`; calibration and camera checks first, see
[lift/README.md](lift/README.md)). Vial on bare mat (not on tape), cap markers on, rack anywhere on the left half:
```bash
uv run python real_place.py --port /dev/tty.usbmodem5A7A0563651 --camera 0 --dry-run            # sim arm, real cameras
uv run python real_place.py --port /dev/tty.usbmodem5A7A0563651 --camera 0 --taught --vial-look # real
```
`--sim --episodes 20` runs the same loop on a sim arm. Every real attempt is logged to `real_runs/<time>/`.

### Long runs on the lab machine (Linux)
The physics (MuJoCo) runs on the CPU, one process per worker, and that is most of the time; set `--workers` / `--envs` to the number of cores (`nproc`). Headless video needs `sudo apt install libegl1` and `export MUJOCO_GL=egl`.
```bash
tmux new -s train                       # a session that keeps running after you disconnect
uv run python robust_bc.py collect --demos 5000 --workers $(nproc)
```
- Detach (it keeps running): **Ctrl+b**, then **d**. Come back: `tmux attach -t train`.

## Rules
- `so101/*.py` are plain modules: edit them directly. (They were first written from notebooks, removed 2026-11-13; see git history.)
- `assets/so101/scene_lightbox.xml` is generated by `scene.save_scene()`. Don't edit it by hand.
- Interactive 3D view: `uv run python view.py` (repo root)
