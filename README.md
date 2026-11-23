# SO-101 pick-and-place: sim-to-real

Pick a lying vial up and stand it in a rack with an SO-101 arm. Background: `docs/project-context.md`.
Everything older (lift-only PPO, retired policies, side experiments) is on the branch `yusuf-full`.

## Two policies, one task

| | SmolVLA (foundation model) | `policy-slow` (trained in sim) |
|---|---|---|
| What | Vision-language-action model fine-tuned on 50 teleop demos | Behaviour clone of a scripted expert in MuJoCo (37 numbers in, joint targets out) |
| Real arm (follower 1) | **2/2 placed** (2026-11-19) | **4 placed** on 2026-11-22 with the taught slot; 0/5 that afternoon with the rack look (fixes since: see below) |
| Needs | the cameras and arm exactly as in the demos | camera + joint calibration (`lift/camera.json`, `lift/real_cal.json`) |
| Improve it with | more demos where it fails | RL / Fail2Sim in sim: `lift_and_place/failure_loop/` |
| Start here | [docs/3-foundation-model/README.md](docs/3-foundation-model/README.md) | this README, then `lift_and_place/policy-slow/README.md` |

## Handover: where policy-slow stands (2026-11-23)

**Works on the real arm**
- Grasp, lift, carry, upright, release into the slot: 4 placements on 2026-11-22 with the slot taught by hand.
- Rack found by the wrist camera from its marker (id 1, 4 cm, over slot 3), no teaching: 0.3 / −0.8 cm vs the hand teach.
- Vial found by the wall camera (its cap markers, else the most vial-like blob on the mat), refined by one wrist look.
- The browser wizard (below) runs all of it, with a check of what was found before the arm grabs.

**Fixed but not yet tried on the arm**
- The jaw creeping open while holding (`HELD_JAW_SHIFT` in `real_place.py`): the likely cause of the afternoon's slips.
- The wall camera's vial detector on live runs (checked on that day's saved frames only).

**Known problems**
- **The grasp aim is off 1–3 cm, and by a different amount on each part of the mat.** The cheap servos and hand
  calibration put the jaws away from where the joint angles say. `--tip-dz` / `--vial-shift` (defaults
  `2 -1` / `-2 1` cm) were tuned with the vial on the robot's right; with it on the robot's left, grasps missed. Tune per area,
  or better, replace them with a measurement (next steps).
- The rack marker has no white margin and is missed when the view cuts it: reprint it with ~1 cm white around.
- The wall camera can't always tell the cap end: set the cap direction in the wizard.
- The moving jaw was re-seated 66° off; the software offset leaves only ~0.6 rad of opening. Re-seat it a few teeth.

**Next steps, most valuable first**
1. Lab: runs with the vial on both halves of the mat, to test the jaw fix and see how the aim error varies.
2. Measure the aim error instead of tuning it: a last wrist look just before the grasp and the release, with the jaws
   and the vial (or the slot) in one image, corrected by their offset.
3. Or have the wall camera measure the arm itself: marker shells on each link
   ([FidEx](https://github.com/cameronosmith/FiducialExoskeletons), designed for the SO-100; fit on our arm unverified).

Every session's details, failures and fixes: [docs/real-ledger.md](docs/real-ledger.md) (Sessions 14–15 for the latest).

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

**Run policy-slow on the real arm: use the wizard** (follower 1; arm and joint calibration as in
[lift/README.md](lift/README.md)):
```bash
cd lift_and_place && uv run python wizard.py        # opens http://127.0.0.1:8765
```
1. **Set up:** tick the checklist (arm powered, wall camera = 0, wrist camera = 1, rack marker id 1 over slot 3, vial
   with its cap markers on the mat). Both cameras show live; if the yellow mat outline is off the mat, use
   **Calibrate the wall camera** (drag 4 dots onto the mat corners, Solve, Save).
2. **Choose:** **Run the policy** and set the **cap direction** (the camera can't always tell which end is the cap).
3. **Run:** answer the big question box (Enter / y / n / s). The arm looks at the rack and the vial with the wrist
   camera, a sim preview runs, then it shows what it found and waits for Enter before grabbing.

The same as a command (what the wizard builds): `uv run python real_place.py --port /dev/tty.usbmodem5A7A0563651
--camera 0 --vial-look --rack-look --wrist-vial --cap 0`. Every real attempt is logged to `real_runs/<time>/`; `--sim
--episodes 20` runs the same loop on a sim arm. What each piece does and why: the docstrings in `real_place.py`.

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
