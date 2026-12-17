# SO-101 pick-and-place: failure-guided Sim2Real2Sim

CS 6341 Robotics, Group 5, UT Dallas: Joshua Purushothaman, Nazia Shehnaz Joynab, Hammad Omar, Yusuf Shaikh.

An SO-101 arm picks a lying vial up and stands it in a rack. The policy is trained in simulation (MuJoCo) and run on
the real arm. Real failures are logged and replayed in sim, which sorts them: if the policy also fails in sim, we
retrain on scenes like it; if sim places it, the arm's own error caused it, and we fix the calibration or perception.

![The failure-guided Sim2Real2Sim loop](lift_and_place/failure_loop/results/figs/failure_loop_diagram.png)

## Results (through 2026-12-10)

![Real-arm success rate per loop iteration: 13 %, 26 %, 54 %, then 75 % on 12-07; 4 of 12 in the demo session after it](lift_and_place/failure_loop/results/figs/paper/real_arm.png)

**Real arm**, vials placed on the first try. Skipped attempts, hardware stops and retries are left out.

| Period | Policy and setup | Placed |
|---|---|---|
| 10-15 to 10-28 | First place policies, hand calibration | 5 of 38 (13 %) |
| 11-25 to 12-03 | `policy-slow` (base) + gripper check | 10 of 38 (26 %) |
| 12-03 to 12-10 | `policy-C-r2` (failure-guided) + gripper check | 17 of 33 (52 %) |

- `policy-C-r2` day by day: 5 of 9 on 12-03, 8 of 12 on 12-07 (6 of 8 after a calibration fix), and 4 of 12 in the
  demo session on 12-08 and 12-10, when the shoulder-pan horn had moved again and the camera angle had changed.
- By loop iteration (the chart above): 5 of 38, 10 of 38, 7 of 13, then 6 of 8 on 12-07 (13 % to 75 %). The table
  groups the same attempts by policy and adds the 12-08 and 12-10 demo session.
- **Each iteration acted on failures logged on the real arm:** missed grasps led to the gripper check (2), failures
  replayed in sim to the retrained policy and steady check errors to a re-measured jaw tip (3), and a sudden sideways
  error to the shoulder-pan fix (4).
- Not on the chart: 5 of 33 placed from 11-12 to 11-23, between iterations 1 and 2; five attempts on 11-25 with the
  gripper check (4 placed) whose logs don't record their settings; and seven side tests (2 placed: `policy-slow` without
  the check 0 of 3, another copy 0 of 2, the scripted expert 2 of 2). With the five from 11-25, iteration 2 is 14 of 43
  (33 %).
- The two policies ran on different days and scenes, so this is not a paired test (Fisher p = 0.049). On 12-03, the one
  day both ran, they were level: 5 of 10 and 5 of 9.
- **In sim, retraining on real failures (C) did not beat extra random scenes (A) or sim failures (B).** With 5 trained
  copies per condition, all three are equal within the copy-to-copy spread.
- Most real failures (44 of 66 by 12-07) are sim gaps: the policy places those scenes in sim. The gains on the arm came
  mainly from measuring and correcting the arm's error.
- A side comparison, SmolVLA fine-tuned on 50 teleop demos, placed 2 of 2 (2026-11-19).

**What we proposed, and what happened** (the proposal is `annotated-Project_Proposal_Group5.pdf`):

| Proposed | Done | Result |
|---|---|---|
| Run the Sim2Real2Sim loop on a hobby arm with no force sensing and about 150 real trials | About 150 completed first tries, each logged with its scene and outcome | 13 % to 75 % (6 of 8) by 12-07; 4 of 12 in the demo session |
| Three cycles of retraining on real failures | Four rounds, on variations of the failed scenes instead of a fitted density | Round 2's policy (`policy-C-r2`) went on the arm; rounds 3 and 4 were no better |
| Compare random scenes (A), sim failures (B) and real failures (C) at matched sim compute | 5 trained copies each, in sim | On variations of the real failures: A 59.2 %, B 50.0 %, C 57.5 %, equal within the spread |
| 60 real trials per condition, scored by pose error | Not done: A and B never ran on the arm, and trials are scored placed or not | No real-arm comparison of A, B and C |
| Planar pushing | Changed to vial pick-and-place | |

Where the numbers come from:
- Every failure, its cause and its fix: [failures_and_fixes.md](lift_and_place/failure_loop/results/failures_and_fixes.md)
- Every lab session: [docs/real-ledger.md](docs/real-ledger.md)
- Raw logs of every attempt: `lift_and_place/real_runs/` (videos are not in git)
- Charts: `lift_and_place/failure_loop/results/figs/` (the report's and slides' figures are in `paper/`)

## Try it without a robot

Works on macOS, Linux and Windows, on the CPU.

1. Install git and [uv](https://docs.astral.sh/uv/getting-started/installation/):
   `curl -LsSf https://astral.sh/uv/install.sh | sh` (macOS / Linux) or
   `powershell -c "irm https://astral.sh/uv/install.ps1 | iex"` (Windows).
2. Get the code and install everything into `.venv`, with the exact versions in `uv.lock`:
   ```bash
   git clone -b robot-board https://github.com/CS6341-Robotics-Group5/so101-rl.git
   cd so101-rl
   uv sync
   ```
3. Check the install. Each check prints an "ok" line:
   ```bash
   uv run python -m so101.checks           # four "ok"
   uv run python -m so101.lift_checks      # seven "ok"
   uv run python -m so101.place_checks     # eight "ok" (~30 s)
   ```
4. Run the policy from the real arm on a simulated arm, through the same control loop:
   ```bash
   cd lift_and_place
   uv run python real_place.py --sim --episodes 3 --policy policy-C-r2     # 2 of 3 placed on our laptop
   ```
5. Rebuild the real-arm totals and the report's figures from the raw logs:
   ```bash
   uv run python failure_loop/real_progress.py
   uv run python failure_loop/paper_figures.py
   ```

To look at the scene in 3D, run `uv run python view.py` from the repo root. To read the code, start with `so101/` in this
order: `scene.py`, `env.py`, `lift.py`, `place.py`, `imitate.py`.

## Policies

| Policy | What it is | Real arm |
|---|---|---|
| `lift_and_place/policy-slow/` | Base: behaviour clone of a scripted expert on random sim scenes | 10 of 38 with the gripper check |
| `lift_and_place/policy-C-r2/` | Round 2 of the loop: the base recipe plus 1500 demo scenes, half of them around 20 real failures. **The one to run.** | 17 of 33 |
| `lift_and_place/policy-cont/` | Trained for a live camera correction during the motion | Not run |
| SmolVLA | Vision-language-action model fine-tuned on teleop demos: [docs/3-foundation-model/README.md](docs/3-foundation-model/README.md). The model and data are private on Hugging Face | 2 of 2 |
| `lift/policy-tracked/` | Earlier grasp-and-lift policy (PPO), still used by `lift/real.py` | See the ledger, sessions 1 to 4 |

The place policies get 37 numbers (joint angles, the vial's and slot's positions, and so on) and output joint targets.
The network ignores the 6 that repeat its last action, so it uses 31. They never see images.

## Run it on the arm

- **Mac:** [lift_and_place/DEMO_MAC.md](lift_and_place/DEMO_MAC.md)
- **Windows:** [lift_and_place/DEMO_DAY_WINDOWS.md](lift_and_place/DEMO_DAY_WINDOWS.md)
- **In the browser:** `cd lift_and_place && uv run python wizard.py` opens http://127.0.0.1:8765; pick
  **Demo (policy-C-r2)**. It shows where to put the rack and vial, runs the attempt in sim first, and waits for Enter
  before the arm moves.

Arm and camera calibration: [lift/README.md](lift/README.md). Arms: follower 1 = `lab_follower` with leader 1
(`lab_leader1`); follower 2 = `lab_follower2` with `lab_leader`. Their LeRobot calibration backups are in
`lift/calibration/`.

## Make the policies

**Base policy** (behaviour cloning, CPU only): record the scripted pick-and-place, copy it into a network, and keep the
best of a few seeds on validation scenes (seeds 20000+), never on the test scenes. On a Mac, put `caffeinate -i` in
front of long commands to keep it awake.
```bash
cd lift_and_place
uv run python robust_bc.py collect --demos 5000        # ~3600 kept -> demos/place_slow.npz (~1 h)
uv run python robust_bc.py train --seed 0              # copy + score; repeat for seeds 1-2
uv run python robust_bc.py video policy-slow --scene 0 # film the script and the copy
```
PPO fine-tuning after the copy made it worse every time (80 % → 46 %), so it isn't used.

**One round of the loop**, from logged attempts to a retrained copy (needs `demos/place_slow.npz` from above):
```bash
cd lift_and_place
uv run python failure_loop/relabel.py "real_runs/20261207-*" --write     # label each logged attempt
uv run python failure_loop/replay.py "real_runs/20261207-*"              # replay them in sim
uv run python failure_loop/loop.py real_runs/20261207-* --include-borderline --mix 0.5    # retrain (condition C)
uv run python failure_loop/compare.py                                    # score the policies on the same scenes
```
`failure_loop/run_abc.ps1` runs conditions A, B and C in one go on Windows. Training runs up to 2026-11-16 are in
[place-ledger.md](docs/1-real2sim2real/place-ledger.md); the later rounds of the loop are in the real ledger.

**On a Linux lab machine:** MuJoCo runs on the CPU, so set `--workers` to the number of cores (`nproc`). Headless video
needs `sudo apt install libegl1` and `export MUJOCO_GL=egl`. Run long jobs inside `tmux`.

## Folders

| Folder | What |
|---|---|
| `so101/`, `assets/` | The sim: MuJoCo scene, arm model, `PlaceEnv`, the scripted expert, behaviour cloning |
| `lift_and_place/` | The task: policies, `real_place.py` (runs a policy on the arm or in sim), `wizard.py`, `failure_loop/` (failures → sim scenes → retrain), `real_runs/` (every real attempt) |
| `lift/` | Real-arm and camera code both tasks use: `real.py`, `vision.py`, and every calibration file |
| `smolvla/` | SmolVLA training script and recording guide |
| `hardware/print_kit/` | 3D-print files: marker board, Tower of Hanoi |
| `puck/` | One camera-pose file; the sling-puck side task is on the branch `push-t-puck` |
| `docs/` | Project context, ledgers, workspace measurements. Index: [docs/README.md](docs/README.md) |
| `annotated-Project_Proposal_Group5.pdf` | The submitted proposal, annotated |

Other branches: `yusuf-full` has all older work (lift-only PPO, retired policies, side experiments); `push-t-puck` has the
sling-puck side task.

## Known problems

- **The arm's calibration moves.** The shoulder-pan horn has slipped about a tooth more than once, twice after a power
  cut during a run. Do the calibration check at the start of every session.
- **The grip is near the cap**, so the vial can hang low and hit the rack. Fixing it needs new demos and a retrained policy.
- **Wall-camera angle since 12-10:** the gripper check reads the height slightly wrong. The wizard's demo adds
  `--check-dz-offset 0.8` to make up for it; drop that after re-aiming the camera.
- **Two safety checks in `lift/real_checks.py` fail** on one deliberately bad policy: see "Known gaps" in
  [lift/README.md](lift/README.md).

## Rules for changing the code

- `assets/so101/scene_lightbox.xml` is generated by `scene.save_scene()`. Don't edit it by hand.
- `docs/` is in `.gitignore`, so add a new document with `git add -f`.
- After a lab session, add an entry to `docs/real-ledger.md` and commit the new `real_runs/` folders.
