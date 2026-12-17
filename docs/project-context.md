# Project Context: Failure-Guided Sim2Real2Sim on the SO-101

Group 5, UT Dallas: Joshua Purushothaman, Nazia Shehnaz Joynab, Hammad Omar, Yusuf Shaikh.

This file records what we proposed and the early decisions (September and October). For the results, see the
[main README](../README.md).

**What changed by the end of the project (2026-12):**
- **Task:** vial pick-and-place, not planar pushing.
- **Policy:** behaviour cloning of a scripted expert in MuJoCo, not RL. PPO from scratch reached 12 % on the place task in sim.
- **Arm:** we also got leader arms, so SmolVLA was fine-tuned on teleop demos as a side comparison.
- **Loop:** real failures are replayed in sim first and sorted. Only those the policy also makes in sim, always or sometimes,
  go into retraining, as variations of the failed scene instead of a fitted density model. Four rounds instead of three.
- **Evaluation:** placed or not, instead of final pose error, on 71 real attempts with the gripper check (about 150 in all). Conditions A, B and C were compared in sim only.
  The planned 60 paired real trials per condition were not run.
- **Code:** the notebooks became plain modules in `so101/`.

---

## 1. Proposal (summary of the submitted version)

**Problem.** Policies trained in simulation can fail on hardware in ways the simulator never shows. Uniform domain randomization (DR) spends most of its samples on scenes the policy already handles, so the configurations that fail on hardware stay rare in training. Sim2Real2Sim closes this gap by feeding real-world outcomes back into the simulator's training distribution. Existing work assumes cheap real trials and research-grade arms with force sensing. **We ask whether the loop still works on a hobby-grade arm with a lot of backlash, no force feedback, and only ~150 real trials over a semester.** Updating the training distribution is fully automatic. Scene resets are manual.

**Approach (application-oriented).** Apply Sim2Real2Sim (Chang & Padir [1]) to a new platform and data regime, following the closely related failure-driven approach of Fail2Progress [2]: log real-world failure states, then generate matching simulation environments for retraining.

**Proposed task: planar pushing.** The SO-101 pushes one of six rigid objects from a random start pose to a target pose. This keeps the unreliable gripper out of the critical path and gives a continuous outcome (final pose error) instead of pass/fail.

**Loop.**
1. Train a policy in MuJoCo under uniform DR.
2. Deploy it on the physical SO-101 and log each trial's scene parameters and outcome.
3. Fit a density model to the failing configurations.
4. Sample the next training round from a fixed mixture of the uniform sampler and the failure density.
5. Repeat for 3 cycles.

**What gets adapted.** Only *observable* scene factors: object start pose, goal pose, object identity, approach direction, clutter. Dynamics (friction, joint damping, actuator delay) stay uniformly randomized throughout, because without force sensing we can't reliably blame a real failure on them.

**Simulation.** MuJoCo, with an SO-101 model converted from URDF to MJCF, then tuned (corrected inertials, convex-decomposed collision meshes). We chose MuJoCo over Isaac Lab because the policy is state-based (no high-fidelity rendering needed) and runs on CPU, so team members without GPUs can develop. MJX is the fallback if we need more simulation speed.

**Evaluation.**
- Primary metric: final object pose error (position and orientation) on held-out start/goal configurations that never enter the failure log.
- Continuous rather than binary, because at 60 trials per condition a binary metric only resolves differences of ~15–20 percentage points.
- Three conditions at matched sim compute:
  - **A.** Uniform DR (baseline)
  - **B.** Adaptation guided by failures observed *in simulation*
  - **C.** Adaptation guided by failures observed *on hardware*
- B is essential. Without it, C beating A could just mean "trained on a harder distribution". B vs C isolates the value of real data.
- Budget: 60 eval trials per condition, plus ~150 trials across the 3 collection cycles. Conditions are run in randomized, interleaved blocks within sessions so method isn't confounded with hardware wear. Report pose error vs real trials consumed, with confidence intervals.

---

## 2. Decisions since the proposal

| Decision | Status |
|---|---|
| RL (not imitation learning) in MuJoCo | Decided |
| **RL stack: Gymnasium env + Stable-Baselines3** (PPO for reach, SAC for manipulation). A hand-written CleanRL-style PPO is a stretch goal if time allows. | Decided |
| **CPU MuJoCo now, built to switch to GPU (MJX / MuJoCo Warp) later.** Rewards and observations are pure numpy functions of the sim state (easy to port to `jax.numpy`). The scene always loads the maximum number of objects and parks unused ones off-table, so its structure is fixed. Switch when the task works in sim and the experiment grid (3 conditions × 3 cycles × 3–5 seeds ≈ 25–45 runs) becomes the bottleneck. | Decided |
| **Compute split:** notebooks (scene building, rewards, short trainings, videos) run on CPU laptops. Long headless runs go through `train.py` on the RHEL lab workstation (NVIDIA Ada GPU; `MUJOCO_GL=egl`, run inside `tmux`). | Decided |
| SO-101 model: start from **MuJoCo Menagerie `robotstudio_so101`**, `so101.xml` (derived from TheRobotStudio's `so101_new_calib`, which matches LeRobot's calibration convention; adds primitive collision geoms). Servo parameters (damping, friction loss, armature) came from Open Duck Mini, not SO-101 measurements, so randomize them and consider system identification later. | Decided |
| **State-based policy + separate real-world detector** (overhead camera, ArUco / color markers → object pose on the table). The policy never sees pixels. | Decided |
| Deliver the work as **Jupyter notebook tutorials**, one per stage, written for readers who know ML but are new to robotics/RL. Reusable code is saved from the notebooks into a small `so101/` package. | Decided |
| The project may cover **more than one task** | Decided |
| The **Sim2Real2Sim / Fail2Progress-style failure loop is automated**: real failures are logged and automatically turned into new training scene distributions | Decided (it's the core of the proposal) |
| Task order: **timeboxed vial-first**. Scene + reach, then ~2 weeks on vial grasp-and-lift in sim, then decide: continue to rack placement, or switch to pushing | Decided (see §3) |

### Hardware we already have

The workspace from NVIDIA's *Sim-to-Real SO-101* course (https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/index.html). That course uses teleop plus imitation learning (GR00T) in Isaac Sim. **We reuse the hardware, not the method.**

- SO-101 follower arm with a wrist camera (no leader arm)
- White foam-board lightbox, ~76 × 51 × 51 cm (W × H × D), with an LED light
- Logitech C920 external camera: 40 cm high, 27 cm from the back of the robot to the lens, tilted 45° down (course text; NVIDIA's sim differs, see below). Logitech lists the C920's 78° as its *diagonal* FOV, though the course calls it horizontal
- Black EVA foam mat (non-slip surface)
- 50 ml clear screw-cap vials (1–4) and a yellow 3D-printed vial rack (sits on the left side)

**We have only the follower arm (no leader arm).** That rules out collecting teleop demos, which is one more reason for RL over imitation learning. Real-world resets stay manual.

### Workspace measurements (taken from NVIDIA's Isaac Sim scene)

Source: `isaac-sim/Sim-to-Real-SO-101-Workshop`, files `tasks/task_env_cfg.py`, `tasks/vials_to_rack_env_cfg.py`, `assets/so101.py`, and the USD assets. NVIDIA tuned their sim to match this same physical setup, so these are good starting values. **Verify the ⚠ rows against our real workspace.**

All positions are **relative to the robot base**: x = forward (away from the robot), y = left, z = up. Units are meters.

| Item | Value |
|---|---|
| Lightbox | Box 0.508 deep × 0.762 wide × 0.505 tall (build guide: 20″ × 30″ × 20″ foam boards, 3/16″ ≈ 4.8 mm thick; 5 boards = floor, top, back, 2 sides). Open front. The robot base sits **~5 cm inside the open front**, centered left-right. The back wall is ~0.45 m in front of the robot. |
| Mat | 0.457 × 0.305 × 0.006 (18″ × 12″). Long side runs left-right. Center at x = 0.27, y = 0. Top surface ~3.5 cm above the robot base origin ⚠ |
| Vial (50 ml tube) | Ø ≈ 34 mm (collider radius 17 mm), length ≈ 117 mm, cap is the top ~15 mm. Sim mass 20 g ⚠ (weigh ours). Spawned **lying on its side** at x ≈ 0.28, y ∈ {0, −0.08, −0.16} (right side) |
| Rack | Footprint 0.12 × 0.12, height 0.073, 4 slots in a 2×2 grid, slot centers ~6 cm apart (local (0.03, 0.03), (0.09, 0.03), (0.09, 0.09), (0.03, 0.09)). Corner at x ≈ 0.23, y ≈ 0.08, so it spans y 0.08–0.20 (left side). Sim mass 0.2 kg |
| External camera ⚠ | NVIDIA's sim models a **RealSense D455**, mounted high on the **left** side: ~(0.24, 0.34, 0.49) from the robot base, looking right and down about 54°. This **doesn't match** the course text ("C920, 40 cm, 27 cm from robot, 45° down"). Check against a photo of our setup. **Build guide (05-building-workspace, read 2026-09-24):** the camera goes through a hole cut in one of the 20″ × 20″ **side** panels, so NVIDIA's left-side sim mount agrees on placement. Its x (~27 cm from the back of the robot) also agrees. Height (40 cm vs 0.49) and tilt (45° vs our sim's 54.8°) don't. |
| Wrist camera | On the gripper, offset (−0.005, 0.06, −0.062), tilted −45° |
| Randomization (reset) | Rack: x ±4 cm, y ±1 cm, yaw ±0.5 rad. Vials: x ±4 cm, y ±1 cm, roll ±0.3 rad. Mat yaw ±0.1 rad (±0.3 in the DR config). Camera pose ±2 cm / ±0.05 rad |
| Control | Physics dt = 1/120 s, decimation 2, so the **policy runs at 60 Hz**. Actions are **absolute joint-position targets** for all 6 joints (5 arm + jaw). Eval episode 7.5 s (450 steps) |
| Joint PD gains (Isaac implicit) | stiffness / damping: pan 55/0.7, shoulder lift 30/0.8, elbow 25/0.7, wrist flex 12/0.5, wrist roll 7/0.5, jaw 4/0.3. Effort limit 30. (Tuned for PhysX, so treat them only as a reference for MuJoCo's `kp`.) |
| Home pose (rad) | pan −0.274, lift −0.611, elbow −0.075, wrist flex 1.515, wrist roll −1.603, jaw −0.147 (Isaac's joint conventions, so check against Menagerie's zero) |
| Success check | Vial center inside the rack footprint, below the slot entry (local z < 0.10), upright (|up·z| > 0.7), after having been grasped |

The repo also includes 15 real follower calibration files (`docker/real/scripts/sample_callibrations/`) and their stats, which are useful for sanity-checking our own LeRobot calibration.

The MuJoCo scene should copy this layout: mat size, robot mount position, camera pose. Matching the camera pose lets us compare sim renders with real frames as a sanity check.

---

## 3. Candidate tasks

Scene setup, sim model, sampler, tracker, deployment code and logging are shared by both tasks.

**Vial pick-and-place** (the team is interested in it). Grasp a vial from a random pose on the mat and place it in a rack slot.
- The Sim2Real2Sim loop still applies. Scene factors: vial pose(s), rack pose, number of vials, clutter. Pre-placed vials also count as clutter.
- For a continuous metric, use the final distance from the vial to the target slot instead of pass/fail.
- Risks: a long multi-stage behavior for RL (grasp → lift → carry → insert), fussy gripper contact on a smooth cylinder, and the SO-101 gripper is the weakest part of the hardware.

**Planar pushing** (the proposal's task). Lower RL risk, continuous metric built in, no gripper in the critical path.

**Proposed plan (pending team decision):** vial-first, with a timebox. Build the scene and a reach task (shared), then vial grasp-and-lift in sim with a ~2-week timebox. If lift works, continue to rack placement. If not, switch to pushing, which reuses everything built so far.

---

## 4. Notebook roadmap (draft)

1. **Scene**: SO-101 MJCF plus the lightbox workspace, mat, objects and cameras
2. **Reach**: an intro to RL (env API, rewards, PPO) on the same arm
3. **Task policy**: vial grasp → lift → place, *or* push to goal position → goal pose
4. **Uniform DR baseline (condition A)**: dynamics randomization (friction, damping, actuator delay, backlash) and observation noise that matches the detector's error
5. **Real robot**: marker-based pose tracking with the C920, policy deployment via LeRobot, automatic trial logging
6. **Failure-guided loop (conditions B and C)**: density model over failure configurations, mixture sampler, automatic retraining
7. **Evaluation**: pose error vs real trials consumed, with confidence intervals

Architectural core: every episode's scene comes from a **pluggable scene sampler** (uniform / sim-failure mixture / real-failure mixture). Conditions A, B and C differ only in which sampler is plugged in.

---

## 5. Toward a research paper: novelty candidates

None of these have been checked against the literature yet. Each needs a related-work search before we commit to it.

1. **The low-cost regime itself** (the proposal's current claim). Sim2Real2Sim with ~150 trials, backlash, and no force sensing. It's a valid application paper, but it's the weakest novelty claim on its own.
2. **Fail2Progress for RL policies.** Fail2Progress fine-tunes *skill-effect models* for planning, using Stein variational inference to generate sim environments similar to observed failures. Using that failure-targeted environment generation to train an **RL policy** is a change of setting worth stating explicitly. Comparing Stein-variational generation against a simple density model (e.g. a GMM) is a natural ablation.
3. **Servo telemetry as a stand-in for force sensing.** The STS3215 servos report present load/current and position. Joint tracking error and load spikes might let us attribute some failures to *dynamics* (e.g. an unexpected contact, or friction mismatch), which the proposal currently rules out. That would extend the loop from scene-only to scene-plus-dynamics adaptation on a sensorless arm.
4. **Choosing which real trials to run.** With only ~150 trials, picking real test configurations to maximize information about the failure region (active learning), rather than sampling them uniformly, could save a lot of the budget.
5. **Cross-task failure transfer.** If we do two tasks (push and pick), does a failure density learned on one task speed up adaptation on the other? For example, both might share "far-right reach with the arm extended" as a hardware weak spot.

---

## 6. Open questions

- Which task first? (§3)
- What are the six objects for pushing? Shapes and masses decide the sim models.
- In §1, "approach direction" is listed as a scene factor, but it's something the *policy* chooses. Define it as a scene property, e.g. the angle between start and goal pose, or which side of the object faces the arm.
- **Reference fix:** proposal ref [2] cites Chebotar et al. 2019, *"Closing the sim-to-real loop: Adapting simulation randomization with real world experience"* (arXiv:1810.05687). That paper is **SimOpt**, not Fail2Progress. Fail2Progress is Huang et al., *"Fail2Progress: Learning from Real-World Robot Failures with Stein Variational Inference"*, CoRL 2025 (arXiv:2509.01746). Cite both: SimOpt adapts *dynamics* parameters from real rollouts, which is directly relevant to our "scene-only" design choice.

---

## References

1. P. Chang, T. Padir. *Sim2Real2Sim: Bridging the gap between simulation and real-world in flexible object manipulation.* 2020. arXiv:2002.02538
2. Y. Huang et al. *Fail2Progress: Learning from Real-World Robot Failures with Stein Variational Inference.* CoRL 2025. arXiv:2509.01746
3. Y. Chebotar, A. Handa, V. Makoviychuk, M. Macklin, J. Issac, N. Ratliff, D. Fox. *Closing the sim-to-real loop: Adapting simulation randomization with real world experience* (SimOpt). ICRA 2019. arXiv:1810.05687
4. NVIDIA. *Sim-to-Real SO-101* course. https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/index.html
