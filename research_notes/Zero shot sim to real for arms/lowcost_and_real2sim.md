# Sim-to-real on low-cost arms and real-to-sim / system identification (2022–2026)

Research date: 2026-12-18. 15 tool calls. Many sources are 2026 arXiv preprints or single-author GitHub repos, not peer reviewed. Items marked "(prior knowledge)" come from my training and were not re-fetched this session.

## Q1. Who has done sim-to-real RL or BC on SO-100/101 or similar sub-$500 arms, with what results? Are there LeRobot sim environments and sim-to-real benchmarks?

### Takeaway
Two peer-level sim-to-real results exist on the SO-101: Squint (zero-shot visual RL in ManiSkill3, 73/80 = 91.3% real success on 8 simple cube/can tasks) and SO-101 Bench (Isaac Lab twin; sim keeps the *ranking* of 5 policies on the real arm, but overestimates absolute success by 9–31 points). Neither models servo error, backlash or calibration drift. Both cover them with joint-noise randomization (Squint) or a vague "align calibration to sim" step (SO-101 Bench). LeRobot's own sim environment (gym_hil) is a Franka Panda in MuJoCo, not an SO-101.

### Cited Findings
**Squint (UC San Diego, arXiv 2602.21203, 2026)**
- Authors: Abdulaziz Almuzairee and Henrik I. Christensen. They added the 5-DoF SO-101 to ManiSkill3 with a digital twin of the real setup and 8 tasks (Reach/Lift/Place/Stack x Cube/Can). Inputs are the wrist camera plus proprioception. Training takes about 15 min per task on one RTX 3090 with off-policy visual SAC — [Squint](https://arxiv.org/html/2602.21203v2)
- Real results, 10 trials each: Reach Cube 10, Reach Can 10, Lift Cube 10, Lift Can 9, Place Cube 10, Place Can 10, Stack Cube 8, Stack Can 6. Total 73/80 (91.3%), against 96.1±1.6% in sim — [Squint](https://arxiv.org/html/2602.21203v2)
- Domain randomization: camera pose, rotation and FOV perturbation; lighting and color jitter; object size and friction; gripper closing speed; and "additive isotropic Gaussian noise (σ=5°)" on joint positions to cover sim/real joint mismatch. Actions are scaled by 0.15 for safety. The real arm runs at 30 Hz against 10 Hz in sim — [Squint](https://arxiv.org/html/2602.21203v2)
- The paper says nothing about servo dynamics, calibration or backlash — [Squint](https://arxiv.org/html/2602.21203v2)
- Stated limitations: can grasping was hard "due to tipping and insufficient gripper friction". Removing color jitter dropped real success to 72.5%. Low-resolution policies failed to transfer because of overfitting. Single task only — [Squint](https://arxiv.org/html/2602.21203v2)
- The task region is only a 0.2 m x 0.2 m box around the gripper's start, so precision demands are modest — [Squint](https://arxiv.org/html/2602.21203v2)

**SO-101 Bench (arXiv 2610.36420, 2026; sole author Truman Hickok)**
- An Isaac Lab digital twin for language-conditioned spatial manipulation: 138 objects, 916 eval episodes, 3,629 sim demos. Physics at 240 Hz, policy at 30 Hz, overhead and wrist cameras — [SO-101 Bench](https://arxiv.org/html/2610.36420v1)
- Sim vs real success for 5 policies with no real data: 84/64, 67/53, 56/24, 49/18, 24/16 (%). Spearman ρ = 1.00, Pearson 0.90 [0.66, 0.97]. Sim overestimates success by 9–31 points — [SO-101 Bench](https://arxiv.org/html/2610.36420v1)
- Calibration: the real arm's joint calibration is "aligned to the simulated kinematics", with no procedure given. The paper notes that servo offsets differ between arms. It does not discuss backlash or servo error — [SO-101 Bench](https://arxiv.org/html/2610.36420v1)
- Stated limitations: one real environment, 5 policies and 45 layouts, so confidence intervals are wide. Sim success is an upper bound. Rigid objects and a single arm only — [SO-101 Bench](https://arxiv.org/html/2610.36420v1)
- Cost context: SO-101 follower about $120–150 in parts, against about $4,900 for one ALOHA arm — cited from SO-101 Bench via [search summary](https://arxiv.org/pdf/2610.36420) (not re-verified in the text)
- The paper notes that SIMPLER showed weak sim/real ranking agreement in another study, so twin rankings are not guaranteed to hold — [SO-101 Bench via search summary](https://arxiv.org/pdf/2610.36420)

**LeRobot / Hugging Face sim**
- gym_hil is Gymnasium-compatible MuJoCo envs for human-in-the-loop RL (HIL-SERL). The robot is a Franka Panda (PandaPickCubeBase/Gamepad/Keyboard), meant for testing the RL stack before real training. There is no SO-101 env — [LeRobot docs: hilserl_sim](https://huggingface.co/docs/lerobot/en/hilserl_sim); also [il_sim](https://huggingface.co/docs/lerobot/il_sim)
- NVIDIA's Isaac Lab "LeRobot and SO-101" pages run the same SO-101 task in Isaac Lab and on the real arm, both recording LeRobot datasets. The sim-to-real step is marked pending. Planned fixes: domain randomization, sim/real co-training and "actuator-gap compensation" — [NVIDIA IsaacCapture docs](https://nvidia.github.io/IsaacCapture/main/getting_started/lerobot/index.html)

**Community / sim assets**
- MuJoCo Menagerie has `trs_so_arm100` (simplified MJCF of the 5-DoF SO-ARM100). A community write-up says the SO-101 description dropped base collision meshes, the gripper convention is in neither file, and "none ships your arm, with your backlash" — [ay-robots blog](https://www.ay-robots.com/blog/en/sim-to-real-for-a-low-cost-arm) (blog, secondary)
- Menagerie also has an ALOHA 2 model, described as more physically accurate and higher visual fidelity than earlier ALOHA models — [ALOHA 2 project page](https://aloha-2.github.io/)
- Community SO-101/SO-100 MuJoCo RL repos (no published real results): [BruceZhang111/sim2real](https://github.com/BruceZhang111/sim2real) (MuJoCo DR, position-target actions mapped to servo goals); [AungKaung1928/so-arm100-sim](https://github.com/AungKaung1928/so-arm100-sim) (PPO curriculum, DR, imitation); [physicalai-mujoco-plugin](https://pypi.org/project/physicalai-mujoco-plugin/) (Koch and SO-ARM100 profiles)
- [Aron0709/so101-sim2real](https://github.com/Aron0709/so101-sim2real) has a servo-realistic STS3215 MuJoCo actuator: latency, 4096-tick quantization, deadband, PD with stall-torque saturation, back-EMF, gear backlash. Sysid fits kp, kd and latency from step responses; backlash and deadband are only randomized (0–2°, 0–4 ticks). The author says "I don't own the arm yet": all validation is in sim, and the DR pick-and-place success of 55–58/60 is twin-on-twin — [repo](https://github.com/Aron0709/so101-sim2real)
- Low-cost real-world eval benchmarks for SO-101-class arms (not sim): VLA-REPLICA notes that "the differing initial offset of the servo motors across differently constructed SO-101 arms … constrains each arm to its own specific action space" — [VLA-REPLICA arXiv 2605.20774](https://arxiv.org/html/2605.20774v1). LeBox is a self-resetting, self-scoring task board — [arXiv 2612.02474](https://arxiv.org/pdf/2612.02474) (not opened)
- ALOHA (Zhao et al., 2023, ACT) is low-cost bimanual teleop and BC, real-only, with no sim-to-real — [arXiv 2304.13705](https://arxiv.org/abs/2304.13705) (prior knowledge)

### Inferences
- Published SO-101 sim-to-real successes are on tasks whose precision is coarser than the arm's error. Squint's task box is 20 cm, the gripper is compliant, and joint noise σ=5° is large enough to swamp a few degrees of offset. A task needing mm-level placement (like a vial in a rack) is not covered by any of them.
- "Randomize joint noise" (Squint) and "hand-align calibration" (SO-101 Bench) are the only interventions used. Neither identifies the specific arm's geometric error, so failures caused by *systematic* offsets would replay as successes in a nominal twin. This matches the user's sim-gap observation.
- SO-101 Bench's rank-preserving but optimistic sim (9–31 points high) is consistent with a twin that misses systematic hardware error.

### Gaps
- No Koch-specific sim-to-real paper was found in 15 calls. Koch appears only as a profile in community MuJoCo plugins.
- I found no LeRobot-official SO-101 sim environment or official sim-to-real benchmark. Checking the LeRobot repo (e.g., any `gym_so101` / LeIsaac) would settle it.
- "One Phase Is Enough" ([arXiv 2611.31588](https://arxiv.org/pdf/2611.31588)) cites Squint and may have SO-101 results; not read.
- [arXiv 2609.21817](https://arxiv.org/pdf/2609.21817v1) (sim-to-real pipeline for chunk-based VLA, 200 paired sim/real cube-push trajectories, replayed demos 100% in sim) may be on a low-cost arm; the robot was not confirmed.

## Q1b. What makes cheap servo arms hard (backlash, position-servo error, calibration drift)?

### Takeaway
Single-arm measurements on the SO-101 (STS3215 servos) show: 50–55 ms command latency, 1.5–3° of gravity sag at default gains, a ±0.4° deadband, about 7 mm (up to 16–21 mm) tip difference depending on approach direction (hysteresis/backlash), and about 8 mm uncalibrated absolute tip error. Calibration zeros are hand-set per arm and differ widely between arms. These are geometric/static errors at the mm scale, which nominal sims do not reproduce.

### Cited Findings
- hujunhan/so101-calib (one arm): latency 50–55 ms to motion onset, about 70 ms to half step (P=16/32). Gravity sag at P=16: elbow 3.0°, shoulder lift 1.7°; P=32 halves elbow sag to about 1.55°. Deadband about ±0.4° at P=16, shrinking 2–4x at P=32 and growing with load — [so101-calib](https://github.com/hujunhan/so101-calib)
- Same source: the same pose reached from opposite sides lands 7 mm apart at the tip (median; up to 16–21 mm). Same-direction repeatability is 0.2–0.4 mm. Gravity sag at the tip is 3–5 mm (12–17 mm stretched or loaded) — [so101-calib](https://github.com/hujunhan/so101-calib)
- Same source: uncalibrated absolute tip error is about 8 mm RMS (12–15 mm max). An elbow zero offset of −7.3° was found by hand-eye calibration (held-out reprojection error fell from 19.4 px to 4.7 px). Far-pose errors of 5–9 mm stayed unexplained by any joint or link model. The error budget totals 6.5 mm, with servos contributing 6.2 mm uncompensated vs 1.1 mm compensated — [so101-calib](https://github.com/hujunhan/so101-calib)
- A static servo model (sag + direction term) reduces per-joint RMS from 0.84°/0.91° (lift/elbow) to 0.14°/0.21°. Feed-forward compensation cuts circle-tracking error from 3.8 mm to 0.7 mm median at 5 cm/s — [so101-calib](https://github.com/hujunhan/so101-calib)
- Limitations: one arm, one payload test, touch calibration abandoned — [so101-calib](https://github.com/hujunhan/so101-calib)
- LeRobot issue #5329: LeRobot writes default gains "P 16, I 0, D 32" at connect. The joint zero is the midpoint of the hand-recorded range, so two hand-calibrated arms disagree at the same pose. On one arm, held-out joint error was 10.9 mrad without modeling P vs 2.2 mrad with it (offline replay, unpublished study). Datasets do not record calibration or gains — [lerobot#5329](https://github.com/huggingface/lerobot/issues/5329)
- Leader vs follower SO-ARM101 centers reportedly differed by up to 48° on arm joints and 71° on the gripper — [ros2_so_arm issue #34](https://github.com/ros-physical-ai/ros2_so_arm/issues/34) (from search snippet, not opened)
- A Robonine bench test reportedly measured about 0.87° backlash on a 1:345 STS3215 (datasheet 0.5°) and about 0.17° repeatability — via [ay-robots SO-100 vs SO-101 blog](https://www.ay-robots.com/blog/en/so-100-vs-so-101-which-arm-to-build) (secondary; original Robonine source not found)
- For comparison, LoCoBot (PyRobot) repeatability is 0.33–0.58 mm (ISO 9283), with errors attributed to gear backlash, execution error, kinematic inaccuracy and hand-eye error — [PyRobot arXiv 1906.08236](https://arxiv.org/pdf/1906.08236)

### Inferences
- At an SO-101 reach of about 0.3–0.4 m, a 1–3° joint error is about 5–20 mm at the tip. That is enough to flip a tight grasp or insertion while a nominal sim (perfect PD tracking, nominal zeros) still succeeds.
- The dominant errors here are configuration-dependent and static: sag depends on pose and gains, hysteresis on approach direction, zero offsets on calibration. Physics-parameter sysid (friction, mass) would not catch them. They need kinematic/servo-level identification.

### Gaps
- No multi-arm study quantifying cross-arm spread was found. All quantitative data is from single arms.
- No direct calibration-drift-over-time measurement (days/weeks, thermal) on SO-101 was found.

## Q2. Main real-to-sim / system ID papers 2022–2026; do any target kinematic/calibration errors rather than physics?

### Takeaway
The classic line (SimOpt, BayesSim, BayRn, DROPO) and its successors (ASID, CAPTURE) infer *dynamics* parameters (friction, mass, damping) from real trajectories. Visual Real2Sim2Real (RL-GSBridge, SplatSim, RoboGSim) reconstructs *appearance and geometry* of scenes. Very few target the robot's own kinematic or calibration errors. The closest are Narcissus (2026: replay of real joint traces, with mismatch attributed to geometric offsets, actuation residuals and timing), Metamorphysics (2026: fits arm kinematics and wrist-camera pose via SfM, per search summary), ASAP-style delta-action models (learn a residual action, implicitly absorbing any mismatch), and classical DH/robot calibration from metrology.

### Cited Findings
**Physics-parameter inference**
- SimOpt (Chebotar et al., ICRA 2019): adapts the sim parameter distribution by minimizing the discrepancy between real and sim trajectories, with a trust region — [arXiv 1810.05687](https://arxiv.org/abs/1810.05687) (prior knowledge); described in [Online vs Offline ADR benchmark](https://arxiv.org/pdf/2206.14661)
- BayesSim (Ramos et al., RSS 2019): likelihood-free inference. A network is trained to predict posteriors over dynamics parameters from simulated trajectories — [arXiv 1906.01728](https://arxiv.org/abs/1906.01728) (prior knowledge); described in [DROPO](https://ar5iv.labs.arxiv.org/html/2201.08434)
- DROPO (Tiboni, Arndt, Kyrki; RAS 2023): fits a dynamics-parameter distribution offline to a small pre-collected real dataset, with no robot access during optimization — [arXiv 2201.08434](https://arxiv.org/pdf/2201.08434)
- Online vs offline adaptive DR benchmark (Tiboni et al., 2022) compares SimOpt, BayRn, DROID and DROPO on sim-to-sim under noise and unmodeled phenomena — [arXiv 2206.14661](https://arxiv.org/pdf/2206.14661)
- ASID (ICLR 2024, Memmel et al.): an exploration policy seeks trajectories with high Fisher information about unknown physical parameters. The sim is refined (e.g., with CEM), a task policy is trained in it and deployed zero-shot. Real tasks: rod balancing and shuffleboard — [arXiv 2404.12308](https://arxiv.org/html/2404.12308v1)
- CAPTURE ("Dynamics as Prompts") adjusts sim parameters in-context with a transformer instead of iterative sysid — [arXiv 2410.20357](https://arxiv.org/pdf/2410.20357)

**Residual / delta-action from replayed real trajectories**
- ASAP (2025, humanoid): replaying real trajectories in sim shows large deviations. An RL delta-action model is trained on real data to compensate the dynamics mismatch, with tracking-error reductions up to 52.7% reported — [arXiv 2502.01143](https://arxiv.org/html/2502.01143v2) (numbers from search summary)
- MOSAIC (2026): a lightweight residual module on a humanoid tracker. The authors say it targets interface shifts, not all mismatch — [arXiv 2602.08594](https://arxiv.org/pdf/2602.08594) (snippet only)
- Vid2Sid (2026): finds the sim-real residual varies across the motion cycle (not a constant offset), pointing to cable elasticity and stick-slip friction — [arXiv 2602.19359](https://arxiv.org/pdf/2602.19359) (snippet only)

**Visual / scene Real2Sim2Real**
- RL-GSBridge (2024): 3D Gaussian Splatting added to an RL sim pipeline for zero-shot vision-based sim-to-real grasping and pick-and-place — [arXiv 2409.20291](https://arxiv.org/pdf/2409.20291)
- RoboGSim (2024): a 3DGS plus physics real2sim2real simulator for data generation and policy evaluation, with zero-shot real performance comparable to real-data training — [arXiv 2411.11839](https://arxiv.org/abs/2411.11839), [project](https://robogsim.github.io/)
- SplatSim (2024) — [arXiv 2409.10161](https://arxiv.org/abs/2409.10161) (seen in reference lists only)
- Soft-body real-to-sim policy evaluation with 3DGS; sim rollouts correlate with real performance on deformables — [arXiv 2511.04665](https://arxiv.org/pdf/2511.04665)

**Targets robot kinematics / calibration (closest matches)**
- Narcissus (Cao, …, Zhu, Fan, Han, Cai; arXiv 2612.26114, Dec 2026): an open-source real-to-sim replay of any robot from video plus known geometry, with optional joint and depth logs and "real-feedback calibration". The abstract reports that one calibration on one physical mosaic transfers to five unseen layouts with zero safety halts, and that "zero-shot and one-shot real-to-sim baselines fail on hardware". It also reports "failure-driven rule evolution" in sim — [arXiv abstract](https://arxiv.org/abs/2612.26114). A search snippet (not verified in the abstract) says it attributes mismatch to geometric offsets, actuation residuals and timing/sensing disturbances, and shows an uncalibrated twin missing a grasp that the calibrated one lands — [PDF via search](https://arxiv.org/pdf/2612.26114). The main real test is a bimanual YAM workstation, not SO-101.
- Metamorphysics (Coumans, Heiden, Birchfield; arXiv 2612.29337): a GPU physics engine for Real2Sim2Real. Per search summary, it runs a calibrated twin of an AgileX Piper 6-axis arm, fitting arm kinematics and wrist-camera pose jointly via structure-from-motion using only contacts, cameras and drives — [arXiv 2612.29337](https://arxiv.org/pdf/2612.29337) (the PDF could not be parsed; details unverified)
- ToddlerBot (2025) uses zero-point calibration fixtures to get correct kinematics *before* motor sysid. This is explicit separation of kinematic calibration from dynamics ID — [arXiv 2502.00893](https://arxiv.org/pdf/2502.00893) (snippet)
- Classical metrology: full-pose calibration identifies DH parameters to compensate systematic deviations between the nominal model and real geometry — [Traceable Metrological Digital Twin, MDPI](https://www.mdpi.com/2673-8244/6/4/88)
- RECAP / Point-It-Strike-It (2026) fits 11 sim parameters to a few real calibration swings, plus a learned action-correction policy (deformable objects) — [arXiv 2610.09573](https://arxiv.org/pdf/2610.09573) (snippet)
- Policy repair without exact calibration: argues exact calibration is brittle under drift and uses LLM agents to repair failing policies — [arXiv 2612.17806](https://arxiv.org/pdf/2612.17806) (snippet only; treat with caution)

### Inferences
- Most methods assume the robot is known and the environment physics is uncertain. For cheap servo arms the robot itself is the main source of uncertainty: zero offsets, sag, hysteresis, gain-dependent tracking. A practical fix for the user's case is to identify per-joint offsets plus a sag/hysteresis model (as so101-calib does) from real joint and camera data, then put that model in the sim actuator, so real failures replay as failures.
- "Replay real joint traces in sim and compare" (ASAP, Narcissus, 2609.21817) is the established diagnostic. Replaying the *commanded* actions through a nominal twin hides the error. Replaying *measured* joint positions, or a sim actuator fit to real, exposes it.
- Failure-driven refinement in the strict sense (use real failures to update sim parameters, then retrain) is only lightly covered. ASID is exploration-driven; Narcissus mentions failure-driven *rule* evolution, not parameter updates. This is a real gap.

### Gaps
- I did not find a paper that does Bayesian/likelihood-free inference over *kinematic* parameters (joint offsets, link lengths) for sim-to-real RL on a low-cost arm.
- Metamorphysics details (identified parameters, numbers) are unverified because the PDF failed to parse.
- Narcissus's error decomposition is from a search snippet, not the verified text.

## Q3. What do these papers list as limitations?

### Takeaway
Recurring limitations: tiny real evaluations (10 trials per task; 1 real environment), single-arm hardware studies, sim treated as an upper bound, unmodeled actuator effects, and sysid that confuses parameters or stays synthetic.

### Cited Findings
- Squint: gripper friction and tipping, lighting sensitivity (91.3% → 72.5% without color jitter), low-res overfitting, single-task scope — [Squint](https://arxiv.org/html/2602.21203v2)
- SO-101 Bench: one real environment, wide CIs, sim as upper bound (9–31 points optimistic), budget-limited training, rigid objects and a single arm — [SO-101 Bench](https://arxiv.org/html/2610.36420v1)
- so101-sim2real: no physical arm; sysid on synthetic logs; backlash and deadband not identified; link flex, encoder nonlinearity and camera miscalibration not modeled; residual GapNet worst static error about 90 mm — [repo](https://github.com/Aron0709/so101-sim2real)
- so101-calib: one arm, one payload, far-pose 5–9 mm errors unexplained by any joint/link model, touch calibration abandoned — [so101-calib](https://github.com/hujunhan/so101-calib)
- LeRobot #5329: results from offline replay, not closed loop; one arm — [lerobot#5329](https://github.com/huggingface/lerobot/issues/5329)
- ASID: parameter ambiguity (center of mass near the rod middle) sometimes broke sysid and zero-shot transfer — [ASID review summary](https://liner.com/review/asid-active-exploration-for-system-identification-in-robotic-manipulation) (secondary); primary [arXiv 2404.12308](https://arxiv.org/html/2404.12308v1)
- CAPTURE authors describe classical sysid as needing iterative model updates to test new parameters — [arXiv 2410.20357](https://arxiv.org/pdf/2410.20357)
- MOSAIC: the residual module handles interface shifts, not all mismatch — [arXiv 2602.08594](https://arxiv.org/pdf/2602.08594)
- Vid2Sid: the residual is not a constant offset, which limits simple bias-correction methods — [arXiv 2602.19359](https://arxiv.org/pdf/2602.19359)
- NVIDIA Isaac Lab SO-101: the sim-to-real step is still pending; actuator-gap compensation is listed as needed — [NVIDIA docs](https://nvidia.github.io/IsaacCapture/main/getting_started/lerobot/index.html)

### Inferences
- The low-cost-arm literature has not yet published a closed-loop study showing that identifying servo and kinematic errors improves real success on a precision task. The user's SO-101 project would be filling a real gap if it did.

### Gaps
- Limitations sections of RL-GSBridge, RoboGSim, DROPO and Narcissus were not read in full.
- Some 2026 preprints name models (e.g., "GPT-6.1 Sol", "GR00T N1.7" in SO-101 Bench) that I could not independently verify. They are reported as the paper states.
