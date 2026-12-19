# Zero-shot sim-to-real for robot arm manipulation: method families and current state (2022–2026)

Reader context: undergrad with an SO-101 arm. Semester project was BC from a scripted MuJoCo expert using relative "gap" observations; real success went from 26% to 62%. Wants a research direction in zero-shot sim-to-real across many tasks.

How sure each claim is: "verified" means I read it on the paper's arXiv page or HTML during this session. "Snippet" means it came from a search-result summary and I did not open the paper. "Background" means foundational work cited from my own knowledge, with links not re-checked this session. Several 2026 arXiv IDs (26xx.xxxxx) are recent preprints and mostly not peer-reviewed.

---

## Q1. Which recent papers show zero-shot sim-to-real manipulation, on what tasks and robots, with what success rates?

### Takeaway
Zero-shot transfer on real arms and hands is now routine for single tasks such as grasping, lifting, insertion and in-hand rotation, with real success usually 60–99%. The most relevant result for an SO-101 user is Squint (2026): wrist-camera visual RL in ManiSkill3 reached 91.3% real success across 8 SO-101 tasks, each trained in about 15 minutes on one GPU. Zero-shot transfer across many tasks with one policy is far less mature. GraspVLA (synthetic-only, grasping only) is the main multi-object or "foundation" example.

### Cited Findings

**Low-cost arm (SO-100/SO-101), most directly relevant**
- **Squint** (Almuzairee and Christensen, UCSD; arXiv 2602.21203, venue not stated). Visual SAC with a C51 distributional critic. It renders at 128×128 and downsamples to 16×16 ("resolution squinting"), and uses layer norm, UTD ≈ 0.25, 1024 parallel envs and about 15 minutes of training on one RTX 3090. Inputs are the wrist camera plus proprioception. DR covers camera pose and FOV, lighting and color jitter, object size and friction, gripper closing speed, and σ=5° joint noise. Sim runs at 10 Hz; the real robot runs at 30 Hz with actions scaled by 0.15. Verified — [arXiv HTML](https://arxiv.org/html/2602.21203v2)
  - Real results per task (sim % → real /10): Reach Cube 100→10, Reach Can 100→10, Lift Cube 99.8→10, Lift Can 98.8→9, Place Cube 97.5→10, Place Can 96.3→10, Stack Cube 95.0→8, Stack Can 81.2→6. **Overall 96.1% sim, 73/80 = 91.3% real.** One policy per task. — [arXiv HTML](https://arxiv.org/html/2602.21203v2)
  - Baselines on the real robot: State→Visual DAgger distillation got 53/80 (66.3%). Behavior cloning got 41.9% in sim and 47.5% real. — [arXiv HTML](https://arxiv.org/html/2602.21203v2)
- **SO-101 Bench** (arXiv 2610.36420). A simulated Isaac Lab benchmark. Reported to show that five policies trained without real data keep their ranking on the real robot. Snippet only — [arXiv PDF](https://arxiv.org/pdf/2610.36420)
- Community ManiSkill tutorial: zero-shot RGB PPO cube-grasping for SO-101, pinned to ManiSkill 3.0.0b21 and LeRobot 0.3.4. Snippet — [GitHub](https://github.com/sangnt1552314/lerobot_so101-sim2real). A separate community repo reports *zero* transfer from its ManiSkill env to a real SO-101, which shows results vary a lot. Snippet — [GitHub](https://github.com/twu3202/soarm101-vla)

**Industrial arm, contact-rich**
- **IndustReal** (Tang et al., RSS 2023; NVIDIA). RL-trained assembly policies (peg insertion, gear meshing, connectors) on a Franka. **83–99% real success over 600 trials.** Per task: pegs 80% success and 88.3% engagement, gears 97.5% and 100%, connectors 100%. Snippet, figures consistent across two sources — [arXiv 2305.17110](https://arxiv.org/pdf/2305.17110)

**Dexterous hand on an arm or humanoid**
- **Lin, Sachdev, Fan, Malik, Zhu, "Sim-to-Real RL for Vision-Based Dexterous Manipulation on Humanoids"** (CoRL 2025, PMLR v305). Fourier GR-1 with two 7-DoF arms and multi-fingered hands, trained in Isaac Gym. Verified — [arXiv HTML](https://arxiv.org/html/2502.20396v2), [PMLR](https://proceedings.mlr.press/v305/lin25c.html)
  - Best per-task real success averaged over objects: grasp-and-reach 62.3%, box lift 80%, bimanual handover 52.5%. The intro claims about 90% on seen objects and 60–80% on novel objects. — [arXiv HTML](https://arxiv.org/html/2502.20396v2)
  - The depth + object-position student got 10/10 on grasp and on lift, 9/10 on Handover A and 5/10 on Handover B. **A depth-only student got 0–2/10 on all tasks.** — [arXiv HTML](https://arxiv.org/html/2502.20396v2)
  - The real-to-sim "autotune" checkpoint with the lowest MSE reached 8/10 grasp and 7/10 reach. The highest-MSE checkpoint got 0/10. So system-ID quality strongly predicts transfer. — [arXiv HTML](https://arxiv.org/html/2502.20396v2)
- **DemoStart** (Google DeepMind, arXiv 2409.06613). Sparse-reward auto-curriculum RL seeded by a few demos, then distilled to RGB + proprioception. Shadow-hand-class robot. **Real zero-shot: plug lift 97%, plug insertion 64%, cube reorientation 97%.** Baselines: distillation from SAC-X got 20% on lift and 1% on insertion; BC from *real* teleop got 64% and 2%. Snippet — [arXiv](https://arxiv.org/html/2409.06613v2), [DeepMind blog](https://deepmind.google/discover/blog/advances-in-robot-dexterity/)
- **DextrAH-RGB** (NVIDIA, arXiv 2412.01791). RGB visuomotor dexterous grasping on an arm and hand. **90.7% real grasp success in clutter** (headline, with test-time depth restoration). The v1 per-object table ranges from 0% (airplane) and 20% (pitcher) to 100% for several objects. Snippet — [arXiv](https://arxiv.org/html/2412.01791v1)
- **Visual Dexterity** (Chen et al., Science Robotics 8(84) eadc9244, 2023; MIT). Downward-facing hand reorients novel objects from depth with a teacher→student pipeline on hardware under $5k. When the object was not dropped, it reached within 0.4 rad 75% of the time. Training took over 20 days. Snippet — [arXiv 2211.11744](https://arxiv.org/abs/2211.11744v3)
- **ViserDex** (arXiv 2604.11138). Visual in-hand reorientation on an Allegro hand. PPO teacher, then a BC student that also reconstructs privileged observations. Snippet; success rates not retrieved — [arXiv](https://arxiv.org/pdf/2604.11138)

**Visual-gap-focused (rendering or real-to-sim)**
- **SplatSim** (Qureshi et al., CMU; ICRA 2025). Replaces the simulator's renderer with Gaussian splats of the real scene. RGB-only policies trained purely in sim got **86.25% average zero-shot real success on 4 tasks, versus 97.5% for policies trained on real data.** Snippet — [arXiv 2409.10161](https://arxiv.org/html/2409.10161v1), [project](https://splatsim.github.io)
- **RialTo** (Torne et al., RSS 2024; arXiv 2403.03949). Real-to-sim-to-real: reconstruct the scene, train an RL state policy in sim, then distill to a depth/point-cloud student with DAgger, co-trained with a few real demos. Not strictly zero-shot because it uses real demos. Snippet — [alphaXiv](https://www.alphaxiv.org/abs/2403.03949)

**Multi-object or foundation-scale synthetic data**
- **GraspVLA** (PKU and Galbot; CoRL 2025, PMLR v305, arXiv 2505.03233). VLA pre-trained on **SynGrasp-1B**, a billion frames of ray-traced, domain-randomized synthetic grasping data, co-trained with internet grounding data. The ~90% real success across 5 test configurations comes from a third-party summary; check the paper before quoting it. Grasping only. Snippet — [arXiv](https://arxiv.org/abs/2505.03233), [PMLR](https://proceedings.mlr.press/v305/deng25a.html)
- **SimVLA: Zero-Shot Sim-to-Real VLA Learning for Mobile Manipulation** (arXiv 2610.11248). Title only; details not retrieved — [arXiv](https://arxiv.org/pdf/2610.11248)

**Background (pre-2023, foundational)**
- Tobin et al. 2017, visual domain randomization for object localization → grasping (background) — [arXiv 1703.06907](https://arxiv.org/abs/1703.06907)
- Peng et al. 2018, dynamics randomization for arm pushing (background) — [arXiv 1710.06537](https://arxiv.org/abs/1710.06537)
- OpenAI 2018, in-hand cube reorientation (background) — [arXiv 1808.00177](https://arxiv.org/abs/1808.00177); OpenAI 2019, Rubik's cube with ADR (background) — [arXiv 1910.07113](https://arxiv.org/abs/1910.07113)
- DeXtreme (Handa et al., ICRA 2023), Allegro in-hand reorientation with vision-based pose estimation and heavy DR in Isaac Gym (background; not re-verified) — [arXiv 2210.13702](https://arxiv.org/abs/2210.13702)

### Inferences
- The tasks that transfer best are short-horizon, quasi-static ones (reach, lift, place, grasp, quasi-static insertion). Dynamic or high-precision phases transfer worst: Lin et al.'s handover at 50–90%, DemoStart's insertion at 64%, Squint's Stack Can at 6/10.
- The usual sim→real drop on a well-engineered pipeline is about 5–35 points (Squint 96→91, SplatSim 86 vs 97 for real-trained, DemoStart >98 sim vs 64–97 real).
- Almost every strong result is **one policy per task**. One zero-shot policy that covers many tasks on a real arm is the clear gap, and it fits the user's stated interest. GraspVLA does it for one skill family (grasping) using massive synthetic data.
- The SO-101 is already a validated platform (Squint, SO-101 Bench, ManiSkill3 support). The user can compare against published numbers.

### Gaps
- Absolute per-task numbers for DRIFT ("One Phase Is Enough") were not on the abstract page.
- I did not get exact verified numbers for GraspVLA or SimVLA.
- I found no AAAI papers specifically. Coverage of ICML, ICLR and NeurIPS is thin: most manipulation sim-to-real work appears at CoRL, RSS, ICRA and in Science Robotics.
- I did not survey deformable or cloth sim-to-real. "SimWeaver" (arXiv 2606.15338) turned up as a zero-shot RGB deformable-manipulation title but was not checked.

---

## Q2. How is teacher–student distillation used for manipulation, and what are its known limits?

### Takeaway
It is the dominant recipe for vision-based dexterous sim-to-real (2022–2025). An RL teacher with privileged state (object pose and velocity, mass, friction, contacts) is distilled into a student that sees only depth, RGB or point clouds plus proprioception. Distillation is done by BC, DAgger or a diffusion policy fit to filtered teacher rollouts. Its main limit is the **imitation gap**: the student cannot reproduce actions that depend on information it cannot observe, and it never learns information-gathering behavior. Two 2026 preprints show that direct visual RL can beat distillation on real robots (Squint +25 points, DRIFT +58.8% relative).

### Cited Findings
**How it is used**
- Lin et al. (CoRL 2025): per-task PPO "specialist" teachers with an asymmetric actor-critic. The actor sees object position and joints; the critic also sees velocities, fingertip positions and the mass/friction/shape randomization scales. Specialists are rolled out for 5000 steps × 100 envs, **only successful episodes are kept**, and a **Diffusion Policy** student is fit offline on joints, 3D object position and egocentric depth (ResNet-18 with GroupNorm). There is no DAgger. — [arXiv HTML](https://arxiv.org/html/2502.20396v2)
- Divide-and-conquer distillation, merging specialists into a generalist, matters in Lin et al. On an in-distribution object over 30 trials: "mix" 90.0%, "shape" 63.3%, "single" 40.0%, "all" 23.3%. A single teacher trained on all objects distilled worst. — [arXiv HTML](https://arxiv.org/html/2502.20396v2)
- DemoStart: a privileged-feature RL teacher is distilled into RGB + proprioception students. Distilling from a weaker teacher (SAC-X) collapses real performance (1% on insertion). Teacher quality limits student quality. Snippet — [arXiv](https://arxiv.org/html/2409.06613v2)
- RialTo: state-based RL teacher → depth student via **interactive DAgger**, mixed with real demos. Snippet — [alphaXiv](https://www.alphaxiv.org/abs/2403.03949)
- Visual Dexterity: privileged-state teacher → depth student (two-stage). Snippet — [arXiv](https://arxiv.org/abs/2211.11744v3)
- ViserDex: PPO teacher → BC student with an auxiliary loss that reconstructs privileged observations from noisy inputs. Snippet — [arXiv](https://arxiv.org/pdf/2604.11138)
- Dex-X (arXiv 2609.07747): state expert → visual-tactile student predicting joint commands at 30 Hz. Snippet — [arXiv](https://arxiv.org/pdf/2609.07747)

**Known limits**
- **Imitation gap / "impossibly good teacher."** A teacher with privileged information can set a standard the partially observing student cannot meet (Walsman et al. 2023; Weihs et al.). The teacher never takes information-gathering actions, so the student cannot learn them by imitation. — [TGRL, arXiv 2307.03186](https://arxiv.org/html/2307.03186v1), [SITT, arXiv 2412.09149](https://arxiv.org/html/2412.09149v1)
- Proposed fixes: TGRL mixes RL reward with the imitation loss so the student can deviate from the teacher. SITT penalizes the teacher for actions the student can't match, at some cost to teacher return. GPO co-trains guider and learner. RAIL (arXiv 2611.12251) does representation alignment. All results are self-reported. — [TGRL](https://arxiv.org/html/2307.03186v1), [SITT](https://arxiv.org/html/2412.09149v2), [RAIL](https://arxiv.org/pdf/2611.12251)
- **"One Phase Is Enough" / DRIFT** (Marangola, Bronars, Park, Andrews, Kedia, Agrawal; MIT; arXiv 2611.31588, Nov 2026, preprint). Says the vision student "can substantially underperform its teacher." Their one-phase visual RL with frozen pretrained encoders gives a **58.8% relative improvement in real success over two-phase distillation across 3 tasks**, under matched architectures, observations and compute. In sim the advantage grows from ~9% in-distribution to >61% out of distribution. They also study robustness limits of distillation beyond the realizability gap. Verified (abstract only) — [arXiv](https://arxiv.org/abs/2611.31588)
- **Squint** on SO-101: State→Visual DAgger got 66.3% real versus 91.3% for direct visual RL. The authors blame state-distribution mismatch, and say imitation methods do especially poorly with an *active wrist camera*. — [arXiv HTML](https://arxiv.org/html/2602.21203v2)
- **Observation-design sensitivity.** In Lin et al. a depth-only student failed (0–2/10). Adding a 3D object position from a third-person camera plus SAM2 tracking made it work. — [arXiv HTML](https://arxiv.org/html/2502.20396v2)

### Inferences
- The user's semester setup (scripted expert with access to sim state → BC student on relative "gap" observations) **is a teacher–student pipeline** with a scripted teacher in place of an RL one. The 26%→62% gain from better observations matches Lin et al.'s finding that student observation design is decisive.
- Squint and DRIFT both suggest that for a low-DoF arm, where visual RL in parallel sim is cheap, distillation's extra stage may be unnecessary or harmful. Distillation's case is strongest where RL from pixels is too expensive (high-DoF hands, long training).
- Open research angle: does the imitation gap get worse when one student must imitate *many* task teachers (Lin et al.'s "all" = 23.3%)? This connects directly to a many-task direction.

### Gaps
- I found no controlled study isolating BC vs DAgger vs diffusion-fit for the student on low-cost arms.
- I did not open the DRIFT paper body: robot, tasks and absolute rates are unknown.

---

## Q3. Domain randomization (visual and dynamics) and automatic/adaptive DR: current state

### Takeaway
Hand-tuned DR is still the default in nearly every paper. Adaptive methods have shifted from ADR-style curricula toward **real-to-sim system ID that sets or narrows DR ranges** (autotuning, CMA-ES, LLM-proposed ranges) and toward **photoreal real-to-sim rendering** (Gaussian splats) that shrinks the visual gap instead of randomizing over it.

### Cited Findings
- Squint's ablation: **removing color jitter dropped real success from 91.3% to 72.5%**. Visual DR is still essential for RGB policies. — [arXiv HTML](https://arxiv.org/html/2602.21203v2)
- Lin et al. used "naive" dynamics DR and say this likely explains weak handover. Their automated real-to-sim tuning picks the sim params, and checkpoint MSE predicts real success (lowest-MSE checkpoint 8/10 vs highest-MSE 0/10). — [arXiv HTML](https://arxiv.org/html/2502.20396v2)
- **DrEureka** (Ma et al., RSS 2024). An LLM writes the reward. The trained policy is used to build a prior over feasible physics params, and the LLM then proposes DR ranges. Tested on quadruped and dexterous cube rotation; press reports 300% more rotations than human-designed DR (press figure, check the paper). Snippet — [arXiv 2406.01967](https://arxiv.org/abs/2406.01967), [VentureBeat](https://venturebeat.com/technology/nvidias-dreureka-outperforms-humans-in-training-robotics-systems)
- **Isaac Lab** (arXiv 2511.04831) ships an ADR curriculum that widens ranges based on agent performance. It notes that masses and joint armature are hard to estimate, which motivates randomizing them. Snippet — [arXiv](https://arxiv.org/pdf/2511.04831)
- Targeted DR via system ID (apple-picking, arXiv 2612.03552): CMA-ES fits environment params, and training samples from the identified distribution. Arm armature, friction, damping, link masses and F/T bias and drift are randomized. Snippet — [arXiv](https://arxiv.org/pdf/2612.03552)
- AdaDexTrack (arXiv 2610.33852): identifies per-joint stiffness and damping from sinusoidal sim-vs-real joint responses, then randomizes around them. Snippet — [arXiv](https://arxiv.org/pdf/2610.33852)
- Background, adaptive DR: Auto-Tuned Sim-to-Real (Du et al. 2021) — [arXiv 2104.07662](https://arxiv.org/pdf/2104.07662v1); zero-shot dynamics transfer on an arm with differential-evolution param fitting (2020), which notes that hand-tuning DR ranges is tedious and parameters interact — [arXiv 2008.06686](https://arxiv.org/pdf/2008.06686); Muratore et al. review of randomized simulation (adaptive and adversarial DR) — [arXiv 2111.00956](https://arxiv.org/pdf/2111.00956). Also background, not re-verified this session: SimOpt (Chebotar et al. 2019) [arXiv 1810.05687](https://arxiv.org/abs/1810.05687), BayesSim [arXiv 1906.01728](https://arxiv.org/abs/1906.01728), Active DR [arXiv 1904.04762](https://arxiv.org/abs/1904.04762), DROPO [arXiv 2201.08434](https://arxiv.org/abs/2201.08434).
- Survey: Da et al., "A Survey of Sim-to-Real Methods in RL: Progress, Prospects and Challenges with Foundation Models" (arXiv 2502.13187, 2025, no venue stated). Taxonomy by MDP element (State / Action / Transition / Reward) and coverage of foundation-model-based methods. Verified (abstract) — [arXiv](https://arxiv.org/abs/2502.13187). Curated list: [Awesome-Real2Sim2Real](https://github.com/sun254667/Awesome-Real2Sim2Real)

### Inferences
- For a servo-driven SO-101 the dominant dynamics gaps are likely servo PD response, backlash, gripper speed and friction, and joint-angle noise. Squint randomized exactly gripper speed, friction and joint noise. Cheap system ID of servo step responses (like AdaDexTrack's sinusoid matching) is feasible at undergrad scale.
- "Adaptive DR across many tasks" is under-explored. Published ADR or system-ID work tunes per task. A shared, task-agnostic identified dynamics model plus per-task visual DR could be a tractable research angle (my inference).

### Gaps
- I found no 2024–2026 head-to-head of ADR vs system-ID-targeted DR on a real arm.
- DeXtreme's exact ADR details and numbers were not re-verified.

---

## Q4. What limitations and open problems do the papers themselves state?

### Takeaway
Recurring self-reported limits: dynamics gaps hurt dynamic or contact-rich phases most; RGB policies are brittle without heavy visual DR; results are single-task; reward engineering is manual; sim-and-real co-training and torque control are left as future work.

### Cited Findings
- Lin et al.: naive DR is insufficient for dynamic tasks (handover); hand dexterity is limited; results are "far from" general-purpose manipulation; reward design needs stronger human priors (e.g., teleop demos); torque control is unexplored. — [arXiv HTML](https://arxiv.org/html/2502.20396v2)
- Squint: visual brittleness (color jitter ablation); resolutions below 16×16 train in sim but fail on the real robot (overfitting); can tipping and low gripper friction; **single-task only**; symmetric critic without privileged info; imitation baselines weak with a wrist camera; no sim+real co-training. — [arXiv HTML](https://arxiv.org/html/2602.21203v2)
- DemoStart: insertion lags in both success and speed on the real robot. Snippet — [arXiv](https://arxiv.org/html/2409.06613v2)
- DRIFT: distilled students underperform teachers, especially out of distribution. — [arXiv](https://arxiv.org/abs/2611.31588)
- Visual Dexterity: small finger errors drop the object; training took over 20 days. Snippet — [arXiv](https://arxiv.org/abs/2211.11744v3)
- DextrAH-RGB: large per-object variance (0–100%). Snippet — [arXiv](https://arxiv.org/html/2412.01791v1)
- SplatSim: an 11-point gap remains versus real-data policies, and each new scene needs a splat reconstruction. Snippet — [arXiv](https://arxiv.org/html/2409.10161v1)

### Inferences
- The field's stated frontier lines up with the user's interest: (1) many tasks with one policy, (2) dynamics gaps on contact-rich phases, (3) cheaper, automated DR or system ID. Low-cost arms make large real evaluation (e.g., 10+ trials × many tasks) cheap. Squint used only 10 trials per task, so statistical power is a weak point the user could improve on.

### Gaps
- I did not fetch the full limitations sections of SplatSim, DextrAH-RGB or GraspVLA.

---

## Q5. Is RL or imitation (BC/diffusion) more common as the sim-trained policy, and why?

### Takeaway
**RL is the most common source of behavior in sim**, usually PPO or SAC in massively parallel GPU sim. Imitation (BC, DAgger, diffusion) is mostly used as the *second stage*, to distill the RL teacher into a deployable vision student. Pure imitation from sim data shows up mainly in synthetic-data foundation models (GraspVLA) and scripted-expert pipelines like the user's. The latest evidence on low-DoF arms favors direct visual RL over distillation.

### Cited Findings
- RL teacher + imitation student: Lin et al. (PPO → Diffusion Policy), DemoStart (auto-curriculum RL → distillation), RialTo (RL → DAgger), Visual Dexterity, ViserDex (PPO → BC). — [Lin](https://arxiv.org/html/2502.20396v2), [DemoStart](https://arxiv.org/html/2409.06613v2), [RialTo](https://www.alphaxiv.org/abs/2403.03949), [ViserDex](https://arxiv.org/pdf/2604.11138)
- RL end-to-end: Squint (visual SAC), DRIFT (one-phase visual RL), IndustReal (RL assembly). — [Squint](https://arxiv.org/html/2602.21203v2), [DRIFT](https://arxiv.org/abs/2611.31588), [IndustReal](https://arxiv.org/pdf/2305.17110)
- Imitation from synthetic data: GraspVLA (flow-matching action expert on SynGrasp-1B). — [arXiv](https://arxiv.org/abs/2505.03233)
- Why RL dominates, per the papers: imitation suffers from state-distribution mismatch (compounding error), and RL corrects it by exploring. Squint's BC baseline got 47.5% real vs 91.3% for RL. Squint attributes both imitation baselines' weakness to distribution mismatch. — [Squint](https://arxiv.org/html/2602.21203v2)
- Why imitation is still used: it turns a privileged teacher into a deployable sensor policy cheaply, and diffusion policies can merge multiple specialists into one generalist (Lin et al.). — [Lin](https://arxiv.org/html/2502.20396v2)
- RL still needs demos or curricula for hard sparse-reward tasks (DemoStart seeds RL with a few demos), and reward design is manual (Lin et al. limitations). DrEureka automates reward design with LLMs. — [DemoStart](https://arxiv.org/html/2409.06613v2), [DrEureka](https://arxiv.org/abs/2406.01967)

### Inferences
- The user's BC result fits the literature. Squint's BC baseline on the same arm got 47.5% real, which sits inside the user's 26%→62% range. A natural next step that the literature supports: keep the scripted expert as a teacher, and either (a) add DAgger or RL fine-tuning to fix distribution mismatch, or (b) go directly to visual RL with Squint-style DR on ManiSkill3 or MuJoCo-on-GPU.
- For "many tasks": a promising, under-explored design is per-task RL specialists (cheap on SO-101, ~15 minutes each per Squint) distilled into one multi-task diffusion or VLA student, then tested zero-shot. Lin et al.'s distillation-grouping results and DRIFT's critique show both the promise and the pitfall.

### Gaps
- I found no systematic count, such as a survey table, of RL vs IL share across sim-to-real manipulation papers. The "RL dominates" claim is my reading of the papers sampled here.
