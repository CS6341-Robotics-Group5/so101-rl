# Calibration-Invariant / Relative Observations and Robustness to Camera-Pose and Kinematic Calibration Error (2021–2026)

Context: the user's SO-101 finding is that 40 of 62 real failures were geometry errors: joint offsets of about 2° and camera pose. Observations relative to the gripper (tip→object, object→target "gaps") cancel a shared camera offset, and a closed-loop wrist-camera check fixed much of the rest. The open question is whether a "calibration-free, task-agnostic transfer interface" is novel.

Source-verification legend: **[V]** = page or PDF fetched and read this session. **[S]** = seen only in search-result snippets. **[M]** = cited from prior knowledge, link not re-fetched this session (treat details as likely but unverified). Many 2026 arXiv IDs (26xx.xxxxx) are recent preprints and not peer-reviewed.

## Q1. Policy robustness to camera viewpoint / extrinsic changes

### Takeaway
Camera viewpoint shift is now a recognized, heavily studied failure mode. The field has split into four approaches: (a) augment or synthesize views (VISTA, RoVi-Aug), (b) condition on known extrinsics (Plücker rays, VersaCamVLA), (c) predict the camera pose inside the policy (CamVLA), and (d) use hand-centric or local views (wrist cams, PALM crops). Almost all of this work tests *large* viewpoint changes (new camera placements). Only a few papers test *small static calibration bias*. The best-quantified example perturbs the extrinsics fed to the model while leaving the image unchanged.

### Cited Findings
- **Do You Know Where Your Camera Is? (Jiang et al., arXiv 2510.02268, Oct 2025).** Conditions ACT, Diffusion Policy and SmolVLA on camera extrinsics encoded as per-pixel Plücker ray embeddings. Introduces 6 RoboSuite/ManiSkill tasks with "fixed" vs "randomized" scene variants. Key finding: policies *without* extrinsics infer camera pose from static background cues, a shortcut that breaks when the camera or workspace changes. Extrinsic conditioning restores generalization and enables RGB-only control. The abstract does not analyze the effect of *errors* in the supplied extrinsics. [V] — [arXiv](https://arxiv.org/abs/2510.02268)
- **VersaCamVLA (Han et al., arXiv 2610.12451, Oct 2026).** Maps a variable set of *posed* RGB views to fixed-size scene tokens injected into a pretrained VLA (π0.5 base). It explicitly *requires calibrated intrinsics and extrinsics* (stated as a limitation). Under unseen camera poses on RoboTwin 2.0, average success drops 16.00 pp for π0.5 but only 0.81 pp for VersaCamVLA. On LIBERO it goes 95.70% → 95.15%. **Calibration-noise test (Table 13):** a static per-episode Gaussian bias is applied to the extrinsics *given to the model*. Moderate noise (σt=20 mm, σr=2°) moves success 52.56% → 52.13% (−0.43 pp). Strong noise (σt=50 mm, σr=5°) gives 50.38% (−2.18 pp). [V, PDF read] — [arXiv PDF](https://arxiv.org/pdf/2610.12451)
  - Caveat: this perturbs the conditioning metadata, not the physical camera, with four views including wrist cameras, at a ~52% base success. It is not the same as a real camera sitting 2° off from where sim thinks it is.
- **CamVLA, "From Fixed to Free Cameras: Calibration-Free View-Robust VLA" (Li et al., arXiv 2607.05396, Jul 2026).** Calibration-free, depth-free, single-view. The policy predicts (1) an end-effector action in the *camera frame* and (2) a 6-DoF hand-eye matrix. These are composed deterministically into a base-frame action, which the authors frame as separating "how I should move" from "where I am looking from." The abstract reports improved success across unseen viewpoints in sim and real, but gives no numbers here and does not analyze hand-eye prediction error. [V] — [arXiv](https://arxiv.org/abs/2607.05396)
- **An Empirical Study on What Matters for Viewpoint-Generalizable Policies (Nakura, …, Held; arXiv 2609.32762, Sep 2026).** Finds viewpoint generalization improves when dense visual tokens are retained and when the action head takes part in geometric reasoning. Reports zero-shot sim-to-real under random camera configurations. [V abstract] A search snippet also says it reports robustness to "reasonable calibration error" but degradation with depth noise, and that point-cloud DP3 showed a small fixed-vs-randomized-camera gap. [S, not confirmed in the abstract] — [arXiv](https://arxiv.org/abs/2609.32762)
- **VISTA, View-Invariant Policy Learning via Zero-Shot Novel View Synthesis (arXiv 2409.03685, 2024).** Augments training with views from a 3D-aware diffusion novel-view-synthesis model to make policies robust to OOD viewpoints. Notes wrist views carry only gripper-local information, so third-person views are still needed, and that wrist cameras are complementary to view augmentation. [S] — [arXiv](https://arxiv.org/abs/2409.03685)
- **PALM (Wang, Zhuang, Kragic, Pokorny; arXiv 2601.19514, RA-L 2026).** Splits the policy into coarse global components plus a *local* fine-grained policy. It enforces local visual focus and a consistent proprioceptive representation, based on the premise that local action distributions are invariant across domains. It treats workspace shift, viewpoint change and cross-embodiment together. OOD drop: 8% in sim and 24% real, vs 45% and 77% for baselines. [V] A search snippet described it as a TCP-centric crop of the third-person image. [S] — [arXiv](https://arxiv.org/abs/2601.19514)
- **Vision-Based Manipulators Need to Also See from Their Hands (Hsu et al., ICLR 2022, arXiv 2203.12677).** Hand-centric (eye-in-hand) observations improve OOD generalization over third-person views, and an information bottleneck on the third-person stream helps further. [M] — [arXiv](https://arxiv.org/abs/2203.12677)
- **Imagination at Inference (arXiv 2509.15717).** Synthesizes in-hand views at inference. Reports that egocentric in-hand views boost learning speed and generalization. [S] — [arXiv](https://arxiv.org/abs/2509.15717)
- **RoVi-Aug (Chen et al., CoRL 2024, arXiv 2409.03403).** Robot-and-viewpoint augmentation with diffusion models for cross-embodiment and cross-viewpoint transfer. [M] — [arXiv](https://arxiv.org/abs/2409.03403)
- **UMI, Universal Manipulation Interface (Chi et al., RSS 2024, arXiv 2402.10329).** Wrist-mounted camera only, with *relative* end-effector trajectory actions. It sidesteps extrinsic calibration by construction and is the clearest existing example of an embodiment-agnostic "relative" interface. [M] — [arXiv](https://arxiv.org/abs/2402.10329)
- **Explicit 3D representations.** A Brown thesis on diffusion-policy viewpoint shifts reports that policies with explicit 3D representations hold up better under perturbation [S] — [PDF](https://cs.brown.edu/media/filer_public/ef/e2/efe2adef-118d-4fa9-b7c1-86a06e658c19/harlalkanikunj.pdf). ManiVID-3D reports robustness to large viewpoint changes with sim-to-real [S] — [arXiv](https://arxiv.org/abs/2509.11125)
- **Sim-to-real where extrinsic error is named as a residual gap.** Dex-X lists camera extrinsic calibration error among the main sources of residual sim-to-real gap [S] — [arXiv](https://arxiv.org/abs/2609.07747). VIRAL (humanoid) fits extrinsics by matching rendered and real images, then *randomizes* extrinsics in training [S] — [arXiv](https://arxiv.org/abs/2511.15200)

### Inferences
- The field mostly treats the camera as a variable to be either *known* (conditioning) or *estimated* (CamVLA, VIRAL). It rarely treats it as a *nuisance to be cancelled* by choosing a frame where it drops out, which is what the user's gripper-relative "gap" features do.
- The VersaCamVLA noise result suggests that multi-view, wrist-augmented policies are fairly insensitive to small extrinsic-metadata errors. It does not show that a single fixed third-person camera with a real 2° pose error is harmless, and the user's data suggests it is not.
- The "background-cue shortcut" finding (2510.02268) is a useful mechanism for the user's report: implicit policies learn camera pose from the scene, so a shifted real camera breaks them silently.

### Gaps
- No paper found that measures success rate versus *small physical* extrinsic error (≈1–3°, ≈1–2 cm) on a real low-cost arm with a single fixed camera.
- I did not obtain quantitative numbers for VISTA, CamVLA or 2609.32762 (abstracts only).

## Q2. SE(3)/SIM(3)-equivariant and relative/object-centric architectures — do they target calibration error?

### Takeaway
Equivariant policies (Equivariant Transporter, Equivariant Diffusion Policy, EquiBot, ET-SEED) are motivated by **data efficiency and generalization over object poses and scales**, not by calibration error. Their equivariance is to transforms of the *scene in a known frame*. A camera-to-base miscalibration is a transform of the *observation relative to the action frame*, so equivariance helps only indirectly. Relative and end-effector-frame representations (Frame Mining, relative EE actions) come closer to calibration cancellation, but are justified by learning efficiency.

### Cited Findings
- **EquiBot (Yang et al., arXiv 2407.01479, CoRL 2024).** A SIM(3)-equivariant diffusion policy on point clouds. Tested on 6 real mobile-manipulation tasks (chair pushing, laundry door, towel folding, bed making, suitcase closing) from a handful of single-view human videos. The motivation is generalization to new object scales and poses. [S] — [arXiv](https://arxiv.org/abs/2407.01479), [project PDF](https://equi-bot.github.io/pdf/equibot.pdf)
- **Equivariant Diffusion Policy (Wang et al., CoRL 2024, arXiv 2407.01308).** Equivariant denoising function. It is SO(2)-equivariant in the 6-DoF setting and learns from few demos on real robots where baseline Diffusion Policy fails. [S for claims; M for arXiv ID] — [arXiv](https://arxiv.org/abs/2407.01308)
- **ET-SEED (arXiv 2411.03990).** Trajectory-level SE(3)-equivariant diffusion policy. Snippets show only simulation evaluations. [S] — [arXiv](https://arxiv.org/abs/2411.03990)
- **Equivariant Transporter Network (Huang et al., RSS 2022, arXiv 2202.09400).** SE(2)/SO(2)-equivariant pick-and-place from few demos. The motivation is sample efficiency. [M] — [arXiv](https://arxiv.org/abs/2202.09400)
- **Frame Mining (Liu et al., arXiv 2210.07442, CoRL 2022).** For 3D point-cloud RL, the end-effector frame gives better training efficiency than world or base frames. Fusing frames is best. Real Kinova Jaco2 pick: 80% with EE frame and 84% with fused base+EE frame. It is not framed around calibration. [S] — [arXiv](https://arxiv.org/abs/2210.07442)
- **Relative end-effector actions to bridge domains.**
  - Swim-out-of-Sim outputs EE position/yaw *relative to the EE pose at observation time* [S] — [arXiv](https://arxiv.org/abs/2612.09232).
  - SARI re-expresses sim and real actions relative to the wrist-camera view to share one action space [S] — [arXiv](https://arxiv.org/abs/2610.02804).
  - "Best of Sim and Real" uses relative EE-to-object transforms in privileged state so they hold regardless of absolute position [S] — [arXiv](https://arxiv.org/abs/2509.25747).
- **Gripper point clouds placed with forward kinematics** are used as observation in Digital Cousins and DP3 setups [S] — [arXiv](https://arxiv.org/abs/2410.07408). Note this *re-introduces* kinematic error: an FK-placed gripper inherits joint offsets.

### Inferences
- Equivariance gives "if the object moves, the action moves," which is the wrong invariance for calibration. A camera offset moves the *perceived* object but not the *true* one. A tip→object vector *measured in the same camera* cancels the shared offset to first order, because both endpoints shift together. Equivariant nets do not get that for free unless the gripper is also perceived in the same sensor rather than placed by FK.
- First-order cancellation holds for translation offsets. A rotational camera error scales with the lever arm between tip and object, so it shrinks as the gap closes. That is a principled reason why closed-loop, gap-driven control converges even with a biased camera (classic image-based visual servoing logic).

### Gaps
- No equivariant-policy paper found that evaluates against injected camera-extrinsic or joint-offset error.
- I did not re-verify the exact real-robot setups of Equivariant Diffusion Policy or ET-SEED.

## Q3. Learned / uncalibrated visual servoing and closed-loop correction with learned policies

### Takeaway
Uncalibrated visual servoing is decades old, and learned variants existed by 2017–2022 (Sadeghi's viewpoint-invariant recurrent servoing, DURableVS). These works explicitly aim to drop camera calibration by closing the loop on image-space error. In 2023–2026 the idea mostly reappears implicitly, through wrist cameras, local policies and relative actions, rather than as an explicit "servo layer under a learned policy" interface. I found little 2023–2026 work that frames it as a calibration fix for sim-to-real.

### Cited Findings
- **Sim2Real Viewpoint Invariant Visual Servoing by Recurrent Control (Sadeghi et al., CVPR 2018).** A recurrent controller trained mostly in sim servos an arm to a visually indicated target from an *unknown, varying* camera viewpoint. It implicitly calibrates image-space motion against actions from its own history. [S; pre-2021 but foundational] — [CVF PDF](https://openaccess.thecvf.com/content_cvpr_2018/papers/Sadeghi_Sim2Real_Viewpoint_Invariant_CVPR_2018_paper.pdf)
- **DURableVS (arXiv 2202.03697, 2022).** Unsupervised, data-efficient *recalibrating* visual servoing for uncalibrated robot and camera. It learns in under a minute and adapts online to setup changes. [S] — [arXiv](https://arxiv.org/abs/2202.03697)
- **Learning a generative model for robot control using visual feedback (arXiv 2003.04474).** Needs no prior knowledge of robot, features or camera. [S] — [arXiv](https://arxiv.org/abs/2003.04474)
- **Model-free adaptive uncalibrated visual servoing with a neural net (arXiv 2211.11209, 2022).** [S] — [arXiv](https://arxiv.org/abs/2211.11209)
- **Intermittent visual servoing (Berkeley EECS-2021-104).** A deep visual servo policy corrects positioning errors during high-precision segments (surgical). It is a coarse-open-loop plus fine-closed-loop split, analogous to the user's wrist-cam check. [S] — [Tech report](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2021/EECS-2021-104.pdf)
- **PALM's global/local split (Q1)** is a modern learned version of coarse-then-local correction. [V] — [arXiv](https://arxiv.org/abs/2601.19514)

### Inferences
- The user's wrist-camera closed-loop check is essentially intermittent image-based servoing. The novelty is not the mechanism but combining it with a sim-trained policy whose observation interface is defined in gap form, so the same signals drive both the policy and the correction.

### Gaps
- My searches did not surface 2023–2026 papers explicitly pairing a sim-trained RL/IL policy with an uncalibrated servo stage for a low-cost arm. They may exist, but I could not confirm any.

## Q4. Joint-encoder offset / kinematic error robustness for cheap arms

### Takeaway
Kinematic-parameter randomization exists (mostly for legged robots), and early dynamics-randomization work claims robustness to "calibration error." But no paper found studies joint-encoder offsets of about 2° as a *dominant* failure source on SO-100/101/Koch-class arms. Low-cost-arm papers handle offsets by recalibration procedure (LeRobot zero-pose) or by mechanical design (anti-backlash), not by policy representation.

### Cited Findings
- **Policy Transfer via Kinematic Domain Randomization and Adaptation (Exarchos et al., arXiv 2011.01891).** Randomizing kinematic parameters such as link lengths generally beats dynamics-only randomization. Demonstrated on quadrupeds. [S] — [arXiv](https://arxiv.org/abs/2011.01891)
- **Sim-to-Real Transfer of Robotic Control with Dynamics Randomization (Peng et al., arXiv 1710.06537).** Policies are robust to "significant calibration error" (dynamics). Object pushing on an arm. [S; pre-2021] — [arXiv](https://arxiv.org/abs/1710.06537)
- **Joint-offset randomization in practice.** A 2026 locomotion paper randomizes default joint angles by U(−0.01, 0.01) rad (≈0.57°) at startup. That is smaller than the user's ≈2° offsets. [S] — [arXiv](https://arxiv.org/abs/2602.02481)
- **ManiSkill3 (arXiv 2410.00425).** Sim-to-real on a ~$300 Koch v1.1 arm with a target-delta-joint-position controller at 30 Hz in sim and real. The authors argue this keeps the gap small for quasi-static tasks, provided the real robot reaches its target within one control step. [S] — [arXiv](https://arxiv.org/abs/2410.00425)
- **Low-cost arm hardware.**
  - AhaRobot (~$1,000) uses dual-motor anti-backlash and static friction compensation [S] — [arXiv](https://arxiv.org/abs/2503.10070).
  - Forte arm (<$400) uses capstan drives to limit backlash [S] — [arXiv](https://arxiv.org/abs/2507.15693).
  - Koch arm costs about $250 for the follower [S] — [GitHub](https://github.com/AlexanderKoch-Koch/low_cost_robot).
- **VLA-REPLICA (Huang et al., arXiv 2605.20774).** A low-cost reproducible real-world VLA benchmark reporting consistent results across independently built setups [V abstract]. A search snippet said it notes per-arm SO-101 servo offset differences, fixed via the LeRobot "L" zero-pose calibration, but the abstract page did not confirm this. [S, unconfirmed] — [arXiv](https://arxiv.org/abs/2605.20774)

### Inferences
- Delta joint control (ManiSkill3) cancels a *constant* joint offset in the action channel. But any observation computed through FK (EE pose, gripper position for a "gap") still carries the offset. Measuring the tip in the camera, rather than computing it from joints, is what removes it.
- A 2° shoulder offset on an SO-101 (links roughly 0.1–0.12 m each, from general knowledge, not verified here) gives roughly a centimetre-scale tip error. That matches the user's observed failure class. The arithmetic is mine, not from a source.

### Gaps
- No source found quantifying sim-to-real success versus joint-offset magnitude on SO-100/101/Koch arms.
- No source found that ranks geometry or calibration error above dynamics as the primary sim-to-real gap for low-cost arms.

## Q5. Remaining gaps — is anyone framing calibration error as *the* core sim-to-real gap for low-cost arms? Is a "calibration-free, task-agnostic transfer interface" novel?

### Takeaway
Partly novel. "Calibration-free" itself is not novel: CamVLA (2026) uses that exact phrase for view-robust VLAs, and UMI and uncalibrated visual servoing avoid calibration by construction. What I did *not* find is (a) a failure-mode audit on a low-cost arm showing geometry/calibration errors dominate real failures, or (b) a task-agnostic interface defined as *perceived gripper-relative gaps* that cancels shared camera offset and bypasses FK-propagated joint offsets, used for zero-shot sim-to-real. The safest framing is a "calibration-cancelling relative observation interface plus closed-loop wrist check, motivated by an empirical failure taxonomy on a $100-class arm." The claim should not be "first calibration-free policy."

### Cited Findings
- The exact phrase "calibration-free" is already claimed in the VLA viewpoint literature: CamVLA, "calibration-free, depth-free, single-view." [V] — [arXiv](https://arxiv.org/abs/2607.05396)
- Leading viewpoint-robust methods still *require* calibrated extrinsics (VersaCamVLA limitation) [V] — [arXiv PDF](https://arxiv.org/pdf/2610.12451), or take extrinsics as input (Plücker conditioning) [V] — [arXiv](https://arxiv.org/abs/2510.02268).
- Extrinsic error is named as a residual sim-to-real gap source in higher-end systems (Dex-X), but not as the core gap. [S] — [arXiv](https://arxiv.org/abs/2609.07747)
- Calibration-free sim-to-real pipelines exist on research arms. One example is the Franka FR3 chunk-based VLA pipeline [V abstract] — [arXiv](https://arxiv.org/abs/2609.21817). A snippet claimed it skips camera calibration via relative EE displacements, but the abstract does not confirm this. [S, unconfirmed]
- Relative-frame interfaces are used for domain bridging (SARI wrist-frame actions; Swim-out-of-Sim relative EE actions) but justified by action-space alignment, not calibration. [S] — [SARI](https://arxiv.org/abs/2610.02804), [Swim-out-of-Sim](https://arxiv.org/abs/2612.09232)

### Inferences
- Differentiators the user can plausibly claim, subject to a final literature check:
  1. Empirical taxonomy: 40 of 62 real failures were geometric, on a low-cost arm.
  2. Observation design that cancels shared camera offset algebraically, by perceiving both endpoints in one sensor.
  3. Task-agnostic "gap" primitives (tip→object, object→target) reused across tasks (vial, puck).
  4. Closed-loop wrist verification as a correction stage.
- Expected reviewer pushback: "this is image-based visual servoing / UMI-style relative actions." Pre-empt it by citing Sadeghi 2018, DURableVS and UMI, and positioning the contribution as bringing that invariance into sim-trained policy observations for cheap hardware, with measured ablations (absolute vs relative observations under injected camera and joint offsets).
- Experiment that would make the claim strong: in sim, inject camera pose error (0–5°, 0–3 cm) and joint offsets (0–3°). Compare absolute-frame vs gap-frame observations and success curves, then match those curves against the real failure rates.

### Gaps
- Could not exhaustively check CoRL/RSS/ICRA 2025–2026 proceedings. A closely related low-cost-arm paper could exist outside what these searches surfaced.
- AnyCamVLA ("Zero-shot camera adaptation for viewpoint robust VLA models," 2026) is cited in the VersaCamVLA reference list but was not retrieved. It is worth checking as a possibly close prior work. [V, reference list only]
