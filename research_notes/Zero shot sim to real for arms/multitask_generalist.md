# Multi-task / task-agnostic sim-to-real and the role of sim data for generalist robot policies (2023–2026)

Research date: 2026-12-18. Items labelled "(from prior knowledge, not re-verified this session)" come from my training data, not from a page fetched this session. Check them before citing. Everything else was checked against the linked page this session. Most numbers are self-reported by the authors and have not been replicated independently.

## 1. Large-scale sim data for generalist policies: what zero-shot real results exist?

### Takeaway
Since late 2025 there are real, if early, results of policies trained only on sim data working zero-shot on real robots across many tasks. Examples are InternData-A1 (a synthetic dataset matching π0 pre-training), SimVLA (35 mobile-manipulation tasks, 0 real demos) and Sim2Real-VLA (ICLR 2026). The more common and better-replicated pattern is still sim+real co-training, which gives large gains over real-only data. Zero-shot absolute success rates are moderate (roughly 40–60%), not near-solved.

### Cited Findings
**Sim-only pre-training of VLAs (2025–2026)**
- InternData-A1 (arXiv 2511.16651, Nov 2025) is a synthetic dataset: 630k+ trajectories, 7,433 hours, 4 embodiments, 18 skills, 70 tasks, 227 scenes. It covers rigid, articulated, deformable and fluid objects. It is built with a "highly autonomous, fully decoupled, and compositional simulation pipeline" with "minimal manual tuning". A π0-architecture model pre-trained on synthetic data alone matches official π0 across 49 sim tasks, 5 real tasks and 4 long-horizon dexterous tasks. The abstract claims "surprisingly zero-shot sim-to-real transfer on several challenging tasks" but gives no numbers. — [arXiv 2511.16651](https://arxiv.org/abs/2511.16651)
- InternVLA-A1 (arXiv 2601.02456) uses InternData-A1 as one part of a mixed pre-training corpus. — [arXiv 2601.02456](https://arxiv.org/pdf/2601.02456)
- SimVLA (Baik & Lee, Yonsei/SNU; the project page says ICLR 2027) uses Isaac Lab, Scene Synthesizer kitchens, Objaverse objects and cuRobo motion planning. Each task is written once from skill APIs and then instantiated across 100 procedurally generated houses, giving 35 mobile-manipulation tasks. Zero-shot results: 53–58% task progress (share of subgoals completed) across 5 real settings with 0 real demos. Baseline π0.5 with 200 real demos scores 67.8% in-distribution but drops to 21.3% (pantry) and 29.0% (real home). Without sim pre-training, the model stays below 19% everywhere. The page also notes that in-domain real data helped in-distribution results but not out-of-distribution. — [SimVLA project page](https://kyounginbaik.github.io/simvla/); [arXiv 2610.11248](https://arxiv.org/abs/2610.11248)
- Sim2Real-VLA (Zhao, Xu, Jin, Deng, Tai, Jia, Liu; ICLR 2026) is trained exclusively on synthetic data. It has a dual-system design: a high-level planner infers "object-centered chains-of-affordances" and a low-level actor works in a tokenized action space. The authors say this filters out manipulation-irrelevant features. They claim it beats VLA baselines across real domain shifts, but the abstract gives no numbers. — [ICLR 2026 poster](https://iclr.cc/virtual/2026/poster/10010435)

**LLM-generated sim tasks**
- GenSim (ICLR 2024) uses GPT-4 to generate tabletop tasks. Pre-training on them improved real-world generalization by about 25%. The slides report 68.8% (GenSim-pretrained) vs 43.3% (CLIPort baseline) in real rollouts. Stated limitations are imperfect physical grounding and simple tasks. — [arXiv 2310.01361](https://arxiv.org/abs/2310.01361); [ICLR slides](https://iclr.cc/media/iclr-2024/Slides/18747.pdf)
- GenSim2 (2024) uses multimodal and reasoning LLMs. It reports 42.5% zero-shot sim-to-real and 57.5% with sim+real co-training. It claims RoboCasa reached under 25% in similar co-training experiments, and rates RoboGen's data transferability as "low" because RoboGen uses RL. These are the authors' own comparisons. — [arXiv 2410.03645](https://arxiv.org/pdf/2410.03645)
- RoboGen (Wang et al., 2023, arXiv 2311.01455) generates tasks, scenes and rewards with an LLM, then solves them with RL or motion planning. I found no direct real-world transfer numbers. — (from prior knowledge, not re-verified this session); the evaluation paper [arXiv 2410.08172](https://export.arxiv.org/pdf/2410.08172) rates RoboGen tasks highest on single-task quality, but only in simulation.

**Demo-amplification data generation (MimicGen family)**
- DexMimicGen built a digital twin of a real can-sorting task and generated sim trajectories from a few human demos. The resulting real policy reached 90% success vs 0% from the human demos alone. MimicGen is the single-arm parallel-jaw predecessor. — [arXiv 2410.24185](https://www.arxiv.org/pdf/2410.24185)
- MimicGen (Mandlekar et al., CoRL 2023, arXiv 2310.17596) produced about 50k demos from about 200 human demos. — (from prior knowledge, not re-verified this session)
- GR00T N1 (NVIDIA, 2025): GR00T-Mimic generated 780k synthetic trajectories (about 6.5k hours) in 11 hours. In the paper, co-training with neural (video-model) trajectories adds +4.2 / +8.8 / +6.8 points at 30 / 100 / 300 real demos. NVIDIA's blog headline of "+40%" is a vendor claim. GR00T N1.5 with DreamGen reached 38.3% vs 13.1% on 12 new tasks. — [GR00T N1 arXiv 2503.14734](https://arxiv.org/html/2503.14734v2); [NVIDIA blog](https://developer.nvidia.com/blog/accelerate-generalist-humanoid-robot-development-with-nvidia-isaac-gr00t-n1); [GR00T N1.5](https://research.nvidia.com/labs/gear/gr00t-n1_5/index.html)

**Sim+real co-training**
- Maddukuri et al. (NVIDIA/UT Austin, RSS 2025), "Sim-and-Real Co-Training: A Simple Recipe": co-training raised real success by an average of 38% across an arm and a humanoid, even with notable sim/real differences. One table shows about 45% real-only, about 81% with prior sim data and about 83% with better-aligned sim data (my reading of one table; verify against the paper). — [arXiv 2503.24361](https://arxiv.org/abs/2503.24361); [RSS proceedings](https://roboticsproceedings.org/rss21/p109.html)
- RL-based sim-real co-training for VLAs (arXiv 2602.12628, 2026) goes "beyond imitation" by using RL in sim alongside real data. — [arXiv 2602.12628](https://arxiv.org/pdf/2602.12628) (only the abstract and title were seen)

### Inferences
- The field has moved from "sim-to-real one task at a time" (2018–2023) to "sim as a pre-training or co-training data source" (2025–2026). Zero-shot works best when sim data is huge and diverse (many scenes, objects and tasks) and the policy consumes abstracted inputs (affordances, segmentation, skill APIs).
- The SimVLA result is the strongest evidence for a "many tasks from one pipeline" story: in-domain real data did not help out-of-distribution, but sim diversity did. It is still one group's self-reported result.
- These large pipelines (Isaac Lab, cuRobo, Objaverse, thousands of GPU hours) are out of reach for one undergrad. The ideas behind them (author a task once with skill APIs, then procedurally vary it) can be scaled down.

### Gaps
- InternData-A1 and Sim2Real-VLA zero-shot success rates were not visible from the abstracts. The full PDFs are needed.
- I found no real-world numbers for RoboGen.
- No independent replication of any sim-only VLA result was found.

## 2. Is there a reusable sim-to-real interface/recipe across tasks?

### Takeaway
Yes, partly. On the SO-101 itself, Squint (2026) shows one shared recipe applied to 8 tasks with 91% zero-shot real success. That recipe is: a shared observation space (wrist RGB + joint positions), a shared randomization set and a shared delta-joint PD controller. Each policy is still trained per task, and multi-task is listed as future work. Across the field, the recurring reusable pieces are domain randomization, state/action abstraction, real-to-sim digital twins and co-training. An "embodiment gap" survey argues that adaptation effort per robot is real and rarely reported.

### Cited Findings
- Squint (Almuzairee & Christensen, UCSD, arXiv 2602.21203, 2026) is a visual SAC variant: parallel sim, distributional critic, rendering at 128×128 and downsampling to 16×16, LayerNorm and a tuned update-to-data ratio. It uses a ManiSkill3 SO-101 digital twin and 8 tasks (Reach/Lift/Place/Stack × Cube/Can).
  - Shared across all tasks: wrist camera + proprioception only. Objects are placed in a 0.2×0.2 m box. Randomization covers camera pose and FOV, lighting and color jitter, object size and friction, and gripper speed. Joint-position noise is σ = 5°. Control is PD joint-position target-delta at 10 Hz in sim; on the real arm, actions are scaled ×0.15 at 30 Hz.
  - Training takes about 15 min per task on an RTX 3090.
  - Real results (10 trials each): 73/80 (91.3%) overall vs 96.1% in sim. Stack Can 6/10, Stack Cube 8/10, Lift Can 9/10, the rest 10/10.
  - Ablation: removing color jitter dropped real success from 91.3% to 72.5%. Slight lighting changes degrade policies. Can tipping and low gripper friction are the main gap. DrQ-v2 failed, PPO struggled on harder tasks, and BC/DAgger from a state expert underperformed because of active-vision mismatch.
  - Stated limitations: single-task only. Multi-task, multi-view, asymmetric critics and sim+real co-training are left as future work. — [arXiv 2602.21203](https://arxiv.org/html/2602.21203v1)
- The LeRobot sim2real tutorial (Stone Tao, ManiSkill) does zero-shot visual RL for SO-100 cube picking. A community fork reports about 2–3 h on an RTX 4090. SO-101 support lagged and needed community PRs. — [Stone Tao on X](https://x.com/Stone_Tao/status/1933658984256581741); [Jack Vial on X](https://x.com/jackvial89/status/1966663695636779161); [SO-101 PPO guide repo](https://github.com/sangnt1552314/lerobot_so101-sim2real)
- "The Reality Gap in Robotics: Challenges, Solutions, and Best Practices" (Aljalbout, …, Fox, Scaramuzza, Ramos; arXiv 2510.20808; to appear in Annual Review of Control, Robotics, and Autonomous Systems 2026) groups the gap-narrowing families: domain randomization, real-to-sim, state/action abstractions and sim-real co-training. It says "challenges persist". — [arXiv 2510.20808](https://arxiv.org/abs/2510.20808)
- "The Embodiment Gap in Robot Foundation Models" (Domae et al., TMLR, Aug 2026) argues that a model can generalize and still need substantial work to run on a specific body. It proposes reporting adaptation effort, not just success rate. — [arXiv 2608.18433](https://arxiv.org/abs/2608.18433)
- Da et al. survey sim-to-real in RL with foundation models, organized by MDP element (state, action, transition, reward). — [arXiv 2502.13187](https://www.arxiv.org/abs/2502.13187)
- SimVLA's "write each task once with skill APIs, instantiate across all environments" is a pipeline-level reusable interface. — [SimVLA](https://kyounginbaik.github.io/simvla/)
- RialTo (Torne et al., RSS 2024, arXiv 2403.03949) builds real-to-sim-to-real digital twins from phone scans and fine-tunes with RL in sim. — (from prior knowledge, not re-verified this session)
- ManiSkill3 (Tao et al., arXiv 2410.00425) does GPU-parallel simulation and rendering. It is the platform behind the SO-100/101 sim2real work. — (from prior knowledge, not re-verified this session)

### Inferences
- The candidate SO-101 "interface" already exists in pieces: Squint's observation, action and randomization spec plus ManiSkill3's twin. The open question is whether one multi-task (language- or goal-conditioned) policy trained under that spec keeps about 90% real success, and how much each new task costs to add (reward, reset and asset effort). Neither Squint nor the tutorial measures this.
- Per-task engineering has mostly moved into reward and task authoring. LLM task generation (GenSim, RoboGen) and skill-API composition (SimVLA, InternData-A1) are the attempts to automate that part.
- Visual randomization (color jitter) is the single biggest reusable knob on the SO-101, based on Squint's ablation.

### Gaps
- I found no paper that trains one multi-task policy in sim for the SO-101 and reports zero-shot real results over many tasks.
- I found no quantitative "cost to add a new task" metric in the literature. The embodiment-gap survey calls for something similar.

## 3. Position papers and surveys: RL vs IL vs VLA, data scaling, open problems

### Takeaway
The 2025–2026 consensus is that imitation-trained VLAs are the default backbone but are limited by data coverage and out-of-distribution generalization. RL is coming back as a post-training or fine-tuning stage (π*0.6, RL4VLA, RL-VLA surveys), not as a from-scratch solution. Sim is increasingly seen as a data source for co-training. There is an active counter-position that data alone won't close the gap and classical engineering must be combined with learning (Goldberg). The advisor's view ("RL is not the solution; imitation may be, but results aren't good") matches the mainstream for from-scratch real-world learning. It is out of step with two trends: RL post-training of VLAs, and sim-RL for narrow skills on cheap arms (Squint).

### Cited Findings
- Goldberg, Science Robotics editorial (Aug 27, 2025), "Good Old-Fashioned Engineering Can Close the 100,000-Year Robot Data Gap". At current rates, matching LLM-scale data would take about 100,000 years. He argues for combining GOFE (IK, motion planning, signal processing) with learning, and deploying useful robots to generate data. Science Robotics ran a companion viewpoint on whether data will solve robotics. — [Berkeley PDF](https://autolab.berkeley.edu/assets/publications/media/GOFE-Can-Close-the-100000-Year-Robot-Data-Gap-Science-Robotics-Aug-2025-scirobotics.aea7390.pdf); [EurekAlert](https://www.eurekalert.org/news-releases/1096187)
- A VLA review (arXiv 2510.07077) says VLAs are trained mainly by imitation, which "struggles with novel behaviors" and needs large data. — [arXiv 2510.07077](https://arxiv.org/pdf/2510.07077)
- A survey of RL for VLAs says imitation "struggles with out-of-distribution (OOD) generalization due to … limited coverage". It lists general online RL-VLA infrastructure as an open challenge. — [ResearchGate listing](https://www.researchgate.net/publication/398274706_A_Survey_on_Reinforcement_Learning_of_Vision-Language-Action_Models_for_Robotic_Manipulation) (secondary host)
- π*0.6 (Physical Intelligence, arXiv 2511.14759), "a VLA that learns from experience", applies RL-style improvement from deployment experience on top of a VLA. — [arXiv 2511.14759](https://arxiv.org/pdf/2511.14759) (only the title and references were seen this session; the RECAP method name is from prior knowledge)
- "What Can RL Bring to VLA Generalization?" (arXiv 2505.19789, 2025) finds PPO preferable to GRPO and DPO for VLA fine-tuning, and finds that RL improves generalization over SFT (the latter detail is from prior knowledge). — [arXiv 2505.19789 PDF](https://nicsefc.ee.tsinghua.edu.cn/nics_file/pdf/b3af8336-ed6d-4238-9850-4e6e3a1a5e05.pdf)
- Hybrid patterns recur: ConRFT (IL → offline RL → online with human interventions), and RL teacher → VLA student distillation. — summarized in [arXiv 2510.07077](https://arxiv.org/pdf/2510.07077) and the RL-VLA survey above
- VLANeXt (arXiv 2602.18532) is a systematic study of VLA design recipes. — [arXiv 2602.18532](https://arxiv.org/pdf/2602.18532) (title only)
- Embodiment gap: success rate hides per-robot adaptation effort. — [arXiv 2608.18433](https://arxiv.org/abs/2608.18433)
- Reality-gap survey: root causes are still poorly understood. — [arXiv 2510.20808](https://arxiv.org/abs/2510.20808)

### Inferences
- "RL vs IL" is now largely a false dichotomy in the literature. The stack is IL or VLA pre-training (often with sim data), then RL fine-tuning in sim or real, with sim also used for evaluation.
- The advisor's "we cannot see good results" for imitation fits small-data, single-task behavior cloning on cheap arms. Co-training and sim-data papers show the fix is more and more diverse data, which sim can supply.

### Gaps
- I did not find a single 2025–2026 position paper titled explicitly "RL vs IL for physical AI". The views are spread across surveys, editorials and method papers.
- I could not see the Science Robotics companion viewpoint's author or arguments.

## 4. Where can an undergrad with one cheap arm contribute?

### Takeaway
The most defensible niches are (a) multi-task extensions of the SO-101 sim2real recipe, (b) sim-to-real evaluation and benchmarking on the SO-101, and (c) small measurement or analysis papers (what transfers, what it costs per task). The 2026 SO-101 papers (Squint, SO-101 Bench) show these are publishable, and both leave explicit gaps open.

### Cited Findings
- Squint states that multi-task, multi-view, asymmetric critics and sim+real co-training on the SO-101 are unexplored. — [arXiv 2602.21203](https://arxiv.org/html/2602.21203v1)
- SO-101 Bench (Truman Hickok, sole author, arXiv 2610.36420, Oct 2026) is an Isaac Lab twin with 4 language-conditioned spatial tasks, 138 objects and 916 evaluation episodes. Every policy is fine-tuned on 3,629 sim demos. Five policies trained without real data were run on the real arm, and their real ranking matched sim exactly (Spearman ρ = 1.00), though sim overestimates absolute success. The best VLAs score about 61%. An LLM code agent that delegates grasping scores 83.2%. Spatial placement, unseen classes and rotate-to-fit remain unsolved. The paper also notes that prior SO-101 benchmarks ran only on real hardware with simple tasks. — [arXiv 2610.36420](https://arxiv.org/abs/2610.36420)
- The LeRobot / ManiSkill sim2real code exists for the SO-100, with partial SO-101 support from the community. — [Jack Vial on X](https://x.com/jackvial89/status/1966663695636779161); [GitHub flow-skill](https://github.com/vruga/flow-skill)
- The embodiment-gap survey calls for reporting adaptation effort, which is a natural metric a single-arm study could provide. — [arXiv 2608.18433](https://arxiv.org/abs/2608.18433)
- GenSim2 reports zero-shot sim2real of 42.5% with LLM-generated tasks, a reproducible-scale baseline idea. — [arXiv 2410.03645](https://arxiv.org/pdf/2410.03645)

### Inferences (candidate directions, ranked by feasibility)
1. **Multi-task Squint.** Train one goal- or language-conditioned policy over Squint's 8 SO-101 tasks plus new ones under a fixed observation, action and randomization spec. Report real success per task and the engineering cost per added task. This directly fills Squint's stated gap and the "reusable interface" question.
2. **Recipe ablation on cheap hardware.** Which randomization and observation choices transfer across tasks (wrist vs third-person camera, color jitter, action scaling, gripper friction)? Squint shows jitter alone is worth about 19 points. A systematic cross-task ablation is cheap and useful.
3. **Sim-to-real eval correlation.** Extend SO-101 Bench-style rank correlation to RL or manipulation tasks, testing whether a ManiSkill twin predicts real performance for more policy types.
4. **Sim+real co-training at tiny scale.** Replicate the Maddukuri recipe on the SO-101 with a few dozen real demos plus sim demos (MimicGen-style amplification). This tests the advisor's "imitation, but no good results" against the co-training evidence.
5. **RL fine-tuning of a small VLA (e.g., SmolVLA) in sim, then deploy.** This follows the RL-post-training trend but is compute-heavier and riskier.
- Avoid pitching "a new general recipe for all tasks". Industry-scale pipelines (InternData-A1, SimVLA, GR00T) already claim that space. A focused, measured claim on the SO-101 is more credible.

### Gaps
- I found no source that directly surveys undergraduate-scale contributions. The directions above are my inference from the open problems the papers state.
- SmolVLA's sim-to-real behavior on the SO-101 was not researched here.
