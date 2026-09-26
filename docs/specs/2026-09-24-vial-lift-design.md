# Spec 2: Vial Grasp-and-Lift

**Date:** 2026-09-24 · **Status:** awaiting review · **Builds on:** [Spec 1](2026-09-23-scene-and-reach-design.md) (scene + reach) · **Background:** [project-context.md](../project-context.md)

## Goal

Train a policy in MuJoCo that grasps a vial **lying on its side** anywhere in a region of the mat and lifts it. The work is delivered as tutorial notebook `03_lift.ipynb` plus additions to the `so101/` package and `train.py`. This is the **timeboxed** step of the vial-first plan (project-context §3): it decides whether we continue to rack placement or switch to pushing.

**Done when:**
1. The feasibility test passes: a scripted (non-RL) grasp holds the vial ≥ 5 cm up for 2 s. This proves the sim gripper can hold a vial before we spend RL time on it.
2. `so101/checks.py` passes, including the new lift checks.
3. `python train.py --task lift` on the lab machine reaches **≥ 80 % success** on 50 held-out episodes (seeds ≥ 10000).
4. Notebook 03 loads that run, reports success rate and final lift height, and shows a video.

**Decision gate (2 weeks after work starts):** if item 3 holds, the next spec is rack placement. If not, we switch to planar pushing, which reuses the scene, sampler pattern, checks and `train.py`.

## Out of scope

Rack placement, multiple vials on the mat, upright vials, dynamics randomization and observation noise (Spec 3), the real robot and detector (Spec 4), and GPU simulation.

## How we build it

Same package pattern as Spec 1: notebook cells write `so101/*.py` (`%%writefile` first, `%%writefile -a` after), and the notebook is the source of truth. **Unlike Spec 1, the notebook is implemented in one pass without teaching pauses.** It stays tutorial-style: every code cell has a short markdown explanation for teammates, and every expected output shown is real (dry-run first).

## Task definition

| Item | Value |
|---|---|
| Vial start | `vial0`, **lying on its side** (axis horizontal), resting on the mat. Center x ∈ [0.18, 0.30], y ∈ [−0.16, 0.02] (right half of the mat; the rack's side stays clear) **and within 0.26 m of the shoulder-pan axis** (x = 0.0388, y = 0), yaw uniform in [−π, π]. *(Revised after prototyping: a top-down grasp is unreachable beyond ~0.27 m from the pan axis.)* |
| Other objects | `vial1–3` and the rack stay parked behind the robot |
| Arm start | `HOME` + uniform ±0.1 rad noise, gripper at 0, as in reach |
| Episode | 450 steps at 60 Hz (7.5 s, NVIDIA's evaluation length). No early termination |
| Success | at the final step: `grasped`, **airborne** (the vial touches nothing but the hand), vial center ≥ **5 cm** above its start height, **and held steady** (vial speed < 5 cm/s, `LIFT_STILL`). *(Airborne added in final review: a vial tipped onto its cap has its center 5.07 cm up while still on the mat. Steady added 2026-09-26: the first trained policy flung the vial upward and often dropped it; under this rule its best checkpoint scores 26 %, not 54 %.)* |
| Metrics | success rate over 50 episodes (seeds 10000–10049), and mean final lift height (continuous, per the proposal's evaluation principle) |

## Env interface (`so101/lift.py`, written by notebook 03)

- **`LiftEnv(ReachEnv)`** reuses reach's model loading, joint addresses, forward kinematics, action handling and `render()`. It overrides `reset`, `step` and `_obs`. `episode_steps` defaults to 450.
- **Action:** unchanged from reach. `Box(-1, 1, (6,))` → joint-target change of up to ±0.05 rad per step, now **including the gripper** (a full close takes ~35 steps ≈ 0.6 s).
- **Observation (30 values), all available on the real robot** (servo readings plus detector output):
  joint positions (6), joint velocities (6), tip position (3), vial position (3), vial axis direction (3, the unit vector along the cylinder, pointing toward the cap; simpler than a quaternion for a lying cylinder), vial − tip (3), previous action (6).
- **Grasp detector `is_grasped(model, data)`:** true when the vial has a contact with **both** the fixed jaw and the moving jaw geoms. It is used by the reward and success check only, **never in the observation**, because the real robot has no touch sensing. (so101-nexus also checks contact force and opposing normals. Add those only if the policy learns to exploit the simple version.)
- **Reward (ManiSkill-style staged, pure function `lift_reward(tip, vial_pos, vial_z0, grasped)`):**
  ```
  reach   = 1 − tanh(10 · ‖tip − vial‖)
  lift    = tanh(max(z − z0, 0) / 0.05) · grasped · airborne
  reward  = reach + grasped + lift − tanh(vial_speed)     (max 3 per step; the speed cost discourages knocking and flinging)
  reward  = 4 if success (grasped, airborne, lifted ≥ 5 cm, vial speed < 5 cm/s)
  ```
  Each stage only pays once the previous one is done, which leads the policy along reach → grasp → lift. There is no action penalty at first; add reach's `0.001 · ‖a‖²` only if the motion is jittery.
- **Sampler:** `sample_lift(rng, q_low, q_high) -> {"vial_pos", "vial_quat", "q_start"}`, in `lift.py`. It follows the same pattern as `sampler.sample_reach`, so the failure-guided loop can replace it later.
- `info` includes `"is_success"` (SB3 then logs `rollout/success_rate` to TensorBoard automatically), `"lift"` (m) and `"grasped"`.

## Physics risks and the feasibility test

The riskiest question is **whether the sim gripper can hold a smooth 20 g cylinder at all.** Notebook 03 answers it before any training:

1. **Jaw width:** the open gripper must be wider than the 34 mm cap (the 30 mm body is what gets grasped).
2. **Rolling:** a lying vial dropped on the mat must come to rest within 1 s without rolling away (speed < 0.01 m/s).
3. **Scripted grasp:** a small damped-least-squares IK (~15 lines, `mj_jacSite`) puts the tip at the vial's center with the jaws across its axis. Then the script closes the gripper, raises the arm 8 cm, and holds for 2 s. Pass: the vial stays grasped and ≥ 5 cm up.

**Prototype result (2026-09-24):** default contacts made a lying vial spin up by itself (4.2 rad/s); vial geoms now use `condim=6` with friction `[1, 5e-3, 1e-3]` (`scene.VIAL_FRICTION`), which makes it rest still. With that, the scripted grasp lifts the vial 8.5 cm, and succeeds on ~70 % of random poses in the spawn region (enough to prove feasibility).

If step 3 fails, tune contact parameters on the vial and jaw geoms (friction, `condim` for torsional friction), record the values, and re-run. This tuning belongs to this spec. The feasibility script also serves as a debugging tool later.

## Training (`train.py`)

- **Lift PPO settings (2026-09-26):** learning rate falls linearly from 3e-4 to 0, `n_steps=2048`, `batch_size=1024` (reach keeps 1024/512 and a constant rate). With fixed settings, success swung 30–54 % between checkpoints instead of climbing.
- `--task {reach, lift}`, and `--algo {ppo, sac}` (PPO is the default; SAC is the fallback, see below). Same `VecNormalize` + `model.zip`/`vecnormalize.pkl` output as reach.
- **Stopping and resuming:** Ctrl+C stops training, then saves and evaluates as usual. A checkpoint is saved every 1M steps (SB3 `CheckpointCallback`). Lift runs take hours, so losing a run to a disconnect or a mistake must not cost everything.
- **Evaluation** reports success rate + mean final lift for lift, and mean/max distance for reach (taken from `info`).
- **Budget:** start with 20M steps on the lab machine (`--envs $(nproc)`), and watch `rollout/ep_rew_mean` and `rollout/success_rate` in TensorBoard. (The reward's rough scale tells the stage: about 1 per step = reaching, about 2 = grasping, above 2 = lifting.)
- **Fallbacks, in order, within the timebox:** (1) tune the reward weights and the grasp detector; (2) start a fraction of episodes with the vial already grasped (from the feasibility IK), a standard curriculum trick; (3) `--algo sac`.

## Checks (`so101/lift_checks.py`, a separate file; `train.py` runs it after `checks.py`)

5. `check_env` passes for `LiftEnv`.
6. A lying vial settles without rolling (feasibility step 2).
7. The open jaw is wider than 34 mm (feasibility step 1).
8. The grasp detector reports true with the vial pinched by the scripted grasp and false with the gripper open.
9. Every sampled vial pose lies on the mat, inside the spawn region.
10. A vial stood on its cap (center 5 cm up, still on the mat) is not a success.

## Notebook outline: `03_lift.ipynb`

Why grasping is harder than reaching (multi-stage, contact-rich) → the lying vial + rolling check → jaw width → **scripted IK grasp (feasibility)** → sampler → grasp detector → staged reward (with a small demo of each term) → observation → `LiftEnv` → checks → random-policy video → short demo training (~10 min, to show the reach term rising) → **load the lab run** (`runs/lift_s0_*`) → evaluate (success rate, lift height) + video → recap and what the decision gate means.

## Risks

- **Grasp physics** (above): handled by the feasibility test and contact tuning.
- **The policy never discovers grasping** (sparse transition from reach to grasp): the staged reward pays for being close; fallbacks (2) and (3) above.
- **Exploiting the grasp detector** (e.g. pressing the vial into the mat, tipping it onto its cap, pivoting it on one end): success needs a 5 cm lift **and** no contact with anything but the hand. Add nexus's force/normal checks if needed.
- **Sim-to-real:** vial and EVA-foam friction are guesses. Dynamics randomization is Spec 3; record the tuned values so Spec 3 randomizes around them.
