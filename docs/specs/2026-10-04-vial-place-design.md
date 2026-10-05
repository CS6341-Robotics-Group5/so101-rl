# Spec 3: Vial Pick-and-Place into the Rack

**Date:** 2026-10-04 · **Status:** implemented 2026-10-04 (plan: [2026-10-04-vial-place.md](../plans/2026-10-04-vial-place.md)); awaiting the first training run · **Builds on:** [Spec 2](2026-09-24-vial-lift-design.md) (lift, 94 %: `policies/lift-v1`) · **Background:** [project-context.md](../project-context.md), [lift ledger](../lift-ledger.md)

## Goal

Train a policy in MuJoCo that picks up a vial **lying on its side** on the mat and places it **upright (cap up) in a target slot of the rack**, then lets go. Delivered as tutorial notebook `04_place.ipynb`, plus `so101/place.py`, `so101/place_checks.py` and `train.py --task place`. The policy is **trained from scratch** (not built on the lift policy), with the three lessons from the lift ledger applied from the first run.

**Done when:**
1. The feasibility test passes: a scripted (non-RL) pick-and-place puts the vial upright into a slot, and the success check accepts it.
2. All checks pass (`checks.py`, `lift_checks.py`, `place_checks.py`).
3. `train.py --task place` reaches **≥ 80 % success** on 50 held-out episodes (seeds 10000–10049, normal start).
4. The best checkpoint is saved to `policies/place-v1/` with a demo video, and every run is recorded in `docs/place-ledger.md`.

**Decision gate (2 weeks after work starts):** if item 3 holds, the next spec is robustness (dynamics randomization + detector noise, previously called Spec 3), then the real robot. If not, see the fallbacks in **Training**.

*(Renumbering: placement is now Spec 3. Robustness becomes Spec 4 and the real robot Spec 5.)*

## Out of scope

More than one vial on the mat, slots already filled, rack yaw randomization, dynamics randomization and observation noise, the real robot and detector, using `lift-v1` as a starting point.

## How we build it

Same as Spec 2: notebook cells write `so101/*.py` (`%%writefile` first, `%%writefile -a` after). The notebook is the source of truth, implemented in one pass without teaching pauses, tutorial-style, with real expected outputs.

## Lessons from Spec 2, applied from the start

| Lesson (lift ledger) | How this spec applies it |
|---|---|
| A success check that can be faked will be faked (center height → tipping) | Success is defined on the vial's **lower end**, its **axis**, its **contacts**, and the **rack not moving** (below). A check covers each loophole we can think of before any training |
| A stage the policy must find by luck is often never found | Two curriculum starts: `pregrasp` (holding the lying vial) and **`prehover`** (holding it upright above the target slot). Evaluation always uses a normal start |
| Without a smoothness cost the arm jitters, and a resumed run can't unlearn it | `SMOOTH` action-change cost is in the reward from the first run. Reward changes are tested with fresh runs |
| TensorBoard success includes the easy starts | Every run is scored on the fixed 50-pose test and logged in `docs/place-ledger.md` |

## Task definition

| Item | Value |
|---|---|
| Rack | Placed on the mat at its measured position, corner `RACK_POS` = (0.23, 0.08), with reset jitter x ± 2 cm, y ± 1 cm, yaw 0. Slots: 38 mm square, centers at corner + (0.03 or 0.09, 0.03 or 0.09); top at z ≈ 0.084, slot floor at 0.017 |
| Target slot | One of the 4, uniform per episode. All 4 lie 0.25–0.33 m from the shoulder-pan axis. *(Prototype 2026-10-04: IK holds the vial exactly upright over every slot, from tip z 0.10 (inserted) to 0.23 (hovering), 0 mm / 0° error. Collisions with the rack walls are not tested yet; that's the feasibility test's job)* |
| Vial start | Same as lift: lying, center x ∈ [0.18, 0.30], y ∈ [−0.16, 0.02], within 0.26 m of the pan axis, yaw uniform. A lying vial reaches up to 6.7 cm from its center, so poses near y = 0.02 can touch the rack: the sampler rejects any pose whose vial ends come within 1 cm of the rack's footprint |
| Arm start | `HOME` + ±0.1 rad noise, as in lift |
| Episode | **600 steps** (10 s at 60 Hz): about 1.3 s to grasp (lift policy median), plus lift, turn upright, carry, insert, release. No early termination |
| Success | At the final step, **all of**: the vial touches **no part of the robot** (released); its **lower end** is below the rack top by ≥ 3 cm (inside the slot); its center is within 1.5 cm (xy) of the target slot's center; it is **upright, cap up** (axis z ≥ 0.9); it moves slower than 5 cm/s; and the **rack has moved < 1 cm** from its start |
| Metrics | Success rate over 50 episodes, plus a continuous one (project-context §3): the final distance from the vial's lower end to the target slot's floor center |

## Env interface (`so101/place.py`, written by notebook 04)

- **`PlaceEnv(LiftEnv)`** reuses lift's model, actions, `vial_pose`, `vial_low_end`, `is_grasped`, `grasp_pose`, `_start_grasped` and the smooth-action cost. It overrides `reset` (also places the rack and picks the target slot), `step` and `_obs`. `episode_steps` defaults to 600.
- **Observation (36 values):** lift's 30, plus the target slot's top center (3) and slot − vial (3). All available on the real robot (servos, plus the detector's vial and rack poses).
- **Reward (staged, pure function `place_reward(...)`, each stage 0…1):**
  ```
  reach   = 1 − tanh(10 · ‖tip − vial‖)
  grasp   = grasped
  lift    = tanh(rise / 0.05) · held                       (rise of the lower end, as in lift)
  upright = max(axis_z, 0) · (held or in_slot)             (cap up)
  over    = (1 − tanh(10 · ‖vial − slot‖_xy)) · upright    (above the target slot)
  insert  = clip(depth / 0.05, 0, 1) · in_slot              (lower end below the rack top)
  reward  = reach + grasp + lift + upright + over + insert − tanh(vial_speed) − SMOOTH · ‖a_t − a_{t−1}‖²
  reward  = 8 − SMOOTH · ‖Δa‖² on success
  ```
  `held` = grasped and touching only the hand (lift's rule). `in_slot` = vial xy within 1.5 cm of the slot center and lower end below the rack top. The upright and insert terms don't need `held`, so releasing the vial into the slot doesn't make the reward fall off a cliff.
- **Curriculum:** `PlaceEnv(pregrasp=p1, prehover=p2)`. `prehover` runs `scripted_hover` at reset (the first half of the scripted pick-and-place), so the episode starts with the vial held upright, cap up, 3 cm above the target slot. *(Built 2026-10-04: teleporting the arm into an upright grip never held the vial, 0/10; the scripted motion holds it in 9/10 resets, ~0.3 s each.)* Training starts with `--pregrasp 0.2 --prehover 0.2`.
- **Sampler:** `sample_place(rng, q_low, q_high)` → lift's sample plus `rack_pos` and `slot` (index 0–3). The failure-guided loop can replace it later, like `sample_lift`.
- `info`: `is_success`, `slot_dist` (the continuous metric), `grasped`, `in_slot`.

## Feasibility test (notebook 04, before any training)

1. **Reach map:** IK with the vial axis vertical (approach direction free) over each slot, at the rack jitter extremes, tip heights 0.10–0.23. *(Done for the nominal rack: all 0 error.)*
2. **Scripted pick-and-place:** grasp the lying vial toward its cap end with the existing top-down IK grasp → lift 8 cm → turn it upright, cap up → move 3 cm above the target slot → lower → open → back away. Pass: the success check reports true, for each of the 4 slots.

If step 2 fails: try other grip points or a two-step regrasp, or move the rack closer to the robot. If we move the rack, update `RACK_POS` and move the real rack to match (we control the real layout).

## Training (`train.py`)

- `TASKS["place"] = (PlaceEnv, 50)`; new flag `--prehover`; `--pregrasp` now applies to place too. Same PPO settings as lift (learning rate decays to 0, `n_steps` 2048, batch 1024).
- **Budget:** a 50M-step fresh run (≈ 2.5 h on the Mac at 8 envs; episodes are longer, so a bit slower than lift). Then 100M if success is still rising at the end.
- **Scoring:** after each run, test checkpoints on the 50 test poses, break ties with 200, and record the run in `docs/place-ledger.md` (settings, time, real test, what we learned). Watch videos of successes and failures before trusting a number.
- **Fallbacks, in order, within the timebox:** (1) tune the curriculum fractions and stage weights; (2) a longer run; (3) only the 1–2 nearest slots; (4) `--algo sac`; (5) place-only: every episode starts with the vial held (the pick skill already exists as `lift-v1`).

## Checks (`so101/place_checks.py`; `train.py` runs it after the lift checks)

1. `check_env` passes for `PlaceEnv`.
2. The rack rests flat and still on the mat at every jitter extreme.
3. Sampled vial spawns never overlap the rack, and every sampled slot is one of the 4.
4. **Success check, true case:** a vial set upright, cap up, resting in the target slot, robot away → success.
5. **Success check, false cases** (one assert each):
   - the same vial still held by the jaws (not released)
   - upright in a **different** slot
   - **cap down** in the target slot
   - lying across the rack top
   - upright on the mat next to the rack
   - in the slot, but the rack was pushed 2 cm
6. `prehover=1` starts with the vial grasped, upright, above the target slot.
7. The scripted pick-and-place (feasibility step 2) succeeds for one slot (the full 4-slot test lives in the notebook).

## Notebook outline: `04_place.ipynb`

What changes from lift (more stages, a target, letting go) → the rack on the mat and its slots → reach map for an upright vial → **scripted pick-and-place (feasibility)** → sampler → success check and its loopholes (with the false-case demos) → staged reward with a demo of each term → observation → `PlaceEnv` and the curriculum starts → checks → random-policy video → short demo training → **load the full run**, evaluate (success rate, slot distance) + video → recap and the decision gate.

## Risks

- **Insertion clearance:** a 30 mm body in a 38 mm slot leaves 4 mm per side, so the vial can only tilt ~7° and still go in. If insertion is the bottleneck, add a small funnel (chamfer) to the sim slot **only if** the real rack has one (check it). Otherwise, the policy can drop it from 1–2 cm above, which works on the real rack too.
- **The jaws or arm hitting the rack walls** while inserting: the scripted test shows it first. The policy already grips near the cap, which leaves the body free below the jaws.
- **Long horizon** (pick → lift → turn → carry → insert → release): the staged reward pays for progress at every stage, and the `prehover` start makes sure insertion and release are practiced from the start.
- **New loopholes** in the success check: the checks above cover the ones we can predict. Watch the videos of the first successful run before trusting its number.
- **Holding pose at the joint limits** (seen in `lift-v1`): harmless in sim, deferred to the robustness spec.

## Build notes 2026-10-04

- **Feasibility passed:** the upright reach map is 0.0 error for all 4 slots × 4 rack-jitter extremes × tip z 0.10–0.23. The scripted pick-and-place places the vial in all 4 slots from the fixed scene, and in 19/20 random sampler scenes.
- **What the scripted motion needed** (each found by tracing a failure): slot positions that follow the rack's rotation; turning upright before carrying, and carrying high; carrying in a straight line in space (joint-space glides hit the rack); choosing the grip (of the two 180° apart) that can also turn cap-up, with several IK starts; correcting the aim by the vial's measured position before lowering.
- **Success check:** the six false cases each fail, and each flips to True when only its own rule is turned off.
- Training speed: ~5,900 steps/s at 8 envs (50M ≈ 2.4 h).

## Update 2026-10-04 (2): run 1 hovered; "down" reward

- **Run 1** (`place_s0_20261004-192211`, stopped at ~22M): 0 % success. It learned to grip, lift, turn the vial upright and line it up over the slot (0.1–1.9 mm off center from prehover starts), then stayed there. Reward flat at ~1,900 from 11M.
- **Cause:** between the hover height and the rack top, going down lowered the lift term and earned nothing (the insert term started only below the rack top).
- **Fix:** `lined_up` = upright and within 1.5 cm of the slot. Lined up → the lift term counts as 1, and `down` = clip((depth + HOVER) / (HOVER + RACK_TOP − SLOT_FLOOR), 0, 1) replaces `insert`, so reward rises steadily from 4.99 at the hover point to 5.98 at the slot floor (1 mm off center). Demo values: over the slot 5.0, held inside 6.0, just let go 4.112, success 8.
