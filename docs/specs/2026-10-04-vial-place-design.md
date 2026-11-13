# Spec 3: Vial Pick-and-Place into the Rack

**Date:** 2026-10-04 · **Status:** implemented 2026-10-04 (plan: [2026-10-04-vial-place.md](../plans/2026-10-04-vial-place.md)); awaiting the first training run · **Builds on:** [Spec 2](2026-09-24-vial-lift-design.md) (lift, 94 %: `lift/policy`) · **Background:** [project-context.md](../project-context.md), [lift ledger](../1-real2sim2real/lift-ledger.md)

## Goal

Train a policy in MuJoCo that picks up a vial **lying on its side** on the mat and places it **upright (cap up) in a target slot of the rack**, then lets go. Delivered as tutorial notebook `04_place.ipynb`, plus `so101/place.py`, `so101/place_checks.py` and `train.py --task place`. The policy is **trained from scratch** (not built on the lift policy), with the three lessons from the lift ledger applied from the first run.

**Done when:**
1. The feasibility test passes: a scripted (non-RL) pick-and-place puts the vial upright into a slot, and the success check accepts it.
2. All checks pass (`checks.py`, `lift_checks.py`, `place_checks.py`).
3. `train.py --task place` reaches **≥ 80 % success** on 50 held-out episodes (seeds 10000–10049, normal start).
4. The best checkpoint is saved to `policies/place-v1/` with a demo video, and every run is recorded in `docs/1-real2sim2real/place-ledger.md`.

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
| TensorBoard success includes the easy starts | Every run is scored on the fixed 50-pose test and logged in `docs/1-real2sim2real/place-ledger.md` |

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
- **Scoring:** after each run, test checkpoints on the 50 test poses, break ties with 200, and record the run in `docs/1-real2sim2real/place-ledger.md` (settings, time, real test, what we learned). Watch videos of successes and failures before trusting a number.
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

## Update 2026-10-05: run 2 lifted away from the rack; "upright" needs only a grip

- **Run 2** (`place_s0_20261004-223118`, 50M, 8 envs): 0 % success. From the prehover start it raised the vial from 2.5 cm to 9–14 cm above the rack and held it there, lined up within 1–3 mm.
- **Cause:** `upright` was gated by `held` (gripped **and** touching only the hand). Brushing the rack rim while going in made `held` false, which zeroed `upright` and therefore `over`: about −2 per step. Exploration near the rack was punished, so the policy learned to stay high.
- **Fix:** `upright = max(axis_z, 0) · (grasped or in_slot)`. Check by forcing the descent from the policy's hover pose: the reward now rises 4.4 → 5.2 as the vial goes into the slot (touching the rack), and opening the jaws gives success (8) right away, staying a success while the arm backs off.

## Update 2026-10-05 (2): run 3 placed then re-grabbed, and gripped mid-vial

- **Run 3** (`place_s0_20261005-084525`, 50M): real test 4 % (final model), 0 % at 30M/40M/45M. Head start: into the slot 11/12, success at some point 4/16, but it closed the jaws on the vial again. Normal start, furthest stage of 50: 2 nothing, 6 gripped, 12 lifted, 8 upright, 17 lined up, 3 in the slot, 2 placed. Lined-up normal-start episodes gripped the vial −2…+2 cm from its center (head start: +3.5…+4.1), and their lowest point stayed 0–5 cm above the rack top.
- **Fixes:** (1) `reach` aims at the grip point `vial_pos + GRIP_ALONG · axis`; (2) success **terminates** the episode with `PLACED = 400` (8 per step forever at γ = 0.98; holding inside forever is worth ~300). Demo: gripped mid-vial 1.664 vs toward the cap 2.0.

## Update 2026-10-06: run 4 stalled at the rim; "on target" stage

- **Run 4** (`place_s0_20261005-225010`, 50M): real test 10 % (final), 12 % at 46M. Head start places 12/16 (end-on-success fixed the re-grab). Normal start: 40/50 reach lined up or further, 5 placed; the rest stall at the rim, either leaning 7–8° with the bottom wedged 6 mm in, or ~10 mm off center hovering just above it.
- **Correction:** run 3's grip-geometry explanation was wrong. The scripted place succeeds with the grip 0–4.5 cm toward the cap (4/4 slots each, except 3/4 at 1 cm). The grip-point reach target stays (it matches the script and the head start).
- **Fix:** `on_target = (1 − tanh(|bottom_xy − slot| / 4 mm)) · (1 − tanh(tilt / 0.05 rad)) · lined_up`, using the vial's bottom (`vial_pos − axis · VIAL_L/2`). Values over the slot: 10 mm off and leaning 4° 4.863; on target 6.0. `check_reward_descent` still passes.

## Update 2026-10-06 (2): run 5, luck between runs, noisy head starts

- **Run 5** (`place_s0_20261006-081919`, fresh, with "on target"): 2 % (0–4 % across checkpoints). Worse than run 4 at every stage, including picking up, which the change doesn't touch: one seed per run, so run-to-run luck is at least as large as the reward changes. The on-target effect is unknown.
- **Decision (user):** noisy head starts, resumed from run 4 (the best so far). After `scripted_hover`, the arm shifts the vial by a random offset (±`HOVER_OFF` = 1.5 cm) and lean (±`HOVER_LEAN` = 0.14 rad ≈ 8°), so the prehover start looks like the policy's own imperfect approaches (bottom 7–26 mm off, leaning 3–9° in 10/12 test resets). The current reward (with "on target") applies.
- **Run 6 command:** `--resume runs/place_s0_20261005-225010 --steps 3e7` (the learning rate continues from ~1.1e-4).

## Update 2026-10-07: run 6, the middle is the weak link; head starts anywhere on the script

- **Run 6** (noisy head starts, resumed from run 4, +30M): 8 % (2–8 % across checkpoints), no better than run 4. By start type (30 each), run 4 vs run 6: holding the lying vial 0 vs 1; over the slot (noisy) 16 vs 14; normal 4 vs 2. Insertion and release work ~50 % even from imperfect poses; getting from "holding the lying vial" to "upright over the slot" almost never happens.
- **Decision (user):** replace both fixed head starts with `PlaceEnv(prescript=p)`: play `scripted_hover` and stop it at a random time in [0.5, `SCRIPT_T` = 11.5 (later 16)] s (the script takes 10.5 s; the grip closes at ~3.4 s), by raising `_StopScript` from its `record` callback. 40 test resets: 10 not gripped yet, 9 gripped lying or tilted, 21 gripped upright; 0.22 s per reset. The noisy hover (`HOVER_OFF`, `HOVER_LEAN`) is removed. `--prehover` is renamed `--prescript`; check 6 is now `check_prescript_start` (12 resets cover all three kinds).
- **Run 7 command:** `train.py --task place --envs 8 --steps 5e7 --seed 0 --prescript 0.4` (fresh).

## Update 2026-10-07 (b): run 7 learns the middle, then parks
- **Run 7** (prescript 0.4, fresh), checked at 27M: 0 %. Grip and turn upright now work from every start type, but the policy carries the upright vial to a fixed spot ~13 cm from the slot and holds it, even from head starts that begin over the slot (it loses ~1.5 reward per step doing so). Action noise had collapsed to 0.04.
- **Change:** `SCRIPT_T` 11.5 → 16 s. The script is within 1.5 cm of the slot from ~8.2 s and done at 10.4 s, so half the head starts now begin at or over the slot.
- **Run 8 command:** stop run 7 (Ctrl-C saves it), then `train.py --task place --envs 8 --steps 2.5e7 --seed 0 --prescript 0.4 --resume runs/place_s0_20261007-063306` (keeps the learned middle).

## Update 2026-10-08: run 8 (resumed) changed nothing; run 9 fresh
- **Run 8** (run 7 + `SCRIPT_T` 16, resumed at 27M, +25M): 0 %. Same parking behaviour. A resumed run can't unlearn it: action noise 0.02–0.04 and a learning rate decaying from ~half to zero.
- **Run 9 command:** `train.py --task place --envs 8 --steps 5e7 --seed 0 --prescript 0.4` (fresh, from `lift_and_place/`). Only change from run 7: `SCRIPT_T` 16.
- **Run 9** (fresh, `SCRIPT_T` 16, 50M): 0 %, same parking. Run 4's policy on the same head starts places 8/11 upright, 3/9 lying, 1/10 not gripped. Proposed run 10: resume from run 4 with `--prescript 0.4` (keeps the end it already does; the head starts add practice on the middle). Waiting for the user.

## Update 2026-10-09: behaviour cloning reaches 80 %
- **Run 10** (resumed from run 4, `--prescript 0.4`, +30M): 12 %, ties run 4. Reward alone has stalled.
- **Decision (user): copy the hand-written version first.** `so101/imitate.py` records `scripted_place` as policy actions (targets ramped, pauses ≤ 0.3 s, 1.5× speed, action noise 0.1; ~77 % of scenes kept). `train.py --bc demos/place.npz` copies them into a fresh PPO model (256×256, previous action hidden), saves the copy (`bc_model.zip`), then fine-tunes with PPO (LR 1e-5, KL limit 0.01, observation scaling frozen). `PLACED` 400 → 1000. Check 8: `check_demo`.
- **Result:** the copy alone scores **80 % (40/50)** on the real test, 76 % on 200 scenes: the spec's bar. PPO fine-tuning so far only erodes it (training success 65 % → ~40 % in the first 0.7M steps); the 10M fine-tune (`place_s0_20261009-104220`) is still running.

## Update 2026-10-10: 94 %
- Copies trained the same way varied from 0 % to 83 % on validation scenes: the weak ones stopped where the demos hold still, since nothing in the observation told them the time. **The episode's progress (t / episode_steps) is now the 37th observation.** Three copies: 86, 89, 83 % on validation.
- **Model selection on validation scenes (seeds 20000+)**, never on the test scenes. The best of three on 400 validation scenes → `lift_and_place/policy/`: **94 % (47/50) on the real test, 90 % (179/200).**
- Tried and dropped: more demos alone, averaging copies, shorter pauses, DAgger with `scripted_from_here`, more demo noise, action smoothing, PPO fine-tuning (80 → 46 %).
