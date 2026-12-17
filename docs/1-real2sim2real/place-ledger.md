# Place training ledger

Every place training run, what changed, and what we learned. Newest last. Same rules as the [lift ledger](https://github.com/CS6341-Robotics-Group5/so101-rl/blob/yusuf-full/docs/1-real2sim2real/lift-ledger.md).

**How runs are scored:** 50 scenes never used in training (seeds 10000–10049), normal start (vial lying on the mat, `pregrasp = prehover = 0`). Success at the end of the 10 s episode = `place.is_placed`: released, cap up, within 1.5 cm of the target slot, lower end ≥ 3 cm inside, still, rack not moved. Ties are broken with 200 scenes. Watch a few success videos before trusting a number.

TensorBoard's `rollout/success_rate` includes the head-start episodes, so it reads high.

## Baselines (no learning)

| What | Result |
|---|---|
| Scripted pick-and-place, 20 random scenes (notebook 04) | 19/20 |
| Untrained (random) policy | 0 % |

## Runs

| # | Run folder | Change from the previous run | Steps, time | Real test | What we learned |
|---|---|---|---|---|---|
| 1 | `place_s0_20261004-192211` | First run: spec reward, `--pregrasp 0.2 --prehover 0.2` | stopped at ~22M, 1.5 h | 0 % | Learned grip → lift → turn upright → line up over the slot (0.1–1.9 mm off center in prehover starts), then **hovered**: reward flat at ~1,900 from 11M. Going down lost lift reward and earned nothing until the vial's bottom passed the rack top. Fix: once lined up, lift counts as done and "down" pays all the way from 3 cm above the rack |
| 2 | `place_s0_20261004-223118` | Lined up → lift counts as done; "down" pays from 3 cm above the rack to the slot floor. 8 envs | 50M, 3.4 h | 0 % (training 0 % throughout) | From the prehover start (lined up 2.5 cm above the rack), it **lifted the vial back up** to 9–14 cm above the rack and held it there, lined up within 1–3 mm. "Upright" (and so "over") needed the vial held *off everything*: brushing the rim on the way in cost ~2 per step, so exploring near the rack was punished. Forcing the descent by hand: reward fell. Fix: "upright" needs the vial gripped, not held off everything. Then a forced descent raises the reward 4.4 → 5.2 into the slot, and letting go gives success (8) |
| 3 | `place_s0_20261005-084525` | "Upright" needs only a grip (brushing the rack no longer cancels it); new check `check_reward_descent`. 8 envs; the Mac slept ~3 h mid-run (no effect on learning) | 50M, 3.5 h of training | **4 %** (final); 0 % at 30M/40M/45M | From the head start it now goes all the way into the slot (11/12) and starts letting go, then **grabs the vial again** (success at some point in 4/16, ending gripped in 3 of them). From a normal start 22/50 line the vial up over the slot, but 17 stall there: it **grips the vial mid-way** (−2 to +2 cm from center vs the script's +3.5 cm), so the gripper meets the rack before the vial is 3 cm in *(wrong: run 4's follow-up showed the scripted motion places from any grip point, 0–4.5 cm; why mid-vial grips stalled is answered by run 4)*. Fixes: reach aims at the grip point toward the cap; success ends the episode with a one-time 400 (= 8/step forever at γ 0.98) |
| 4 | `place_s0_20261005-225010` | Reach aims at the grip point (3.5 cm toward the cap); success ends the episode with a one-time 400. 8 envs, no sleeps | 50M, 4.5 h | **10 %** final, 12 % at 46M (training ~20 %) | Letting go solved: head start places 12/16. Normal start: 40/50 reach lined up or further (run 3: 22), grip point median 2.2 cm. But 35 of those stall at the rack rim: either centered but **leaning 7–8°** (wedged 6 mm in; the slot fits ~7°), or upright but **~10 mm off center** (hovering just above the rim). "Over" can't tell 10 mm from 1 mm (0.90 vs 0.99), and "lined up" accepts 1.5 cm. Fix: an "on target" stage, sharp in the bottom's offset (~4 mm scale) and lean (~3°) |
| 5 | `place_s0_20261006-081919` | "On target" stage (sharp in bottom offset and lean). 8 envs | 50M, 4.5 h | **2 %** final; 0–4 % at 30–47M (training ~11–13 %) | Worse than run 4 at **every** stage, including ones the change can't touch: normal start ended with nothing 6, only gripped 12 (run 4: 0 and 4); placed 1 (run 4: 5); head start placed 9/16 (run 4: 12/16). So run-to-run luck (one seed per run) is at least as big as the change. Runs 1–5 compare single seeds; the on-target effect is unknown |
| 6 | `place_s0_20261006-230633` | Noisy head starts (±1.5 cm, ±8° lean) after the scripted hover; resumed from run 4 with the current reward (incl. "on target") | +30M (50→80M), 3.5 h | **8 %** final; 2–8 % at 60–75M | No better than run 4 (within luck). By start type (30 each), run 4 vs run 6: already holding the lying vial **0 vs 1**; over the slot, noisy **16 vs 14**; normal 4 vs 2. Insertion + release work ~50 % even from imperfect poses (run 4 never practised them). The weak link is the **middle**: holding the vial → upright → carried → lined up. Neither head start covers it |
| 7 | `place_s0_20261007-063306` | Head starts anywhere on the script (`--prescript 0.4`: stop `scripted_hover` at a random 0.5–11.5 s). Fresh | checked at 27M (3 h), training 0 % throughout | 0 % (27M, head starts and normal) | The middle is **learned**: from every start type it grips the vial and turns it upright (24/24 head starts; normal starts too). But it then **carries it to one parking spot** ~13 cm from the slot, lower end ~2.5 cm above the rack, and holds it there, whatever the slot. Even head starts that begin right over the slot (a third of them) leave within 30 steps: 5.2 → 3.8 per step, while zero action would keep ~5.6. Action noise was already down to 0.04, so the early "pull back" habit (formed while noise near the rack knocked the vial) never got unlearned. Fix: `SCRIPT_T` 11.5 → 16 s, so half the head starts begin at or over the slot (20/40 vs ~13/40); resume from run 7 to keep the middle |
| 8 | `place_s0_20261007-230734` | `SCRIPT_T` 11.5 → 16 s (half the head starts begin at or over the slot); resumed from run 7 at 27M | +25M (27→52M), 2.4 h | **0 %** final, 0 % at 42M and 47M (training 0–1 %) | Nothing changed: same parking spot ~14 cm from the slot, still carried there from head starts that begin over the slot (4.8 → 3.8 per step). The slot is in the observation correctly. Resuming couldn't undo the habit: action noise was already 0.02–0.04 and the resumed learning rate decays from where run 7 stopped (~half to zero); reward stayed flat the whole run. Next: the same head starts on a **fresh** run, so the policy practises the slot while it still explores (as runs 3–4 learned insertion from their hover head starts) |
| 9 | `place_s0_20261008-013024` | Fresh with `SCRIPT_T` 16 (run 7's setup + half the head starts at or over the slot) | 50M, 4.2 h | **0 %** final, 0 % at 40M and 45M (training 0 % throughout) | Same parking as runs 7–8, so neither resuming nor the share of over-slot starts was the cause. **Run 4's policy on today's head starts** (30): upright 8/11 placed, lying 3/9, not gripped 1/10; from over the slot it places in < 30 steps. So the env and head starts are fine. Runs 7–9 fall into "hold it upright, away from the rack" early (reward ~1,500 by 5M) and never leave it; run 4's mix (teleported grasps + fixed hover starts) didn't |
| 10 | `place_s0_20261008-224325` | Resumed from run 4 (50M) with `--prescript 0.4` (`SCRIPT_T` 16) | +30M (50→80M) | **12 %** final; 12 % at 60M and 70M (training 22–32 %) | Ties run 4's best (10–12 %); flat from 60M, action noise 0.015. Head starts (30) beat run 4: upright 9/11 placed, lying **4/9**, not gripped 1/10. Normal start (50): placed 6; reached the slot but didn't finish 14 (9 still holding it in the slot); upright but never carried over 19; only gripped 10; nothing 1. Two gaps remain: the carry from a normal start, and letting go once in the slot |

## Behaviour cloning (copy the hand-written pick-and-place first)

The policy is first trained to copy the hand-written version (`so101/imitate.py`, `train.py --bc`), then PPO fine-tunes it. Prototypes on the way (real test, 50 scenes unless noted):

| What | Copy alone | Lesson |
|---|---|---|
| Script targets replayed as recorded (2× speed), 200 demos | 0/50 | The script jumps targets and waits: expert actions alternate full speed / zero, and the copy hesitates (froze above the vial) |
| Targets ramped between changes, pauses ≤ 0.3 s, 1.5× speed, noise 0.1; 300 demos, 64×64 net | 7/30 | Smooth expert actions fix the freezing |
| Same, 771 demos, 256×256 net | 17/50 | With action noise on at test time: 32/50. Noise only on the previous-action input: 30/50, so the copy depends on the previous action |
| Clean previous action in the demos | 7/50 | "Copycat": the demo actions change smoothly, so the copy repeats the previous action instead of looking at the vial |
| Previous action hidden from the policy (`NoPrevAction`) | 33/50 | |
| PPO fine-tune, success reward 400, LR 1e-4, noise 0.2 | 17 → 4/50 in 2M | Training reward rose as success fell: letting go beat holding in the slot by only ~20 %. Success reward → 1000 |
| PPO fine-tune, LR 1e-4 then 1e-5 + KL limit | 0–4/50 by 1–3M | Collapsed at the same pace with 10× smaller updates: not the updates |
| PPO fine-tune with the observation scaling frozen | 21/50 after 1M (copy not measured) | The cause was `VecNormalize` updating and shifting the copy's inputs |

| # | Run folder | Change | Steps, time | Real test | What we learned |
|---|---|---|---|---|---|
| 11 | `place_s0_20261009-104220` | `--bc demos/place.npz` (771 demos), 256×256 net, previous action hidden, obs scaling frozen, PLACED 1000, LR 1e-5 + KL limit 0.01 | copy + 10M fine-tune | **Copy alone: 80 % (40/50); 76 % (151/200)** | Copying the hand-written version reaches the spec's bar before any RL. Fine-tune result: (pending) |

Run 11's fine-tune ended at **46 %** (copy 80 %): PPO still erodes the copy, even with the scaling frozen.

### Above 80 %: copies vary, and need a clock

Copies are judged on 100 **validation** scenes (seeds 20000+); the test scenes (10000+) are only for the final number.

| What | Copies (random starts) | Validation | Lesson |
|---|---|---|---|
| Run 11's copy (`policy/` at 80 %) | 1 | 70 % | Its 80 % on the 50 test scenes was partly luck (76 % on 200) |
| 1000 demos | 3 | 70, 62, 16 | Same data, wildly different copies |
| 3000 demos | 9 | 0–83 (83, 82, 68, 35, 33, 15, 6, 3, 0) | Weak copies stop holding the vial upright, where the demos briefly hold still after the turn |
| Average of 3 copies' actions | — | 71 | Averaging doesn't fix it |
| Shorter arm pauses in the demos (0.1 s, 1.2× speed) | 3 | 45, 45, 51 | Consistent but worse; noisy replays fail more without settling time |
| DAgger: the hand-written version takes over from the copy's own states (`scripted_from_here`) | 3 | 39, 2, 13 | Worse: from those states it moves differently than in the demos (pauses to open, lifts first), so the copy gets conflicting answers. Code removed |
| Action noise 0.2 / 0.3 in the demos | 6 / 3 | 1–82 / 42–45 | No |
| Smoothing the copy's actions at run time | — | ±1 | No |
| **Episode progress (t / 600) as the 37th observation** | 3 | **86, 89, 83** (400 scenes: 86, 84, 77) | The copy needed a clock to tell "hold still" from "move on" |

| # | What | Real test | |
|---|---|---|---|
| 12 | Progress observation, 3000 demos (2273 kept), best of 3 copies on 400 validation scenes (`--seed 0`) → `lift_and_place/policy/` | **94 % (47/50)**; 90 % (179/200) | Chosen on validation only. The runner-up (89 % on the first 100 validation scenes) scored 86 % / 84 % |

## Toward the real arm: what the real-arm view costs (2026-10-14)

`lift_and_place/tracked_place.py`: `TrackedPlaceEnv` shows the policy what the real arm would know, each error source switchable: 12-bit joints with speeds from differences, the lying vial from one camera detection (5 mm, 3°), the vial from a tracker once gripped, the rack from one detection (3 mm). `uv run python tracked_place.py` runs the table below. All numbers: `policy/` on 200 **validation** scenes (20000–20199), so they're comparable to each other, not to the 94 % test number.

| View | Placed | Tracker error while held |
|---|---|---|
| True state (PlaceEnv) | 85 % | |
| 12-bit joints only | 84.5 % | |
| Rack detection only | 83 % | |
| Tracker freezing the offset seen at the grasp, perfect detection | 60.5 % | 10.5 mm |
| **Tracker with a fixed in-hand model**, perfect detection | **86.5 %** | 5.1 mm |
| … + vial detection 5 mm / 3° | 71 % | 6.6 mm |
| Everything (real-arm view) | **67 %** | 6.8 mm |

- **The tracker:** the grasp registers before the jaw settles, and the sim jaw keeps creeping shut (0.11 → 0.05) while the vial is lifted and turned, so the vial shifts ~1 cm in the jaws. Once upright it always sits at the same place in the tip's frame (x −11.4 ± 2.9 mm, z −9.1 ± 1.1 mm; along the jaws within 4 mm of the grip point), nearly lift's in-hand model (−13 / −10). Using that fixed model makes the tracker cost nothing.
- **Detection noise is the remaining cost.** 2.5 mm / 3° → 75.5 %; 5 mm / 0° → 68 %; 0 / 3° → 80 %; 0 / 6° → 72.5 %. It mostly adds "gripped but never got upright" failures (9 → 28 of 200).
- **The grip itself is fragile, not the copy:** the hand-written script with only its grasp plan given the noisy pose (every later step true) falls from 81.5 % to 68 %. So the next fix is a grasp that tolerates ~5 mm / 3° in the script (e.g. grip nearer the middle, or re-centre with a short close-open), then new demos. Re-collecting demos with noisy observations alone can't help: the copy can't know the true position either.
- **Self-collision guard:** real self-contact in 1 of 50 episodes (lift: 24 of 30). Lift's 2 cm guard holds the arm ~300 steps per episode here and drops success 67 → 30 %, all from one harmless pair: the moving jaw near the wrist (never closer than 13.5 mm). Ignoring that pair: 66.5 %, ~6 held steps per episode. Lift's `real.py` guard needs that exception before running place.

### First real attempts (2026-10-15)

`lift_and_place/real_place.py`: 1/7 placed on the real arm. The vial pivots in the jaws during the turn (the real gripper drops to 25 % torque when it squeezes for a while), grasps miss with camera error, and the position at rack height is a cm or two off (calibration fitted on the mat only). Details in `docs/real-ledger.md`, session 3. The real rack (7.9 tall, 45 mm round holes, 7.5 deep) goes into the sim at the next retrain.

## place-v2: retrained for the real setup (2026-10-15)

Scene changes (`so101/scene.py`, then `lift_and_place/so101/`): the measured rack (12 × 12 × 7.9 cm, octagonal 45 mm holes standing in for the round ones, 4 mm floor) and the gripper at LeRobot's 50 % torque (±1.47 N·m). The torque cap is also why the real jaw is slow: in sim it closes at 0.039 rad/step, the real arm 0.04.

Things tried on the hand-written script (200 validation scenes; "noisy" = its grasp plan sees a 5 mm / 3° detection error, later steps the truth):

| Change | True | Noisy | |
|---|---|---|---|
| Old scene | 81.5 % | 68 % | |
| Real rack + 50 % gripper | 86.5 % | 75 % | wider holes help |
| Gripper 25 % / friction down to 0.3 sliding, 1e-5 torsional | 84–88 % | | the sim vial barely pivots in any of them (~14° max): the real pivot isn't a friction setting |
| Open wider (1.2) / grip lower or higher | 78–88 % | 64–75 % | no |
| **Aim 4 mm toward the moving jaw** (`GRIP_SIDE`) | **85 %** | **83 %** | only the moving jaw opens; an error toward the fixed jaw put it on top of the vial. The wrong direction: 52 % noisy |

Which error hurts (before the fix): yaw 5° −11 points, across 5 mm −8, along 5 mm −5. Failed noisy grasps had twice the sideways error of successful ones, and the vial was left behind right after the grasp.

Demos: 1980/3000 kept (76 % before: the replay's 0.3 s pauses are short for the slower jaw). Three copies, judged on 400 validation scenes in the real-arm view (true view in brackets): seed 0 60.8 % (72.8), **seed 1 74.8 % (83.8)**, seed 2 65.2 % (75.0). The tracker's in-hand model was re-measured for the new grip (x −6.1, z −7.0 mm; before −11.4 / −9.1) and uses the real arm's grasp rule now that the sim jaw is as slow: seed 1 then 75.0 % (tracker alone 81.2 %).

| # | What | Test, true view | Test, real-arm view |
|---|---|---|---|
| 13 | place-v2: seed 1 → `lift_and_place/policy/` | **94 % (47/50)**; 89 % (178/200) | 78 % (39/50); **77.5 % (155/200)** |

place-v1 in the new scene: 0 %. `real_place.py --sim` with place-v2: 24/30.

## The failure-guided loop, first round in sim (2026-10-17/19)

New: `vision.detect_rack` (yellow top face, clean far edges; ≤1 mm / 0.1° up to 6° of turn in sim; on a real frame it found the rack 1 cm off its mark), `vision.detect_placed` (a standing vial's cap near the slot: blob ≥ 1000 mm² at cap-top height; real success 1321, failures ≤ 410), failure labels from the jaw (`tracked_place.label`: placed / missed grasp / dropped / not in slot / never let go), `PlaceEnv.reset(options={"scene": ...})`, `fail2sim.py` (logs → rebuilt failure scenes → variations within ~1 cm / 10°), `loop.py` (one round: extra demos → 3 copies → judged on validation). `real_place.py` now detects the rack, judges each attempt from the camera after parking, and logs the scene and label per attempt.

Proposal conditions in sim, from 200 logged sim attempts of place-v2 in the real-arm view (139 placed; 33 not in slot, 27 dropped, 1 missed grasp). Scenes rebuilt around the 61 failures: place-v2 places 55 % there vs 69.5 % on random scenes, so failures cluster.

| Extra 1500 demo scenes from | Kept | Copies, random validation (400) | Copies, near failures (200) | Mean |
|---|---|---|---|---|
| B: variations of the 61 sim failures | 752 | 70.0 / 76.5 / 72.8 % | 53.0 / 62.5 / 61.0 % | **73.1 / 58.8 %** |
| A: random scenes (matched compute) | 977 | 63.7 / 67.5 / 72.0 % | 49.5 / 56.0 / 52.5 % | 67.7 / 52.7 % |
| place-v2 (no extra) | | 75.0 % | 58.0 % | |

- B beats A by ~5–6 points on both sets with fewer demos kept, so it's *where* the data is, not how much. One round, copies vary by seed: promising, not proof.
- **The teacher caps it:** the hand-written script succeeds in only half of the failure scenes (752/1500), so behaviour cloning learns little exactly where it's needed. Improving the script there (or RL fine-tuning on those scenes) lifts the cap.

| # | What | Test, true view | Test, real-arm view |
|---|---|---|---|
| 14 | place-v3: condition B's best copy → `lift_and_place/policy/` | 90 % (45/50); 89.5 % (179/200) | 84 % (42/50); **78.5 % (157/200)** |

## Anywhere on the mat: place-wide (2026-10-19)

The hand-written script with the vial and rack anywhere reachable (200 scenes): by the target slot's distance from the base axis 0 % (< 14 cm), 19–30 % (14–18), 42–47 % (18–22), 64–69 % (22–26), 77 % (26–31). Holding the upright vial close in, the arm folds. `place.sample_place` now samples: vial anywhere on the mat within reach (`MAX_R`), any heading; rack anywhere on the mat, turned ±5° (`RACK_YAW`, inside `detect_rack`'s range), target slot 22–31 cm out (`SLOT_REACH`), vial ≥ 2 cm clear of the rack. The old ±2 / ±1 cm rack range is gone; old validation numbers aren't comparable with new ones.

Also found: the 4 mm sideways grip (`GRIP_SIDE`) isn't free: in the old check's fixed scene the script went 9/10 → 5/10 (perfect information), while camera-noise scenes gained +8 points on average. `check_scripted_place` now asks for ≥ 6/10 random scenes instead of one fixed scene.

5000 demo scenes → 2366 kept. Copies on 400 wide validation scenes, true / real-arm view: seed 0 53.5 / 35.8 %, **seed 1 76.5 / 62.7 %**, seed 2 49.2 / 33.5 %; place-v3 26.2 / 23.5 %.

| # | What | Wide test, true view | Wide test, real-arm view | Old narrow setup, real-arm |
|---|---|---|---|---|
| 15 | place-wide: seed 1 → `lift_and_place/policy-wide/` | 60 % (30/50); 64 % (128/200) | 56 % (28/50); **54 % (108/200)** | 71 % (place-v3: 77 %) |

`policy/` stays place-v3 for the rack on its mark. Next for wide: improve the script where it fails (close-in slots, the scenes it drops) so the teacher stops capping the copy; then the failure-guided loop on wide scenes.

## Known flaw: the camera holder presses on the rack (2026-11-15)

Seen in policy-slow's and policy-wide's demo videos. Measured in sim: once the vial is upright in the jaws, the bottom
edge of the wrist-camera holder hangs only ~0.7 cm above the vial's bottom. So as soon as the vial is ~1 cm into the
slot (success needs 3 cm), the holder lands on the rack's top or in a neighbouring hole, and the script keeps
pushing down to put the vial 1.5 cm above the slot floor. Validation scenes 0-4: the script and policy-slow both
press for ~1 s at 18-32 N, in 4 of 5 scenes (the script in 3). Over 120 scenes the script hits in 57 %, peak force median 10 N, max 94 N.

Why nothing caught it: success (`place.is_placed`) only requires the rack not to move more than 1 cm, and the
heavy rack doesn't move. No check, reward or eval measured arm-rack contact, and the videos were the first look at it.

Fix tested (script only, 120 validation scenes, true state): let go with the vial's bottom 7.0 cm above the slot floor
(0.5 cm into the 7.5 cm hole) instead of 1.5 cm, and let it drop in. Holder hits 57 % → **8 %**; script placed
76 % → **86 %**. (6.0 cm: 49 % hits, 6.5 cm: 45 %; releasing from mid-hole doesn't help, the holder is already down.)
Applied 2026-11-15 and retrained: copies scored 50-60 % (slow, 5 seeds) and 30-55 % (wide, 3 seeds) on 400 val, against
77 %. The 7 cm drop costs placements. Not installed.

**Fix used (2026-11-16): grip with the holder on top.** The holder sits 3-9 cm along the jaw's -y axis, and the script
chose between two wrist sides 180 deg apart by camera height at the grasp. Forcing the side whose jaw y points to the
vial's base (`place.SIDES = (-1,)`) puts the holder above the grip once upright. Script, 100 val scenes: gripper on the
rack 61 % → 24 % (holder alone 8 %), placed 75 % → 77 % (release 1.5 cm) and 79 % (release 3 cm, used). Copies (3624
demos, 3 seeds): 66 / 66 / 63 % on 400 val, real-arm view; seed 0 installed as policy-slow, holder on the rack 6 % of
100 scenes (v1 58 %). Cost: wrist_roll at ~+2.77 rad, past `lab_follower`'s calibrated +1.61: recalibrate first.
