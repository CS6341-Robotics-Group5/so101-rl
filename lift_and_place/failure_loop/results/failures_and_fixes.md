# Failures detected on the real arm, and how we fixed or recovered from them

SO-101 vial pick-and-place, 2026-10-08 to 2026-12-10. Sources: `docs/real-ledger.md` (one entry per lab session) and
the run logs in `lift_and_place/real_runs/`.

**How failures are detected.** Every attempt is logged: the scene, joint readings and wall-camera video. The outcome is
judged automatically: the wall camera measures the cap's distance from the slot, and the jaw reading tells a held
vial from an empty close (it matched the operator's label on every attempt checked). Each failure is then reviewed
in the video and replayed in sim with the same policy. The replay sorts it into a **policy weakness** (it fails in
sim too), **borderline**, or a **sim gap** (it places in sim, so the real arm's accuracy caused it).

## Success rate over the project (place attempts)

| Period | Policy and setup | Placed |
|---|---|---|
| 10-15 to 10-28 | First place policies, hand calibration, no gripper check | 5 of 38 (13 %) |
| 11-25 to 12-03 | policy-slow (base) with the gripper check | 10 of 38 (26 %) |
| 12-03 to 12-10 | policy-C-r2 (failure-guided, round 2) with the gripper check | **17 of 33 (52 %)** |

policy-C-r2 by day:

| Day | Placed | Setup |
|---|---|---|
| 12-03 | 5 of 9 | New jaw tip measured (rows 2 and 3) |
| 12-07, before the full calibration fix (row 4) | 2 of 4 | Shoulder pan half corrected |
| 12-07, after it | 6 of 8 | |
| 12-08 and 12-10, demo session | 4 of 12 | The pan horn had moved again for the first two; camera angle changed (rows 4, 20 and 21) |

Not in the table: 5 of 33 placed from 11-12 to 11-23; five attempts on 11-25 with the gripper check (4 placed) whose logs
don't record their settings (with them, policy-slow's row is 14 of 43, 33 %); and seven side tests of other setups (2 placed).

First tries only; skipped previews, hardware stops and guard stops are left out. The setup changed between periods, so each
change comes from the fixes below and the retraining together. policy-slow vs policy-C-r2: Fisher p = 0.049, not a paired
test. On 12-03, the one day both ran, they were level (5 of 10 and 5 of 9).

## Failures and fixes

| Failure seen on the arm (date) | Cause, and how we found it | Fix or recovery | Result |
|---|---|---|---|
| **Arm accuracy** (the main sim-to-real gap) | | | |
| **1. Grasps missed by 1–3 cm, mostly to the side** (11-17 to 11-22) | The arm's tip isn't where its joint readings say. On the same vial, arm and camera disagreed by 1–3 cm, changing with position; the best joint calibration still left 1.2 cm rms, worse in the grasp pose. No single offset fits. | **Stop-and-look gripper check:** the arm stops 4.5 cm above the grasp and above the release; the wall camera reads a marker board on the wrist, and the target moves by the error it sees. Corrections over 4 cm are treated as bad readings. | Sim, on the logged real scenes with the arm's error: policy-slow 21.5 → 49.4 %, policy-C-r2 20.3 → 55.7 %. Real arm, policy-slow with the check: 10 of 38 (11-25 to 12-03). |
| **2. Check corrections stuck at about −3 cm; jaws closed ~1 cm too high; 1 of 7 placed** (12-01 to 12-03) | The fixed jaw was swapped on 12-01, but the check still used the old jaw's tip (the new one was never saved). Found by comparing check readings with earlier days, and from the videos. | Measured the new jaw's tip by touching known spots (`tip_board.py`): tip error 1.5 → 0.5 cm rms. | The next run grasped correctly (12-03). |
| **3. Vial upright but ~3 cm past the slot** (12-03) | The tip was measured with the jaws pointing down; at the release the gripper is turned and the tip sits 1.2 cm elsewhere. Found from the release check reading (+3.4 cm) and photos. | Two tips saved (jaws down, jaws turned); the check picks one by the jaw direction. | Replayed release check +3.4 → +2.4 cm. That afternoon policy-C-r2 placed 4 of 6. |
| **4. Sideways error jumped to about 5 cm, the check was rejected, grasps missed to the side** (12-07; same signs 11-25 and 12-03 afternoon) | The shoulder-pan servo horn slipped about one spline tooth (12°) when power was cut mid-run. Found by fitting one joint to the jump in check readings (only the pan explains it) and from wall-camera frames of the parked arm, visibly turned. | Shoulder-pan offset −12.2° in the calibration, verified by a check-only run (sideways −5.4 → −0.5 cm). A placement guide (`place_guide.py`) puts the rack back on its taped spot. | policy-C-r2 after a half fix (−6.4°): 2 of 4 placed; after the full fix: 6 of 8 that day. **It came back:** by 12-08 the horn had returned to its original tooth, and the offset was undone on 12-10. |
| **5. Jaws came down on the rack; larger errors far out** (12-03, 12-07) | With the vial past ~24 cm the arm is nearly straight and its error grows, and policy-C-r2's approach swings ~9 cm past the vial, over the rack. Found from the videos and the sim preview's path. | The sim preview (the same scene run in sim before every attempt) now refuses vials more than 24 cm out and elbow angles past the real arm's stop; the guide shows the 19–23 cm band. | Those attempts are skipped before the arm moves, instead of ending in a crash. |
| **Perception** | | | |
| **6. Grasped the wrong spot** (11-19, 11-22) | The wall camera took a tape strip or the rack's marker for the vial. Found in the saved detection image. | The vial must be the blob carrying its cap, inside the mat; blobs next to the rack's yellow are ignored. Vial kept ≥ 2 cm from tape and rack. | Not measured separately. |
| **7. Jaws aimed at the cap end and pushed the vial** (12-03) | The colour detector misses the clear conical tip, so it puts the vial's centre 1–2 cm toward the cap (vials read 1.5–2.7 cm further out than placed). Found by comparing with a trained YOLO detector and the video. | YOLO vial detector (`--yolo`); where it isn't installed, place the vial ~2 cm nearer. | Not measured separately. |
| **8. Camera turned ~15° between runs; every later check over 4 cm and rejected** (11-23) | Camera on a loose mount. Found from the check readings (tip height off by 4 cm). | Camera on a locked clamp stand; a marker board on the table gives the camera's pose in every frame; `ghost.py` overlays a reference frame to put a moved camera back. | Next session (11-25, on the stand): 4 of 6 placed. |
| **Grasp and hold** | | | |
| **9. Lifted the vial, let go, retried** (10-14, lift task) | The real jaw closes at half the sim's speed, so the "holding" test came too late. Found in the joint logs. | Real-arm hold rule; the sim gripper got the real torque limit and the lift policy was retrained. | Sim 20 → 23 of 24; real, same pose: 4 of 4. |
| **10. Vial slipped out during the carry, or stuck to a jaw** (11-20, 11-22) | Two input mismatches: the hold was checked too late (arm already 6.4 cm away), and the held jaw reads 0.02 rad on the real arm vs 0.10–0.17 in sim, so the policy slowly opened it. Found by replaying the logged inputs through the policy: it reproduced the opening exactly. | Hold checked at the moment the jaw stops; the policy sees the held jaw + 0.11 rad. | With the shift, the replayed jaw action averages ~0 (no opening). |
| **11. Gripped at the cap end; the vial hung low and hit the rack top** (12-03, 12-07) | The trained grip point is 3.5 cm toward the cap; a forward over-correction slides it onto the cap. Found from operator notes and the day's largest grasp correction (+2.4 cm). | **Open.** A centre grip needs new demos, a retrained policy and a new release height. | — |
| **Safety and recovery** | | | |
| **12. Wrist camera mount snapped against the upper arm** (10-08) | In sim the policy pressed the mount into the arm in 24 of 30 episodes; the sim counted it as harmless contact. | Self-collision guard: moves that bring robot parts within 2 cm are refused. | Sim self-contact 24/30 → 0/50 episodes; lifts 20/30 → 30/50. |
| **13. After a missed grasp, the policy pressed into the mat again** (10-14) | Seen in the videos. | One grasp per attempt: the attempt stops when the jaw closes on nothing; a retry (`--retry`) asks first and re-reads the vial. | No cost in sim (20 of 24 either way); stops every retrying miss. |
| **14. Servo bus dropped out; servos overheated** (10-27, 11-25, 11-30, 12-03) | A shorting gripper cable and a broken USB-C port on the controller board; servos up to 66 °C on back-to-back attempts. | Cable and controller board replaced; the log is saved before the arm parks, and videos even on a crash; heat guard (two hot readings in a row) and 3–5 min cool-downs. Crashed attempts are left out of the counts. | — |
| **Failure-guided loop (Sim2Real2Sim)** | | | |
| **15. Real failures the policy also makes in sim** (rounds 1–2, 11-26 to 12-02) | Each real failure replayed in sim with the same policy and sorted (policy weakness, borderline, sim gap). | Condition C: 1500 extra demos around the logged failures and a re-copied policy (round 1: 15 failures; round 2: 20) → policy-C-r2. | Sim, on C's failure scenes: 53 → 70.5 → 85.5 %. Real arm: 26 % (policy-slow) → 52 % (policy-C-r2), not paired. |
| **16. Round 1 got worse on ordinary scenes** (11-26) | Sim comparison on 400 random scenes: 61.5 vs ~70 %. All its extra demos were failure scenes. | Mix 50 % failure scenes with 50 % uniform scenes. | Round 2 back to 68.8 % on random scenes, keeping its gain on the failures. |
| **17. Round 3 got worse where it matters** (12-03; 56.5 → 35.3 % with the arm's error and the check) | Replays of gripper-check runs gave the sim arm the corrected aim, which it doesn't need, so every replay failed (real placements included). The triage meant nothing, and round 3 trained on sim gaps. | Replay check runs with the plain aim on the exact sim arm. | Replays reproduce 15 of 16 real placements (was 0 of 16). New triage of 85 attempts: 40 sim gap, 18 borderline, 4 policy weakness. |
| **18. Gains between rounds didn't repeat** (12-03, 12-04) | Copies trained on the same data differ by 20–35 points by seed alone, and each round kept the best of 3. | 5 copies per condition; report the mean and spread. | A (uniform), B (sim failures) and C (real failures) are equal within the spread: policy-C-r2's lead in sim was a lucky seed. |
| **19. A new round gave no gain** (12-07) | All four 12-07 failures place in sim: sim gaps. The trainable set is the same 22 failures as round 4. | No retrain: policy-C-r2 stays. The remaining failures need arm accuracy, not policy training. | The best of 5 new copies ties policy-C-r2 (54.6 vs 56.7 % with the arm's error and the check). |
| **Demo session** (12-08 and 12-10) | | | |
| **20. The arm swung far to the side and the servo guard stopped it** (12-10) | The rack marker was misread, which put the vial's target 7 m away. Found in the logged check values. | The marker's height step is ignored if it moves a target more than 15 cm; the saved camera pose is used instead. | Added after the run; it has not triggered since. |
| **21. Shallow grasps** (12-10) | The wall camera's angle had changed, so the check read the tip's height slightly wrong. | **Stopgap:** 0.8 cm added to the check's height in the wizard's demo. The camera still needs re-aiming. | Not measured separately. |

## What the table shows

- The biggest measured jumps came from finding and correcting the arm's own error (rows 1–4): the gripper check
  roughly doubles placement on the logged scenes in sim, and the shoulder-pan fix took policy-C-r2 from 2 of 4 to 6 of 8
  the same day.
- Those gains don't hold by themselves: in the demo session the pan horn and the camera had both moved, and policy-C-r2
  placed 4 of 12. The calibration has to be checked every session.
- The loop's replay-and-triage step (rows 15–19) is what found this: after two rounds, most real failures (44 of 66
  by 12-07) are sim gaps, which retraining on scene layouts cannot fix.
- Still open: the grip near the cap (row 11), the camera angle (row 21), sim replays of the 12-08 and 12-10 failures, and a
  paired test of policy-slow vs policy-C-r2 on the same scenes, which was never run.
