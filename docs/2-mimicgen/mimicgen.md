# Idea: one human demo, failure-guided generation (MimicGen-style)

Proposed extension for the final report, not started. Written 2026-10-28.

## The pitch

Today the place policy copies a **hand-written script** (`scripted_place`) from ~2,700 sim demos. Replace the script with
**one human demonstration**, multiply it in sim MimicGen-style, and let **real failures decide where the new demos are
generated**:

> one teleop demo → generate thousands of demos in randomised sim scenes → behaviour cloning → real arm →
> real failures steer the next round of generation

It keeps the project's question (conditions A / B / C at matched data budget) but with a human-taught policy instead
of a scripted one. It also removes the current ceiling: the copy can't beat the script, and the script only succeeds
~50 % in wide and failure-like scenes.

## MimicGen in one paragraph

Mandlekar et al., *MimicGen: A Data Generation System for Scalable Robot Learning using Human Demonstrations*, CoRL
2023 ([arXiv 2310.17596](https://arxiv.org/abs/2310.17596)). Split a few human demos into **object-centric
subtasks** (here: grasp the tube; carry and insert it into the slot). For a new scene, take each subtask's segment,
express the gripper's poses **relative to the object it acts on**, transform them to that object's new pose, connect
the segments with a short interpolated move, execute in sim, and keep the run only if it succeeds. ~200 human demos
became 50K+ in their paper.

## What would be new here

1. **Failure-guided generation (the main contribution).** MimicGen spreads generated scenes uniformly and only uses
   failure to *discard* generated runs. We would use the deployed robot's **real failures** to choose *where* to
   generate (`fail2sim.mixture` already does this for the script). A quick search (2026-10-28) found no MimicGen
   follow-up that does this; do a proper literature check ("failure-driven data generation", "targeted data
   augmentation imitation learning") before claiming it.
2. **Generate for the real-arm view.** MimicGen assumes exact object poses. Keep only generated demos that still
   succeed under `TrackedPlaceEnv` (camera error, in-hand tracker, 12-bit joints): the real arm's dominant error.
3. **Teleop through the arm itself.** Record the demo with `real.py mirror`: move the limp real arm by hand while
   the sim copies it. No leader arm, VR or space mouse needed.

## How it maps onto the code

| Step | Reuse | New |
|---|---|---|
| Record 1 demo in sim | `real.py mirror` (real arm → sim joints), `PlaceEnv` scene | log joint angles + object poses per step |
| Segment | gripper close / open in the log (`tracked_place.label` logic) | cut points: approach+grasp, carry+insert |
| Re-target to a new scene | `sample_place`, `ik`, `ik_axis`, `place_rack` | object-relative transform of each segment |
| Execute and filter | `PlaceEnv.step`, `is_placed`, `TrackedPlaceEnv` | — |
| Train | `imitate.pretrain`, `train.py --bc` (progress input, `NoPrevAction`) | demo file in the same format |
| Failure-guided round | `fail2sim.py`, `loop.py` | generator instead of `scripted_place` |

Effort: about a week. Risks: cut points in a noisy hand demo; re-targeted grasps that collide or miss (the filter
catches them, at the cost of yield); one demo may only cover one tube heading (record 2–3 if cap-toward fails).

## Experiment

Same budget for each condition (e.g. 1,500 generated scenes on top of the uniform base), 3 copies each, judged on
validation and near-failure scenes in the real-arm view, then on the real arm:

- A: generation on uniform random scenes
- B: generation around the policy's sim failures
- C: generation around real failures

Plus the headline comparison: one human demo + generation vs the ~2,700-demo script copy (place-v3).
