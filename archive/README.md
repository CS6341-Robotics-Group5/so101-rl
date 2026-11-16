# Archive

Old policies and code we tried and moved away from, kept so results in the ledgers can be traced. **Nothing here
is needed to run or improve the current policies.** Archived 2026-11-15, with `git mv`, so `git log --follow <file>`
still shows each file's history. Paths mirror where each file used to be.

Archived code is not kept working: imports and default paths may need fixing before it runs. To run it exactly as it was,
check out the commit before the archive (`git log -- archive/` shows it).

| What | Was at | Why it's here | Use instead |
|---|---|---|---|
| `lift_and_place/policy-slow-v1/` | `lift_and_place/policy-slow/` | **place-slow v1** (2026-11-14): 77 % (400 val, real-arm view), but its wrist-camera holder pressed on the rack in 58 % of scenes, copied from the script. Archived 2026-11-16; its demos are `demos/place_slow_v1.npz` (not in git). | `lift_and_place/policy-slow/` |
| `lift_and_place/policy/` | `lift_and_place/policy/` | **place-v3**: trained on the old narrow layout (rack on its mark). 78.5 % with the real-arm view there, ~31 % on today's scenes (rack anywhere). | `lift_and_place/policy-slow/` |
| `lift/policy/` | `lift/policy/` | **lift-v1**: needs the true vial pose (94 % in sim), drops with the tracker. policy-tracked is lift-v1 fine-tuned on the real arm's view. | `lift/policy-tracked/` |
| `lift_and_place/residual.py` | `lift_and_place/residual.py` | Residual RL: PPO learned a correction on top of frozen place-wide, in a randomized sim. 2 % placed (place-wide alone 66.5 %): it learned to hover over the slot. Its randomized sim, `RobustPlaceEnv`, is still used and now lives in `lift_and_place/tracked_place.py`. | `lift_and_place/failure_loop/` |
| `lift_and_place/train.py` | `lift_and_place/train.py` | PPO place training (stalled at ~10-12 %) and the first copy recipe (`--bc`: script played 1.5x fast, 600-step episodes), which made place-v2/v3 and place-wide. The network settings it gave the copies are now inlined in `robust_bc.copy`. | `lift_and_place/robust_bc.py` |
| `lift/robust.py` | `lift/robust.py` | lift-robust: policy-tracked fine-tuned with PPO in the randomized sim. 38 % vs 34 % (no real gain), not used. Its `train.py --task lift-robust` entry was removed. | `lift/policy-tracked/` |
| `docs/plans/`, `docs/specs/` | `docs/` | The design plans from Sept-Oct 2026 (scene, lift, place). Historical: the code and the ledgers have moved on. | `docs/1-real2sim2real/` ledgers |

Also removed from `lift_and_place/robust_bc.py`: the `--view full / forces / tracked` recordings (demos recorded through
randomized arms). None beat the plain recording that made policy-slow.

Not in git, so not moved (clutter on the machine that trained them; safe to delete):
`lift_and_place/demos/*.npz` except `place_slow.npz` (the failure loop needs that one), and `runs/` folders.
