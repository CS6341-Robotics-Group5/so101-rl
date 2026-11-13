# place-v3

place-v3 (2026-10-19): place-v2's demonstrations plus 752 more recorded in scenes rebuilt around 61 of the policy's
own sim failures (one round of the failure-guided loop: `fail2sim.py --from-sim 200`, then `loop.py`; proposal
condition B). Best of three copies on validation (seed 1, run `runs/place_s1_20261017-152554`).

| | Random validation (400) | Near the failures (200) | Test, true view (200) | Test, real-arm view (200) |
|---|---|---|---|---|
| place-v2 | 75.0 % | 58.0 % | 89 % | 77.5 % |
| **place-v3** | **76.5 %** | **62.5 %** | 89.5 % | 78.5 % |

The same extra compute on random scenes instead (condition A) made copies averaging 67.7 % / 52.7 %, against
73.1 % / 58.8 % for condition B's copies (`docs/1-real2sim2real/place-ledger.md`).

# place-v2

Pick-and-place policy: the hand-written pick-and-place copied by behaviour cloning (no PPO), retrained 2026-10-15
for the real setup (`../../docs/1-real2sim2real/place-ledger.md`, "place-v2"). Changes from place-v1: the real rack (7.9 cm tall,
45 mm holes, 7.5 cm deep), the real gripper's 50 % torque limit (which also makes the jaw close at the real speed),
and the script grips 4 mm toward the moving jaw so camera error doesn't put the fixed jaw on the vial.

1980 demos (`python -m so101.imitate --demos 3000`), the episode's progress as the 37th observation, the previous
action hidden; the best of three copies (`train.py --task place --steps 0 --bc ... --seed 1`) on 400 validation
scenes (seeds 20000–20399), judged with what the real arm would know (`tracked_place.py`: camera error, tracker,
12-bit joints, rack detection).

| Held-out test (seeds 10000+) | 50 scenes | 200 scenes |
|---|---|---|
| True state (PlaceEnv) | **94 %** | 89 % |
| Real-arm view (`TrackedPlaceEnv`) | 78 % | **77.5 %** |

place-v1 scores 0 % in this scene (it was tuned to the old rack and the fast jaw). `demo.mp4`: the training run's
evaluation episodes.

```python
norm = VecNormalize.load("policy/vecnormalize.pkl", DummyVecEnv([PlaceEnv])); norm.training = False
model = PPO.load("policy/model.zip", device="cpu")
action = model.predict(norm.normalize_obs(obs), deterministic=True)[0]
```

Run from `lift_and_place/`: needs today's `PlaceEnv` (37 observations, the last is t / episode_steps) and
`so101.imitate.NoPrevAction` to load. On the real arm: `real_place.py` (it uses `tracked_place.PlaceTracker`).
