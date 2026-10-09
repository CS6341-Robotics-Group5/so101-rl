# place-v1

Pick-and-place policy: the hand-written pick-and-place copied by behaviour cloning (no PPO), from run 11 in
`../../docs/place-ledger.md`: `bc_model.zip` of `lift_and_place/runs/place_s0_20261009-104220`.
Held-out sim test: **80 %** on 50 unseen scenes (seeds 10000–10049, normal start), 76 % on 200 (10000–10199).
`demo.mp4`: 4 successes and 1 failure (seeds 10000–10005).

```python
norm = VecNormalize.load("policy/vecnormalize.pkl", DummyVecEnv([PlaceEnv])); norm.training = False
model = PPO.load("policy/model.zip", device="cpu")
action = model.predict(norm.normalize_obs(obs), deterministic=True)[0]
```

Run from `lift_and_place/`: loading needs `so101.imitate.NoPrevAction` (the policy ignores the previous-action part of the observation).
