# lift-v1

Grasp-and-lift policy (PPO), from run 8 in `docs/lift-ledger.md`: the 38M-step checkpoint of `runs/lift_s0_20261004-113258`.
Real test: **94 %** on 200 unseen vial poses (seeds 10000–10199, normal start). `demo.mp4`: 4 successes and 1 failure.

```python
norm = VecNormalize.load("policies/lift-v1/vecnormalize.pkl", DummyVecEnv([LiftEnv])); norm.training = False
model = PPO.load("policies/lift-v1/model.zip", device="cpu")
action = model.predict(norm.normalize_obs(obs), deterministic=True)[0]
```

Needs the code at git tag `lift-v1` (the observation and action layout must match).
