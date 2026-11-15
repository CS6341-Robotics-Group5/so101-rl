# lift-v1

Grasp-and-lift policy (PPO), from run 8 in `../docs/1-real2sim2real/lift-ledger.md`: the 38M-step checkpoint of `lift/runs/lift_s0_20261004-113258`.
Held-out sim test: **94 %** on 200 unseen vial poses (seeds 10000–10199, normal start). `demo.mp4`: 4 successes and 1 failure.

```python
norm = VecNormalize.load("policy/vecnormalize.pkl", DummyVecEnv([LiftEnv])); norm.training = False
model = PPO.load("policy/model.zip", device="cpu")
action = model.predict(norm.normalize_obs(obs), deterministic=True)[0]
```

Run from `lift/`: uses the shared sim in `../so101/` (trained with commit c403b90's copy; the observation and action layout are unchanged).
