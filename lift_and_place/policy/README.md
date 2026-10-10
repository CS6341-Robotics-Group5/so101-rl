# place-v1

Pick-and-place policy: the hand-written pick-and-place copied by behaviour cloning (no PPO), run 12 in
`../../docs/place-ledger.md`. 2273 demos, the episode's progress as the 37th observation, the previous action
hidden; the best of three copies (random starts) on 400 validation scenes (seeds 20000–20399).
Held-out sim test: **94 %** on 50 unseen scenes (seeds 10000–10049, normal start), 90 % on 200 (10000–10199).
`demo.mp4`: 4 successes and 1 failure (seeds 10000–10003 and 10024).

```python
norm = VecNormalize.load("policy/vecnormalize.pkl", DummyVecEnv([PlaceEnv])); norm.training = False
model = PPO.load("policy/model.zip", device="cpu")
action = model.predict(norm.normalize_obs(obs), deterministic=True)[0]
```

Run from `lift_and_place/`: needs today's `PlaceEnv` (37 observations, the last is t / episode_steps) and
`so101.imitate.NoPrevAction` to load.
