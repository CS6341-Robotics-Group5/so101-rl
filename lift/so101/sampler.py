"""Scene sampler: every episode's scene config comes from here. Written by notebooks/02_reach.ipynb.

Uniform for now. The Sim2Real2Sim loop will later swap in a failure-guided mixture.

How this fits: env.reset() calls this file to pick a new random setup for each episode (scene -> env ->
training -> policy). Varying the start pose and target every episode makes the policy learn the general skill
instead of memorizing one situation.

Key concept: all randomness uses the rng passed in (the environment's seeded np_random), so a given seed
always gives the same scene. That is what lets training and evaluation use separate, repeatable seed sets.
"""
import numpy as np

HOME = np.array([0.0, -1.3, 1.2, 0.6, 0.0, 0.0])            # rad; tip ~10 cm above the mat
TARGET_BOX = np.array([[0.10, -0.25, 0.03], [0.40, 0.25, 0.30]])  # inside the lightbox, above the mat


def sample_reach(rng, fk, q_low, q_high):
    """Reach scene: a reachable tip target + a start pose near HOME.

    fk(q) -> tip xyz. Targets come from random joint angles, so they are reachable by construction.
    """
    # Rejection sampling: draw until the target lands inside the box we care about.
    while True:
        target = fk(rng.uniform(q_low, q_high))
        if np.all(target > TARGET_BOX[0]) and np.all(target < TARGET_BOX[1]):
            break
    q_start = np.clip(HOME + rng.uniform(-0.1, 0.1, 6), q_low, q_high)   # small jitter so starts aren't identical
    return {"target": target, "q_start": q_start}
