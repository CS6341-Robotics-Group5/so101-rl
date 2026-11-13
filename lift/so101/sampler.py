"""Scene sampler: every episode's scene config comes from here. Written by notebooks/02_reach.ipynb.

Uniform for now. The Sim2Real2Sim loop will later swap in a failure-guided mixture.

How this fits: env.reset() calls this file to pick a new random setup for each episode (scene -> env ->
training -> policy). Varying the start pose and target every episode makes the policy learn the general skill
instead of memorizing one situation.

Key concept: all randomness uses the rng (random number generator) passed in (the environment's seeded
np_random), so a given seed always gives the same scene. That is what lets training and evaluation use
separate, repeatable seed sets.
"""
import numpy as np

HOME = np.array([0.0, -1.3, 1.2, 0.6, 0.0, 0.0])            # rad; tip ~10 cm above the mat
TARGET_BOX = np.array([[0.10, -0.25, 0.03], [0.40, 0.25, 0.30]])  # inside the lightbox, above the mat


def sample_reach(rng, forward_kinematics, joint_low, joint_high):
    """Reach scene: a reachable tip target + a start pose near HOME.

    forward_kinematics(joint_angles) -> tip xyz. Targets come from random joint angles, so they are reachable by
    construction. joint_low / joint_high are the 6 servo-target limits (rad). Returns a dict with "target" (xyz, m)
    and "q_start" (6 joint angles, rad).
    """
    # Rejection sampling: draw until the target lands inside the box we care about.
    while True:
        target = forward_kinematics(rng.uniform(joint_low, joint_high))
        if np.all(target > TARGET_BOX[0]) and np.all(target < TARGET_BOX[1]):
            break
    # Small jitter (+-0.1 rad per joint) so starts aren't identical; clip keeps it inside the servo limits.
    q_start = np.clip(HOME + rng.uniform(-0.1, 0.1, 6), joint_low, joint_high)
    return {"target": target, "q_start": q_start}
