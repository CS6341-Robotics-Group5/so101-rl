"""Fast sanity checks: run before every long training run. `python -m so101.checks`

    uv run python -m so101.checks      # from the repo root: four "ok" lines in a few seconds

How this fits: these test the shared sim at its base, the reach task (ReachEnv, env.py) and the scene (scene.py),
which every other task and policy builds on. lift_checks.py and place_checks.py test the lift and place tasks;
lift/real_checks.py tests the real-arm code. A long training run that starts on a broken env wastes hours, so the
cheap checks come first.

Key ideas for a newcomer:
- Sanity check: a quick test of something that must hold if the code is right (an untouched vial lies still, a
  tip already at its target scores zero distance). It does not show the policy will learn, only that the setup isn't
  broken.
- Gymnasium's check_env: verifies an env follows the reset / step API (observation and action shapes and types).
- Seeds: env.reset(seed=s) always builds the same scene for the same s, so a failure can be reproduced exactly.
"""
import mujoco
import numpy as np
from gymnasium.utils.env_checker import check_env

from so101 import sampler, scene
from so101.env import ReachEnv


def check_api():
    """ReachEnv passes Gymnasium's own API checker (rendering skipped: no display needed)."""
    check_env(ReachEnv(), skip_render_check=True)


def check_reward_zero_at_target():
    """With the target at the tip and a zero action (no target change), the arm holds still: distance ~0."""
    env = ReachEnv()
    env.reset(seed=0)
    env.target = env.data.site_xpos[env.tip].copy()   # put the target exactly at the tip
    _, _, _, _, info = env.step(np.zeros(6))
    assert info["distance"] < 1e-3, f"tip drifted {info['distance']:.4f} m with zero action"


def check_vial_settles():
    """A vial dropped upright from 8 cm lands standing on the mat and comes to rest within 1 s.
    Catches broken collision shapes, masses or contact settings (a vial that sinks, bounces or jitters)."""
    model = mujoco.MjModel.from_xml_path(scene.SCENE_XML)   # the bare scene, no env wrapper
    data = mujoco.MjData(model)                             # MjModel: fixed description; MjData: changing state
    scene.place_free_body(model, data, "vial0", [0.28, -0.10, scene.MAT_TOP + 0.08])
    mujoco.mj_step(model, data, nstep=240)             # 1 s
    adr = model.joint("vial0_free").qposadr[0]          # where the vial's 7 pose numbers start in qpos
    z_expected = scene.MAT_TOP + scene.VIAL_L / 2       # standing: its centre is half its length above the mat
    assert abs(data.qpos[adr + 2] - z_expected) < 0.002, f"vial z {data.qpos[adr + 2]:.4f} != {z_expected:.4f}"
    # its 6 velocities (3 linear, 3 angular): qvel has 6 numbers per free body, qpos 7 (quaternion)
    speed = np.abs(data.qvel[model.joint("vial0_free").dofadr[0]:][:6]).max()
    assert speed < 0.01, f"vial still moving: {speed:.4f}"


def check_targets(n=200):
    """For n seeds, the sampled reach target lies inside sampler.TARGET_BOX and above the mat."""
    env = ReachEnv()
    for seed in range(n):
        env.reset(seed=seed)
        assert np.all(env.target > sampler.TARGET_BOX[0]) and np.all(env.target < sampler.TARGET_BOX[1])
        assert env.target[2] > scene.MAT_TOP


def run_all():
    """Run every check in order; the first failure stops with its assert message."""
    for check in [check_api, check_reward_zero_at_target, check_vial_settles, check_targets]:
        check()
        print(f"ok  {check.__name__}")


if __name__ == "__main__":
    run_all()
