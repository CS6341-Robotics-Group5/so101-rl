"""Fast sanity checks: run before every long training run. `python -m so101.checks`"""
import mujoco
import numpy as np
from gymnasium.utils.env_checker import check_env

from so101 import sampler, scene
from so101.env import ReachEnv


def check_api():
    check_env(ReachEnv(), skip_render_check=True)


def check_reward_zero_at_target():
    env = ReachEnv()
    env.reset(seed=0)
    env.target = env.data.site_xpos[env.tip].copy()   # put the target exactly at the tip
    _, _, _, _, info = env.step(np.zeros(6))
    assert info["distance"] < 1e-3, f"tip drifted {info['distance']:.4f} m with zero action"


def check_vial_settles():
    model = mujoco.MjModel.from_xml_path(scene.SCENE_XML)
    data = mujoco.MjData(model)
    scene.place_free_body(model, data, "vial0", [0.28, -0.10, scene.MAT_TOP + 0.08])
    mujoco.mj_step(model, data, nstep=240)             # 1 s
    adr = model.joint("vial0_free").qposadr[0]
    z_expected = scene.MAT_TOP + scene.VIAL_L / 2
    assert abs(data.qpos[adr + 2] - z_expected) < 0.002, f"vial z {data.qpos[adr + 2]:.4f} != {z_expected:.4f}"
    speed = np.abs(data.qvel[model.joint("vial0_free").dofadr[0]:][:6]).max()
    assert speed < 0.01, f"vial still moving: {speed:.4f}"


def check_targets(n=200):
    env = ReachEnv()
    for seed in range(n):
        env.reset(seed=seed)
        assert np.all(env.target > sampler.TARGET_BOX[0]) and np.all(env.target < sampler.TARGET_BOX[1])
        assert env.target[2] > scene.MAT_TOP


def run_all():
    for check in [check_api, check_reward_zero_at_target, check_vial_settles, check_targets]:
        check()
        print(f"ok  {check.__name__}")


if __name__ == "__main__":
    run_all()
