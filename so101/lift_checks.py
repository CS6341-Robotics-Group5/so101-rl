"""Lift-task checks: `python -m so101.lift_checks`. Written by notebooks/03_lift.ipynb."""
import mujoco
import numpy as np
from gymnasium.utils.env_checker import check_env

from so101 import lift, scene
from so101.lift import LiftEnv


def _resting_vial(x=0.25, y=-0.06, yaw=0.9, settle=2.0):
    env = LiftEnv()
    m, d = env.model, env.data
    mujoco.mj_resetData(m, d)
    d.qpos[:6] = [0, -1.3, 1.2, 0.6, 0, 0]
    d.ctrl[:] = d.qpos[:6]
    scene.place_free_body(m, d, "vial0", [x, y, scene.MAT_TOP + 0.02], lift.lying_quat(yaw))
    mujoco.mj_step(m, d, nstep=int(settle * 240))
    return m, d


def check_lift_api():
    check_env(LiftEnv(), skip_render_check=True)


def check_vial_rests():
    for yaw in (0.3, 1.7, -2.4):
        m, d = _resting_vial(yaw=yaw)
        speed = np.abs(d.joint("vial0_free").qvel).max()
        assert speed < 0.01, f"lying vial still moving after 2 s (yaw {yaw}): {speed:.4f}"


def check_jaw_width():
    m, d = _resting_vial(settle=0)
    d.qpos[5] = m.jnt_range[m.joint("gripper").id][1]          # fully open
    mujoco.mj_kinematics(m, d)
    gap = np.linalg.norm(d.geom("fixed_jaw_sph_tip1").xpos - d.geom("moving_jaw_sph_tip1").xpos)
    assert gap > 0.034, f"open jaw only {1000 * gap:.1f} mm wide, vial cap is 34 mm"


def check_grasp_detector():
    m, d = _resting_vial(settle=0.5)
    assert not lift.is_grasped(m, d), "detector says grasped with the gripper away from the vial"
    height, grasped = lift.scripted_grasp(m, d)
    assert grasped and height >= lift.LIFT_OK, f"scripted grasp failed: lift {100 * height:.1f} cm, grasped {grasped}"


def check_spawns(n=200):
    rng = np.random.default_rng(0)
    for _ in range(n):
        x, y, _ = lift.sample_lift(rng, -np.ones(6), np.ones(6))["vial_pos"]
        assert abs(x - scene.MAT_CENTER[0]) < scene.MAT_HALF[0] and abs(y - scene.MAT_CENTER[1]) < scene.MAT_HALF[1]
        assert np.linalg.norm([x, y] - lift.PAN_XY) <= lift.MAX_R

def check_tipped_vial_not_success():
    m, d = _resting_vial()                                    # lying vial
    z0, c0 = lift.vial_low_end(m, d), d.body("vial0").xpos[2]
    for z, steps in ((0.07, 240), (0.075, 0)):                # stood on its cap: resting on the mat / held just above it
        scene.place_free_body(m, d, "vial0", [0.25, -0.06, scene.MAT_TOP + z], [0, 1, 0, 0])
        mujoco.mj_step(m, d, nstep=steps) if steps else mujoco.mj_forward(m, d)
        pos = d.body("vial0").xpos.copy()
        assert pos[2] - c0 >= lift.LIFT_OK, "setup: a tipped vial should look lifted by center height"
        rise = lift.vial_low_end(m, d) - z0
        assert lift.lift_reward(pos, pos, rise, True, lift.is_airborne(m, d), 0.0) < 4, f"tipped vial (z {z}) scored as a success"


def check_pregrasp_start():
    env = LiftEnv(pregrasp=1.0)
    for seed in range(5):
        env.reset(seed=seed)
        assert lift.is_grasped(env.model, env.data), f"pregrasp start not holding the vial (seed {seed})"


def run_all():
    for check in [check_lift_api, check_vial_rests, check_jaw_width, check_grasp_detector, check_spawns,
                  check_tipped_vial_not_success, check_pregrasp_start]:
        check()
        print(f"ok  {check.__name__}")


if __name__ == "__main__":
    run_all()
