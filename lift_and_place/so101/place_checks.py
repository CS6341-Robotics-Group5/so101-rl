"""Place-task checks: `python -m so101.place_checks`. Written by notebooks/04_place.ipynb."""
import mujoco
import numpy as np
from gymnasium.utils.env_checker import check_env

from so101 import imitate, lift, place, scene
from so101.place import RACK_TOP, SLOT_FLOOR, PlaceEnv


def _setup(k=0):
    """A PlaceEnv with the rack at its measured spot, a lying vial at a fixed pose, target slot k."""
    e = PlaceEnv()
    e.reset(seed=0)
    m, d = e.model, e.data
    place.place_rack(m, d, scene.RACK_POS)
    scene.place_free_body(m, d, "vial0", [0.25, -0.06, scene.MAT_TOP + 0.02], lift.lying_quat(0.9))
    mujoco.mj_step(m, d, nstep=240)
    e.slot, e.slot0 = k, place.slot_xy(d, k).copy()
    return e


def _stand(e, xy, cap_up=True):
    """Stand the vial on its end at xy (on the slot floor if xy is a slot), robot away, and let it settle."""
    m, d = e.model, e.data
    in_slot = min(np.linalg.norm(place.slot_xy(d, k) - xy) for k in range(4)) < 0.01
    floor = SLOT_FLOOR if in_slot else scene.MAT_TOP
    z = floor + scene.VIAL_L / 2 + (0.002 if cap_up else 0.0186)
    scene.place_free_body(m, d, "vial0", [*xy, z], [1, 0, 0, 0] if cap_up else [0, 1, 0, 0])
    mujoco.mj_step(m, d, nstep=240)


def success_cases():
    """is_placed for the true case and for each loophole (all but the first must be False)."""
    out = {}
    e = _setup(0)
    _stand(e, e.slot0)
    out["upright in the target slot, let go"] = place.is_placed(e.model, e.data, 0, e.slot0)

    e = _setup(0)
    _stand(e, place.slot_xy(e.data, 1))
    out["in a different slot"] = place.is_placed(e.model, e.data, 0, e.slot0)

    e = _setup(0)
    _stand(e, e.slot0, cap_up=False)
    out["cap down in the target slot"] = place.is_placed(e.model, e.data, 0, e.slot0)

    e = _setup(0)
    scene.place_free_body(e.model, e.data, "vial0", [*(e.slot0 + 0.03), RACK_TOP + 0.016], lift.lying_quat(0.3))
    mujoco.mj_step(e.model, e.data, nstep=240)
    out["lying across the rack top"] = place.is_placed(e.model, e.data, 0, e.slot0)

    e = _setup(0)
    _stand(e, np.array(scene.RACK_POS) + [-0.03, 0.06])
    out["upright on the mat next to the rack"] = place.is_placed(e.model, e.data, 0, e.slot0)

    e = _setup(0)
    _stand(e, e.slot0)
    m, d = e.model, e.data
    scene.place_free_body(m, d, "rack", [scene.RACK_POS[0] + 0.02, scene.RACK_POS[1], scene.MAT_TOP])
    scene.place_free_body(m, d, "vial0", d.body("vial0").xpos + [0.02, 0, 0])
    mujoco.mj_step(m, d, nstep=240)
    out["in the slot, but the rack was pushed 2 cm"] = place.is_placed(m, d, 0, e.slot0)

    e = _setup(0)
    m, d = e.model, e.data
    s, q, aim = place.scripted_hover(m, d, 0)
    q, _ = place.ik_axis(m, np.array([*aim, SLOT_FLOOR + 0.015 + scene.VIAL_L / 2 + place.GRIP_ALONG]), s * place.UP, q)
    d.ctrl[:5] = q[:5]
    mujoco.mj_step(m, d, nstep=360)                          # lowered into the slot, jaws still closed
    out["inside the slot, still held"] = place.is_placed(m, d, 0, e.slot0)
    return out


def check_place_api():
    check_env(PlaceEnv(), skip_render_check=True)


def check_rack_rests():
    m = mujoco.MjModel.from_xml_path(scene.SCENE_XML)
    for dx in (-1, 1):
        for dy in (-1, 1):
            d = mujoco.MjData(m)
            place.place_rack(m, d, np.array(scene.RACK_POS) + [0.02 * dx, 0.02 * dy], 0.05 * dx)
            mujoco.mj_step(m, d, nstep=240)
            rack = d.body("rack")
            assert abs(rack.xpos[2] - scene.MAT_TOP) < 0.001 and rack.xmat[8] > 0.999, "rack not flat on the mat"
            assert np.abs(d.joint("rack_free").qvel).max() < 0.01, "rack still moving after 1 s"


def check_spawns(n=200):
    rng = np.random.default_rng(0)
    lo, hi = np.array(scene.MAT_CENTER) - scene.MAT_HALF, np.array(scene.MAT_CENTER) + scene.MAT_HALF
    for _ in range(n):
        cfg = place.sample_place(rng, -np.ones(6), np.ones(6))
        assert cfg["slot"] in range(4) and abs(cfg["rack_yaw"]) <= place.RACK_YAW
        assert np.all(cfg["rack_pos"] >= lo) and np.all(cfg["rack_pos"] + 0.12 <= hi), "rack off the mat"
        c, s_ = np.cos(cfg["rack_yaw"]), np.sin(cfg["rack_yaw"])
        slot = cfg["rack_pos"] + np.array([[c, -s_], [s_, c]]) @ place.SLOTS[cfg["slot"]]
        assert place.SLOT_REACH[0] <= np.linalg.norm(slot - place.PAN_XY) <= place.SLOT_REACH[1], "slot out of range"
        axis = np.zeros(3)
        mujoco.mju_rotVecQuat(axis, place.UP, cfg["vial_quat"])
        pts = place.rack_frame(cfg["vial_pos"][:2] + np.outer(np.linspace(-0.067, 0.067, 5), axis[:2]),
                               cfg["rack_pos"], cfg["rack_yaw"])
        gap = np.maximum(np.maximum(-pts, pts - 0.12), 0)
        assert np.linalg.norm(gap, axis=1).min() >= place.VIAL_GAP - 1e-9, "vial touching the rack"

def check_success_detector():
    cases = success_cases()
    names = list(cases)
    assert cases[names[0]], "a vial standing in the target slot is not a success"
    for name in names[1:]:
        assert not cases[name], f"counted as a success: {name}"


def check_reward_descent():
    """Going straight down into the slot must pay at every step, even when the vial brushes the rack
    (gripped but not "held"). Runs 1 and 2 got stuck hovering because it didn't."""
    slot, up = np.array([0.26, 0.11]), place.UP
    rewards = []
    for low in np.linspace(RACK_TOP + 0.03, SLOT_FLOOR + 0.002, 20):       # lower end, hover -> slot floor
        c = np.array([slot[0] + 0.001, slot[1], low + scene.VIAL_L / 2])
        held = low > RACK_TOP + 0.005                                      # brushing the rim from just above it
        rewards.append(place.place_reward(c, c, up, low - 0.027, True, held, slot, RACK_TOP - low, 0.0))
    assert np.all(np.diff(rewards) > 0), f"reward doesn't rise all the way down: {np.round(rewards, 3)}"


def check_prescript_start():
    """Head starts must land all along the task: some before the grip closes, some holding the vial lying,
    some holding it upright in the air."""
    e = PlaceEnv(prescript=1.0)
    kinds = set()
    for seed in range(30):              # the "gripped, not yet upright" window is short: 12 tries could miss it
        e.reset(seed=seed)
        m, d = e.model, e.data
        if not lift.is_grasped(m, d):
            kinds.add("not gripped yet")
        else:
            kinds.add("gripped, upright" if lift.vial_pose(m, d)[1][2] > 0.9 else "gripped, not upright")
    assert len(kinds) == 3, f"head starts only covered {sorted(kinds)}"


def check_scripted_place(n=10):
    """The hand-written pick-and-place works in most random scenes (sim: ~70-85 %; one fixed scene was too fragile a
    test: with the 4 mm sideways grip, GRIP_SIDE, some scenes go 9/10 -> 5/10 while noisy-camera scenes gain)."""
    ok = 0
    for seed in range(n):
        e = PlaceEnv()
        e.reset(seed=seed)
        place.scripted_place(e.model, e.data, e.slot)
        ok += place.is_placed(e.model, e.data, e.slot, e.slot0)
    assert ok >= 0.6 * n, f"scripted pick-and-place placed only {ok}/{n}"


def check_demo():
    """The script replayed through policy actions (what train.py --bc copies) still places the vial."""
    d = imitate.demo(imitate.DEMO_SEEDS + 1)
    assert d is not None, "sped-up scripted demo failed"
    obs, actions, _ = d
    assert len(obs) < 600 and np.abs(actions).max() <= 1, "demo too long or actions out of range"


def run_all():
    for check in [check_place_api, check_rack_rests, check_spawns, check_success_detector, check_reward_descent,
                  check_prescript_start, check_scripted_place, check_demo]:
        check()
        print(f"ok  {check.__name__}")


if __name__ == "__main__":
    run_all()
