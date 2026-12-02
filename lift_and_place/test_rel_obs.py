"""rel_obs, two sources: the gaps from sim truth vs the gaps the wall camera measures in a sim render (gripper boards,
vial, rack), with the servos and the camera's pose deliberately wrong. The gaps should stay close while the positions
measured from the base (place_obs) don't.
cd lift_and_place; uv run python test_rel_obs.py"""
import numpy as np

import fidex_so101 as fidex
import real_place
from so101 import lift
from so101.place import RACK_TOP, PlaceEnv, rel_obs, slot_xy
from so101.lift import vial_pose

HOVER = 0.04     # tip this far above the vial (m), jaws down along it: the approach the camera has to measure


def scenes(n, seed=0):
    """n place scenes (PlaceEnv's sampler): the full sim state, the true vial / slot, and two arm poses above the vial
    (jaws down, gripping along the vial either way round: one of them turns the wrist board toward the camera)."""
    env = PlaceEnv()
    down = np.array([0.0, 0.0, -1.0])
    for k in range(n):
        env.reset(seed=seed + k)
        pos, axis = vial_pose(env.model, env.data)
        poses = []
        for along in (axis, -axis):
            q = lift.ik(env.model, pos + [0, 0, HOVER], np.column_stack([down, along, np.cross(down, along)]),
                        [0, -0.5, 0.5, 1.2, 0, 0])[0]
            q[5] = 0.6
            poses.append(q)
        yield env.data.qpos.copy(), pos, axis, np.array([*slot_xy(env.data, env.slot), RACK_TOP]), env.slot, poses


def tip_at(model, data, q):
    """The true jaw tip at joint angles q."""
    data.qpos[:6] = q
    fidex.mujoco.mj_forward(model, data)
    return data.site_xpos[model.site("gripperframe").id].copy()


def main():
    model, data, renderer, truth = fidex.sim_wall((1280, 720))
    rng = np.random.default_rng(1)
    servo_off = np.radians([2, 3, 3, 2, 0, 0])            # what the servos read minus where the arm really is
    tilted = fidex.camera_from_arm(                           # the camera's pose solved from the arm, servos off
        [(fidex.degrade(fidex.sim_frame(model, data, renderer, np.r_[s, 0.4]), rng), np.r_[s, 0.4] + servo_off)
         for s in fidex.SHOW_POSES], truth, fidex.make_rig())[0]
    print(f"camera from the arm with the servos off: {fidex.camera_difference(tilted, truth)[0]:.1f} cm off")
    zeros, park, worst = np.zeros(6), np.r_[fidex.real.PARK[:5], 0.0], []
    for state, vial, axis, top, slot, poses in scenes(8):
        data.qpos[:] = state
        parked = fidex.degrade(fidex.sim_frame(model, data, renderer, park), rng)      # vial and rack: arm parked
        hovers = [(q, fidex.degrade(fidex.sim_frame(model, data, renderer, q), rng)) for q in poses]
        for label, cam in (("exact camera", truth), ("camera from arm", tilted)):
            scene_seen = real_place.seen_scene(parked, park + servo_off, cam, slot)
            for q, img in hovers:          # the hover whose wrist board the camera reads
                tip = real_place.seen_scene(img, q + servo_off, cam, slot)["tip"]
                if tip is not None:
                    break
            if tip is None or scene_seen["vial"] is None or scene_seen["top"] is None:
                print(f"  {label}: not seen: tip {tip is not None}, vial {scene_seen['vial'] is not None}, "
                      f"rack {scene_seen['top'] is not None}")
                continue
            true_tip = tip_at(model, data, q)
            want = rel_obs(q, zeros, true_tip, vial, axis, zeros, top, 0.5)
            got = rel_obs(q, zeros, tip, scene_seen["vial"], scene_seen["axis"], zeros, scene_seen["top"], 0.5)
            gaps = [100 * np.linalg.norm(got[i:i + 3] - want[i:i + 3]) for i in (12, 18, 21)]
            base = [100 * np.linalg.norm(tip_at(model, data, q + servo_off) - true_tip),
                    100 * np.linalg.norm(scene_seen["vial"] - vial)]
            worst.append((label, max(gaps), max(base), np.mean(gaps), np.mean(base)))
            print(f"  {label}: gap errors tip->vial {gaps[0]:.2f} cm, vial->slot {gaps[1]:.2f}, tip->slot {gaps[2]:.2f}"
                  f" | from the base: FK tip {base[0]:.2f}, vial {base[1]:.2f}")
    for label in ("exact camera", "camera from arm"):
        rows = [w for w in worst if w[0] == label]
        gap, base = np.mean([r[3] for r in rows]), np.mean([r[4] for r in rows])
        print(f"{label}: {len(rows)}/8 scenes measured (else the wrist board faced away at the hover); gap error "
              f"mean {gap:.2f} cm, worst {max(r[1] for r in rows):.2f} | base-frame error mean {base:.2f}, worst "
              f"{max(r[2] for r in rows):.2f}")
        # ponytail: 2 cm worst = what sim shows today (rack-marker plane tilt ~1 cm, vial detector on renders); tighten
        # with a bigger rack marker or the base board's plane
        assert len(rows) >= 5 and max(r[1] for r in rows) < 2.0 and gap < base, label
    print("ok")

if __name__ == "__main__":
    main()
