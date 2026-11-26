"""Where does the arm think its jaw tip is? Read-only: hold the jaw tip on a known spot by hand, press Enter, compare.

    cd lift
    uv run python tip_where.py --port COM9 --camera 1

Nothing is written to the servos: no goal, no torque change (after power-up the servos come up with torque off, so
the arm is limp and you move it by hand). Each Enter reads the 6 joints, turns them into sim angles through
real_cal.json (as RealArm.read does) and puts them through forward kinematics (real.Kin) to get the tip the servos
believe in. Known spots come from the wall camera's rack (vision.detect_rack, one frame at the start):
  corner  the rack's top near-right corner (nearest the robot, farthest from the camera)
  slot0   the centre of slot 0's hole, at the rim
The difference is what the arm gets wrong by itself, with no policy, no camera correction and no gripper check.

2026-11-25 why: after a servo-bus crash and a power-cycle the policy reached for the vial and closed the jaws on the
rack, ~10 cm left of where the servo readings put the tip.
"""
import argparse
import os

import numpy as np

import real
import vision
from so101.place import RACK_TOP

HERE = os.path.dirname(os.path.abspath(__file__))


def known_spots(camera):
    """{name: xyz (m, sim frame)} from one wall frame, or {} if the rack isn't found."""
    cam = vision.load_camera()
    cap = vision.open_camera(int(camera))
    img = vision.grab(cap)
    cap.release()
    vision.cv2.imwrite(os.path.join(HERE, "tip_where_scene.jpg"), img)
    rack = vision.detect_rack(img, cam)
    if rack is None:
        print("wall camera: no rack found; readings only, no comparison")
        return {}
    corner, yaw, _ = rack
    fwd, left = 100 * (corner - real.PAN_XY)
    print(f"wall camera: rack corner {fwd:.1f} fwd {left:.1f} left, turned {np.degrees(yaw):.1f} deg")
    along = vision.RACK_SIDE * np.array([np.cos(yaw), np.sin(yaw)])     # the rack's side running away from the robot
    spots = {"corner": np.array([*corner, RACK_TOP]),                  # nearest the robot, robot's right side
             "far": np.array([*(corner + along), RACK_TOP])}           # farthest from the robot, robot's right side
    spots.update({f"slot{k}": np.array([*vision.rack_slot(corner, yaw, k), RACK_TOP]) for k in range(4)})
    return spots


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", required=True)
    parser.add_argument("--id", default="lab_follower")
    parser.add_argument("--camera", default="1", help="wall camera index, for the rack's known spots")
    args = parser.parse_args()
    spots = known_spots(args.camera)
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    robot = SO101Follower(SO101FollowerConfig(port=args.port, id=args.id, use_degrees=True,
                                              disable_torque_on_disconnect=False))
    bus, cal, kin = robot.bus, real.load_cal(), real.Kin()
    bus.connect()
    try:
        torque = bus.sync_read("Torque_Enable", normalize=False)
        if any(torque.values()):
            print(f"torque is ON for {[k for k, v in torque.items() if v]}: this script won't change that. Power-cycle "
                  "the arm (holding it) for a limp arm, then run again.")
            return
        print("arm limp (torque off). Hold the jaw tip on a spot, then Enter; type a spot name + Enter to compare "
              f"({', '.join(spots) or 'none found'}); q + Enter quits.")
        while True:
            answer = input("> ").strip().lstrip("﻿").lower()   # PowerShell pipes a byte-order mark first
            if answer == "q":
                break
            values = bus.sync_read("Present_Position")
            raw = np.array([values[joint] for joint in real.ARM])
            tip = kin(real.to_sim(raw, cal))[0]
            fwd, left = 100 * (tip[:2] - real.PAN_XY)
            print(f"  joints (deg, gripper %): {np.round(raw, 1).tolist()}")
            print(f"  servos say the tip is {fwd:.1f} fwd {left:.1f} left {100 * tip[2]:.1f} cm high")
            if answer in spots:
                d = 100 * (tip - spots[answer])
                print(f"  vs {answer}: servos - truth = {d[0]:+.1f} fwd {d[1]:+.1f} left {d[2]:+.1f} up (cm)")
    finally:
        bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
