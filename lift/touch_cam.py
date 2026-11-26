"""Joint-offset calibration like `real.py touch`, but the spots come from the wall camera instead of a tape measure.

    cd lift
    uv run python touch_cam.py rack --camera 1                         # arm and hands clear: the camera reads the rack
    uv run python touch_cam.py read top_near --port COM9 --camera 1   # hold the jaw tip on that spot, then run
    uv run python touch_cam.py list                                    # readings so far, with their errors
    uv run python touch_cam.py fit                                     # fit the offsets, print before / after
    uv run python touch_cam.py fit --save                              # ... and write real_cal.json
    uv run python touch_cam.py clear                                   # start over

The rack is the ruler: vision.detect_rack gives its near-right corner and turn, and its sides are RACK_SIDE long and
RACK_H tall, so its corners are known points at two heights. Spots (robot's view; "near" = nearest the robot):
  top_near, bottom_near   the near-right corner, on the rack's top face / where it meets the mat
  top_far, bottom_far     the far-right corner (RACK_SIDE further from the robot), top / at the mat
  slot0 .. slot3          a hole's centre at the rim
`rack` reads the rack with the arm and hands out of view (a jaw over a corner would hide part of the yellow and
shift the corner) and keeps it in touch_cam/rack.json; the readings use that until the next `rack`. Move the rack
(to the robot's right side as well) and run `rack` again to spread the spots over the mat.

Read-only on the arm: nothing is written to the servos and torque is never switched on (after power-up the arm is
limp). Each `read` saves the joint readings, the camera's spot and a wall frame to touch_cam/. `fit` is real.py's
fit_offsets (pan, shoulder lift, elbow, wrist flex; least squares) on all readings; `--save` adds the corrections to
real_cal.json's offsets, as real.py touch does (back it up first). The truth here is the camera's frame (camera.json),
the same frame the policy gets its vial and rack in.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

import real
import vision
from so101 import scene
from so101.place import RACK_TOP

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "touch_cam")
LOG = os.path.join(OUT, "readings.json")
RACK = os.path.join(OUT, "rack.json")


def grab(camera):
    cap = vision.open_camera(int(camera))
    img = vision.grab(cap)
    cap.release()
    return img


def cmd_rack(args):
    """Read the rack with nothing in the way and keep it for the readings."""
    img = grab(args.camera)
    rack = vision.detect_rack(img, vision.load_camera())
    if rack is None:
        sys.exit("wall camera: no rack found")
    corner, yaw, _ = rack
    os.makedirs(OUT, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    vision.cv2.imwrite(os.path.join(OUT, f"{stamp}_rack.jpg"), img)
    json.dump({"corner": corner.tolist(), "yaw": float(yaw), "time": stamp}, open(RACK, "w"))
    print(f"rack: near-right corner {describe([*corner, RACK_TOP])[:22]}, turned {np.degrees(yaw):.1f} deg")


def rack_spots():
    """{name: xyz (m, sim frame)} from the last `rack` reading."""
    if not os.path.exists(RACK):
        sys.exit("run `touch_cam.py rack` first (arm and hands clear of the rack)")
    rack = json.load(open(RACK))
    corner, yaw = np.array(rack["corner"]), rack["yaw"]
    along = vision.RACK_SIDE * np.array([np.cos(yaw), np.sin(yaw)])     # the side running away from the robot
    spots = {"top_near": [*corner, RACK_TOP], "bottom_near": [*corner, scene.MAT_TOP],
             "top_far": [*(corner + along), RACK_TOP], "bottom_far": [*(corner + along), scene.MAT_TOP]}
    spots.update({f"slot{k}": [*vision.rack_slot(corner, yaw, k), RACK_TOP] for k in range(4)})
    return {k: np.array(v, float) for k, v in spots.items()}, corner, yaw


def read_joints(port, robot_id):
    """The 6 joint angles (sim rad, through real_cal.json) from a read-only bus connection; exits if torque is on."""
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    robot = SO101Follower(SO101FollowerConfig(port=port, id=robot_id, use_degrees=True,
                                              disable_torque_on_disconnect=False))
    bus = robot.bus
    bus.connect()
    try:
        if any(bus.sync_read("Torque_Enable", normalize=False).values()):
            sys.exit("torque is on: power-cycle the arm (holding it) so it comes up limp, then read again")
        values = bus.sync_read("Present_Position")
    finally:
        bus.disconnect(disable_torque=False)
    raw = np.array([values[joint] for joint in real.ARM])
    return raw, real.to_sim(raw, real.load_cal())


def load():
    return json.load(open(LOG)) if os.path.exists(LOG) else []


def describe(xyz):
    fwd, left = 100 * (np.asarray(xyz)[:2] - real.PAN_XY)
    return f"{fwd:5.1f} fwd {left:5.1f} left {100 * xyz[2]:4.1f} high"


def cmd_read(args):
    spots, corner, yaw = rack_spots()
    img = grab(args.camera)                         # for the record: where the jaw tip really was
    if args.spot not in spots:
        sys.exit(f"unknown spot {args.spot}: {', '.join(spots)}")
    raw, q = read_joints(args.port, args.id)
    tip = real.Kin()(q)[0]
    os.makedirs(OUT, exist_ok=True)
    readings = load()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    vision.cv2.imwrite(os.path.join(OUT, f"{stamp}_{args.spot}.jpg"), img)
    readings.append({"spot": args.spot, "time": stamp, "raw": raw.tolist(), "q": q.tolist(),
                     "target": spots[args.spot].tolist(), "rack_corner": corner.tolist(), "rack_yaw": float(yaw),
                     "offset_used": real.load_cal()["offset"]})
    json.dump(readings, open(LOG, "w"), indent=1)
    d = 100 * (tip - spots[args.spot])
    print(f"reading {len(readings)}: {args.spot}  rack corner {describe([*corner, RACK_TOP])[:22]}, turned "
          f"{np.degrees(yaw):.1f} deg")
    print(f"  servos say {describe(tip)}; truth {describe(spots[args.spot])}")
    print(f"  servos - truth: {d[0]:+.1f} fwd {d[1]:+.1f} left {d[2]:+.1f} up (cm)")


def cmd_list(args):
    kin = real.Kin()
    for k, r in enumerate(load(), 1):
        d = 100 * (kin(np.array(r["q"]))[0] - np.array(r["target"]))
        print(f"{k:2d} {r['spot']:11s} truth {describe(r['target'])}  servos - truth {d[0]:+5.1f} fwd {d[1]:+5.1f} left "
              f"{d[2]:+5.1f} up")


def cmd_fit(args):
    readings = load()
    if len(readings) < 4:
        sys.exit(f"{len(readings)} readings: need at least 4 (better 6+, spread over the mat and both heights)")
    q = [np.array(r["q"]) for r in readings]
    targets = [np.array(r["target"]) for r in readings]
    corrections, before, after = real.fit_offsets(q, targets)
    for r, b, a in zip(readings, before, after):
        print(f"  {r['spot']:11s} {describe(r['target'])}: error {100 * np.linalg.norm(b):4.1f} cm -> "
              f"{100 * np.linalg.norm(a):4.1f} cm")
    rms_before = 100 * np.sqrt((before ** 2).sum(1).mean())
    rms = 100 * np.sqrt((after ** 2).sum(1).mean())
    print(f"offset corrections (deg) pan/lift/elbow/wrist flex: {np.degrees(corrections).round(1)}; "
          f"error {rms_before:.1f} -> {rms:.1f} cm rms")
    if not args.save:
        print("not saved (add --save)")
        return
    calibration = real.load_cal()
    if any(abs(a - b) > 1e-9 for a, b in zip(calibration["offset"], readings[0]["offset_used"])):
        sys.exit("real_cal.json changed since these readings: clear and read again")
    calibration["offset"] = list(np.array(calibration["offset"]) + np.r_[corrections, 0])   # wrist roll unchanged
    with open(real.CAL_JSON, "w") as file:
        json.dump(calibration, file, indent=1)
    print(f"saved to {real.CAL_JSON}. Re-read a spot or two: they should be within ~1 cm. Then `clear`.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    rack = sub.add_parser("rack", help="read the rack's pose (arm and hands clear)")
    rack.add_argument("--camera", default="1")
    read = sub.add_parser("read", help="one reading: hold the jaw tip on the spot first")
    read.add_argument("spot")
    read.add_argument("--port", required=True)
    read.add_argument("--id", default="lab_follower")
    read.add_argument("--camera", default="1")
    sub.add_parser("list", help="readings so far")
    fit = sub.add_parser("fit", help="fit the offsets on all readings")
    fit.add_argument("--save", action="store_true", help="write the corrected offsets to real_cal.json")
    sub.add_parser("clear", help="delete the readings")
    args = parser.parse_args()
    if args.cmd == "clear":
        if os.path.exists(LOG):
            os.remove(LOG)
        print("readings cleared")
        return
    {"rack": cmd_rack, "read": cmd_read, "list": cmd_list, "fit": cmd_fit}[args.cmd](args)


if __name__ == "__main__":
    main()
