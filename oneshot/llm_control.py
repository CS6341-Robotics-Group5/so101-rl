"""One demonstration, then a language model drives the arm. Plain script.

    cd oneshot
    uv run python llm_control.py --port /dev/tty.usbmodem5B901033001 --model anthropic/claude-fable-5.2 --scene 3
    uv run python llm_control.py --dry-run --model manual      # no robot, no API: you type the tool calls
    uv run python session.py --model ... --grip 80             # all test spots for one model, guided
    uv run python llm_control.py --port ... --model ... --tubes 2   # for fun: two tubes, both into the rack

Ctrl-C during an attempt stops it (the arm holds still) and asks why: safety, stuck in a loop (both count as a
failure), or a setup problem of yours (not counted; session.py offers that spot again).

How this fits: the one-shot experiment (../docs/directions.md). The model is shown ONE recorded demo (keyframes from
the LeRobot dataset: both camera images, where the gripper tip was, joint angles, jaw open/closed), then the live
cameras. It acts through a few tools (move the tip, turn the wrist, open/close the jaw, go to a demo pose); this
script turns each call into a slow, checked arm motion (IK, floor limit, self-collision check) and sends back fresh
images. No training and no weight updates: whatever it takes from the demo, it takes in-context.

Models: any OpenAI-compatible chat API with tool calling and image input. Default: OpenRouter, key read from the
OPENROUTER_API_KEY environment variable. A local server (e.g. on the Jetson Thor) works the same with --base-url.
Each episode is logged to runs/<time>_<model>/; the outcome you type at the end goes to results.csv.

Joint units: real.py's (sim radians) via real_cal.json. Those offsets were measured on the old arm; on the new one
they are off by a few degrees, which shifts absolute positions by ~1-2 cm. Relative moves checked against the
cameras don't care; run `real.py zero --id lab_follower2` if absolute positions start to matter.
"""
import argparse
import atexit
import base64
import csv
import glob
import hashlib
import json
import os
import ssl
import sys
import threading
import time
import urllib.request

import certifi
import cv2
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "lift"))       # real.py, vision.py (so101/ is installed by uv sync)
import real                                                 # noqa: E402
from so101.env import ARM                                   # noqa: E402
from so101.lift import ik                                   # noqa: E402
import vision                                               # noqa: E402  (../lift: the front camera's calibration)

DATASET = os.path.expanduser("~/.cache/huggingface/lerobot/yusuf/so101_place_20261110_133722")
FPS = 30
MAX_MOVE = 8.0          # cm per tool call
SPEED = 5.0             # cm/s for tip moves
TURN_SPEED = 0.8        # rad/s for joint moves
FLOOR = -0.5            # cm: the tip may not go lower (30 demo grasps: -0.1 to 1.7, median 0.7; the mat is foam)
CAPTION_LINES = 7       # lines of model text under the video
CLEAR = 8.0             # cm: go_to_demo_pose crosses this far above the higher of its two ends
TOOLS = 2               # bump whenever tool behaviour changes (2: jaw keeps squeezing after a grasp); in setup_id
KIN = real.Kin()
# python.org Python on macOS ships no CA certificates: use certifi's, minus eMudhra's roots (distrusted)
SSL = ssl.create_default_context(cadata="\n\n".join(
    b for b in open(certifi.where()).read().split("\n\n") if "eMudhra" not in b))

SYSTEM = """You control a SO-101 robot arm (5 joints plus a two-finger gripper) on a table.
Coordinates are in cm in the robot's frame: forward = away from the robot's base, left = the robot's left,
up = above the table. The mat surface is at about up = 1 cm. "Tip" is the point between the fingertips.
Two cameras: "front" is fixed and looks across the mat toward the robot; "wrist" is on the gripper and looks
along the fingers.
Front camera layout (it sits off the robot's left side, so the view is oblique and these are approximate): the
robot's base is at the top right of the image. Forward (away from the base) runs toward the image's left; the
robot's left runs down the image, toward the camera; up is up. The rack is the yellow block below and left of
the base.
Every front image has a grid drawn at mat level: yellow lines are forward (f15 = 15 cm forward ... f35), blue lines
are left (L-15 ... L20). Read positions of things lying on the mat, like the tube, straight off it (to about 1-2 cm).
Raised things (the rack's top, the gripper, a held tube) appear shifted away from their true grid position.

First you get ONE demonstration of the task: keyframes with both camera images and the arm's state at each.
Then do the same task in the current scene. Only the tube's position and direction differ from the demonstration.

Act only through the tools. Each call moves the arm, then you get fresh images and the new state. Tip moves are
limited to 8 cm per call. Work step by step and check the images after each move, especially the wrist camera
before closing the jaw and before letting go. Call done when the task is finished, or if you cannot finish.

The wrist camera can't show height: things below the fingertips still look as if they are between the jaws.
Judge height from the tip's "up" number. Grip the tube's body near its middle, not its conical end. Go low before
closing (tip at up = 0 to 0.5 cm), so the tube sits deep between the fingers: held at the fingertips it tilts when
lifted. A close that ends near 0 % open has missed."""

TWO_TUBES = """

THIS TIME THERE ARE TWO TUBES on the mat. Put both in the rack, each standing upright in its own slot: the first in
the demonstration's slot, the second in another empty slot. The demonstration's release pose only fits its own slot;
for the second tube, move above an empty slot yourself (raised things look shifted in the front image's grid)."""

XYZ = {"forward_cm": {"type": "number"}, "left_cm": {"type": "number"}, "up_cm": {"type": "number"}}


def tool(name, desc, props, required=()):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": list(required)}}}


def tools(keys):
    return [
        tool("move", "Move the tip by this much (cm), keeping the gripper's orientation.", XYZ),
        tool("move_to", "Move the tip to this position (cm), keeping the gripper's orientation.", XYZ, XYZ),
        tool("turn_wrist", "Turn the wrist by these angles (degrees): roll spins the gripper about its own axis, "
             "flex tilts it up/down.", {"roll_deg": {"type": "number"}, "flex_deg": {"type": "number"}}),
        tool("gripper", "Open or close the jaw.", {"action": {"type": "string", "enum": ["open", "close"]}},
             ["action"]),
        tool("go_to_demo_pose", "Move the whole arm to the exact joint angles of a demonstration keyframe "
             "(the jaw stays as it is).", {"keyframe": {"type": "string", "enum": list(keys)}}, ["keyframe"]),
        tool("done", "End the episode.", {"success": {"type": "boolean"}, "note": {"type": "string"}},
             ["success"]),
    ]


# ---------- the demonstration ----------

def load_demo(root, ep):
    """Keyframes of one episode: name -> (LeRobot state, front image, wrist image). Cut where the jaw opens/closes."""
    data = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(f"{root}/data/*/*.parquet")))
    s = np.stack(data[data.episode_index == ep]["observation.state"])
    jaw = s[:, 5]
    opened = jaw > (np.percentile(jaw, 5) + np.percentile(jaw, 95)) / 2
    flips = np.flatnonzero(opened[1:] != opened[:-1]) + 1
    grasp = next(k for k in flips if not opened[k])                     # first time the jaw closes
    release = next(k for k in flips if k > grasp and opened[k])         # then opens again: the tube is in the slot
    approach = max([k for k in flips if k < grasp and opened[k]], default=max(grasp - FPS, 0))
    keys = {"start": 0, "jaw opened above the tube": approach, "grasped": grasp,
            "lifted": min(grasp + FPS, release), "released in the slot": release, "end": len(s) - 1}
    meta = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(f"{root}/meta/episodes/*/*.parquet")))
    row = meta[meta.episode_index == ep].iloc[0]
    out = {}
    for name, k in keys.items():
        imgs = []
        for cam in ("front", "wrist"):
            v = cv2.VideoCapture(glob.glob(f"{root}/videos/observation.images.{cam}/*/*.mp4")[0])
            v.set(cv2.CAP_PROP_POS_MSEC, 1000 * (row[f"videos/observation.images.{cam}/from_timestamp"] + k / FPS))
            imgs.append(v.read()[1])                                     # BGR, as cv2 encodes it
        out[name] = (s[k], *imgs)
    return out


def describe(raw, cal):
    """Arm state as the model reads it."""
    p, _ = KIN(real.to_sim(raw, cal))
    f, l, u = 100 * p
    return (f"tip {f:.1f} cm forward, {l:.1f} cm left, {u:.1f} cm up; jaw {raw[5]:.0f} % open; joints (deg) pan "
            f"{raw[0]:.0f}, shoulder {raw[1]:.0f}, elbow {raw[2]:.0f}, wrist flex {raw[3]:.0f}, wrist roll {raw[4]:.0f}")


CAM = vision.load_camera()


def grid(bgr):
    """Mat-level grid in robot cm on a front image (camera calibrated to the arm in session 7: ~1-2 cm on the mat)."""
    im, z = bgr.copy(), real.scene.MAT_TOP
    for fwd in range(15, 40, 5):
        a, b = vision.project(CAM, [[fwd / 100, -0.15, z], [fwd / 100, 0.20, z]]).astype(int)
        cv2.line(im, tuple(a), tuple(b), (0, 200, 255), 1)
        cv2.putText(im, f"f{fwd}", tuple(b + [-12, 16]), 0, 0.45, (0, 200, 255), 1)
    for left in range(-15, 25, 5):
        a, b = vision.project(CAM, [[0.15, left / 100, z], [0.35, left / 100, z]]).astype(int)
        cv2.line(im, tuple(a), tuple(b), (255, 160, 0), 1)
        cv2.putText(im, f"L{left}", tuple(a + [4, -4]), 0, 0.45, (255, 160, 0), 1)
    return im


def image(bgr):
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf).decode()}}


# ---------- arms: read() / write() in real.py's units (sim radians), plus raw() and images() ----------

class Arm:
    """The follower with its two cameras, through LeRobot."""
    realtime = True

    def __init__(self, port, robot_id, cams, grip=50):
        from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        cfg = {n: OpenCVCameraConfig(index_or_path=i, width=640, height=480, fps=30) for n, i in cams.items()}
        self.robot = SO101Follower(SO101FollowerConfig(port=port, id=robot_id, use_degrees=True, cameras=cfg,
                                                       disable_torque_on_disconnect=False))
        self.robot.connect(calibrate=False)
        if grip != 50:      # LeRobot caps the gripper at 50 % torque, 25 % once stalled on an object (anti-burnout)
            with self.robot.bus.torque_disabled("gripper"):
                self.robot.bus.write("Max_Torque_Limit", "gripper", grip * 10)
                self.robot.bus.write("Overload_Torque", "gripper", grip // 2)
        self.cal = real.load_cal()

    def raw(self):
        pos = self.robot.bus.sync_read("Present_Position")
        return np.array([pos[j] for j in ARM])

    def read(self):
        return real.to_sim(self.raw(), self.cal)

    def write(self, q):
        self.robot.send_action({f"{j}.pos": float(v) for j, v in zip(ARM, real.to_real(q, self.cal))})

    def images(self):
        return [self.robot.cameras[c].read_latest()[..., ::-1].copy() for c in ("front", "wrist")]   # RGB -> BGR

    def record(self, path, fps=15):
        """Both cameras side by side into an mp4, in the background, until close(); self.caption (the model's latest
        reasoning and tool calls) runs underneath."""
        self.recording, self.caption = True, []

        def loop():
            vid = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 480 + 22 * CAPTION_LINES + 8))
            while self.recording:
                t0 = time.perf_counter()
                bar = np.zeros((22 * CAPTION_LINES + 8, 1280, 3), np.uint8)
                for k, line in enumerate(self.caption[:CAPTION_LINES]):
                    cv2.putText(bar, line, (8, 20 + 22 * k), 0, 0.5, (255, 255, 255) if k else (0, 220, 255), 1)
                vid.write(np.vstack([np.hstack(self.images()), bar]))
                time.sleep(max(0, 1 / fps - (time.perf_counter() - t0)))
            vid.release()
        self.video = threading.Thread(target=loop, daemon=True)
        self.video.start()
        atexit.register(self.stop_video)        # also on Ctrl-C, so the mp4 is finished and playable

    def stop_video(self):
        if getattr(self, "video", None):
            self.recording = False
            self.video.join()

    def close(self):
        self.stop_video()
        input("Support the arm, then press Enter to switch the motors off. ")
        self.robot.bus.disable_torque()
        self.robot.disconnect()


class DryArm:
    """No hardware: the arm is wherever it was last told to be; the cameras show the demo's first frames."""
    realtime = False

    def __init__(self, raw, imgs):
        self.cal, self.q, self.imgs = real.load_cal(), real.to_sim(raw, real.load_cal()), imgs

    def raw(self):
        return real.to_real(self.q, self.cal)

    def read(self):
        return self.q.copy()

    def write(self, q):
        self.q = np.array(q, dtype=float)

    def images(self):
        return self.imgs

    def close(self):
        pass


# ---------- tools -> arm motion ----------

def reach(q, target, R):
    """Joint angles for a tip move, and a note for the model. Keep the whole gripper orientation if the 5-joint arm
    can; else keep only the jaws' y-axis (the direction a held tube points, as ../so101/place.py's
    ik_axis does); else just reach the point and say how far the gripper tilted."""
    goal, err, _ = ik(real.MODEL, target, R, q)
    if err < 0.003:
        return goal, err, ""
    for axis in (R[:, 1], None):
        goal = dls(q, target, axis)
        err = float(np.linalg.norm(target - KIN(goal)[0]))
        if err < 0.003:
            break
    tilt = np.degrees(np.arccos(np.clip(KIN(goal)[1][:, 1] @ R[:, 1], -1, 1)))
    return goal, err, f" (the gripper had to tilt {tilt:.0f} deg to get there)" if tilt > 5 else ""


def dls(q, target, axis):
    """Damped least squares: tip to target, and the jaws' y-axis along axis unless axis is None."""
    d, tip, goal = real.mujoco.MjData(real.MODEL), real.MODEL.site("gripperframe").id, np.array(q, dtype=float)
    jp, jr = np.zeros((3, real.MODEL.nv)), np.zeros((3, real.MODEL.nv))
    for _ in range(300):
        d.qpos[:6] = goal
        real.mujoco.mj_kinematics(real.MODEL, d)
        real.mujoco.mj_comPos(real.MODEL, d)
        real.mujoco.mj_jacSite(real.MODEL, d, jp, jr, tip)
        err = target - d.site_xpos[tip]
        J = jp[:, :5]
        if axis is not None:
            err = np.r_[err, 0.5 * np.cross(d.site_xmat[tip].reshape(3, 3)[:, 1], axis)]
            J = np.vstack([J, jr[:, :5]])
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(len(err)), err)
        goal[:5] = np.clip(goal[:5] + dq, real.LO[:5], real.HI[:5])
    return goal


def go(arm, goal, seconds):
    """Checked joint-space move: refuses paths through the floor or into the arm itself. Returns an error or None."""
    if not np.all(np.isfinite(goal)):          # the model's JSON can carry NaN/Infinity, which pass every < check
        return "refused: not a number"
    start = arm.read()
    path = [start + s * (goal - start) for s in np.linspace(0, 1, 10)]
    if min(100 * KIN(q)[0][2] for q in path) < FLOOR:
        return f"refused: the tip would go below up = {FLOOR} cm"
    touch = [real.TOUCH(q) for q in path]
    if any(touch[touch.index(False):] if False in touch else touch[-1:]):    # leaving a contact it starts in is fine
        return "refused: the arm would hit itself"
    for q in [start + s * (goal - start) for s in np.linspace(0, 1, max(int(seconds * 60), 1))[1:]]:
        t0 = time.perf_counter()
        arm.write(q)                                # real.move would re-check and refuse any start in contact
        if arm.realtime:
            time.sleep(max(0, 1 / 60 - (time.perf_counter() - t0)))
    return None


def run_tool(arm, name, args, demo, jaw_open):
    q = arm.read()
    if getattr(arm, "jaw_target", None) is not None:
        q[5] = arm.jaw_target   # keep commanding the last gripper call: a stalled jaw's own reading would stop the squeeze
    p, R = KIN(q)
    if name in ("move", "move_to"):
        d = np.array([args.get(k, 0.0) for k in XYZ]) / 100
        target = p + d if name == "move" else np.where([k in args for k in XYZ], d, p)
        if np.linalg.norm(target - p) > MAX_MOVE / 100:
            return f"refused: that is {100 * np.linalg.norm(target - p):.1f} cm, more than {MAX_MOVE} cm per call"
        goal, err, note = reach(q, target, R)
        goal[5] = q[5]
        if err > 0.01:
            return f"refused: can't reach that point (nearest is {100 * err:.1f} cm away)"
        return (go(arm, goal, max(0.6, 100 * np.linalg.norm(target - p) / SPEED)) or "ok") + note
    if name == "turn_wrist":
        goal = q.copy()
        goal[3] += np.radians(args.get("flex_deg", 0.0))
        goal[4] += np.radians(args.get("roll_deg", 0.0))
        want = goal.copy()
        goal[:5] = np.clip(goal[:5], real.LO[:5], real.HI[:5])
        note = " (stopped at the joint's limit)" if np.any(goal != want) else ""
        return (go(arm, goal, max(0.6, np.abs(goal - q).max() / TURN_SPEED)) or "ok") + note
    if name == "gripper":
        goal = q.copy()
        goal[5] = real.to_sim(np.r_[np.zeros(5), jaw_open if args["action"] == "open" else 0.0], arm.cal)[5]
        err = go(arm, goal, 0.8)
        if err:
            return err
        arm.jaw_target = goal[5]
        time.sleep(0.3 if arm.realtime else 0)
        jaw = arm.raw()[5]
        held = " (stopped early: probably holding something)" if args["action"] == "close" and jaw > 5 else ""
        return f"jaw now {jaw:.0f} % open{held}"
    if name == "go_to_demo_pose":
        goal = real.to_sim(demo[args["keyframe"]][0], arm.cal)
        goal[5] = q[5]
        # up, across, down: a straight joint-space swing drags a held tube through the rack
        pg, Rg = KIN(goal)
        h = max(p[2], pg[2]) + CLEAR / 100
        up_here, e1, _ = reach(q, np.r_[p[:2], h], R)
        up_there, e2, _ = reach(goal, np.r_[pg[:2], h], Rg)
        path = [up_here, up_there, goal] if max(e1, e2) < 0.01 else [goal]   # can't get that high: go direct
        for w in path:
            w[5] = q[5]
            err = go(arm, w, max(1.0, np.abs(w[:5] - arm.read()[:5]).max() / TURN_SPEED))
            if err:
                return err
        return None
    return f"unknown tool {name}"


# ---------- the model ----------

def chat(a, key, messages, tool_list):
    body = {"model": a.model, "messages": messages, "tools": tool_list}
    if a.provider:      # OpenRouter: only these providers, in this order (e.g. google-vertex/us)
        body["provider"] = {"order": a.provider.split(","), "allow_fallbacks": False}
    if a.model.startswith("anthropic/"):    # cache the demo (same 12 images every call); other APIs cache by themselves
        demo = messages[1]["content"]
        demo[len(demo) - 4]["cache_control"] = {"type": "ephemeral"}   # last demo block, before the live view
    headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}
    req = urllib.request.Request(a.base_url.rstrip("/") + "/chat/completions", json.dumps(body).encode(), headers)
    with urllib.request.urlopen(req, timeout=600, context=SSL) as r:
        return json.load(r)


def manual(messages, tool_list):
    """Stand-in model for testing: type `name {json args}` (e.g. `move {"up_cm": 3}`)."""
    print("\n" + [c["text"] for c in messages[-1]["content"] if c["type"] == "text"][-1])
    name, _, args = input("tool> ").strip().partition(" ")
    call = {"id": f"m{len(messages)}", "type": "function", "function": {"name": name, "arguments": args or "{}"}}
    return {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [call]}}], "usage": {}}


def observation(arm, label):
    imgs = list(arm.images())
    imgs[0] = grid(imgs[0])                     # saved per call as the model saw it; the video stays clean
    return imgs, {"role": "user", "content": [{"type": "text", "text": f"{label}. Arm: {describe(arm.raw(), arm.cal)}."
                                               " Images: front camera, then wrist camera."}, *map(image, imgs)]}


def step(a, key, arm, messages, tool_list, demo, jaw_open, imgs, out, log, call, res):
    """One model call and its tools. Fills res with tokens, cost, claimed (None until done) and the next images."""
    for k, im in enumerate(imgs):
        cv2.imwrite(os.path.join(out, f"{call:03d}_{('front', 'wrist')[k]}.jpg"), im)
    ts = time.perf_counter()
    if a.model != "manual":
        print(f"[{call}] waiting for {a.model}...", end="", flush=True)
    resp = manual(messages, tool_list) if a.model == "manual" else chat(a, key, messages, tool_list)
    latency = time.perf_counter() - ts
    msg = resp["choices"][0]["message"]
    usage = resp.get("usage") or {}
    if a.model != "manual":
        print(f" {latency:.0f} s, {usage.get('prompt_tokens', '?')} tokens in, "
              f"{usage.get('completion_tokens', '?')} out, ${usage.get('cost') or 0:.4f} ({resp.get('provider', '?')})")
        for k in ("reasoning", "content"):
            if msg.get(k):
                print(f"    {k}: {' '.join(str(msg[k]).split())[:400]}")
    res.update({"in": usage.get("prompt_tokens", 0), "out": usage.get("completion_tokens", 0), "claimed": None,
                "cost": usage.get("cost") or 0.0})                  # USD, as OpenRouter bills it
    text = " ".join(str(msg.get("reasoning") or msg.get("content") or "").split())
    arm.caption = [f"[{call}] {a.model}  {latency:.0f} s"] + [text[i:i + 150] for i in range(0, 450, 150) if
                                                                 text[i:i + 150]]
    arm.caption += [f"-> {tc['function']['name']} {tc['function']['arguments']}"[:150]
                    for tc in msg.get("tool_calls") or []]
    messages.append({k: msg[k] for k in ("role", "content", "tool_calls") if msg.get(k) is not None})
    results, claimed = [], None
    for tc in msg.get("tool_calls") or []:
        name = tc["function"]["name"]
        try:
            args = json.loads(tc["function"]["arguments"] or "{}")
        except json.JSONDecodeError:
            args, result = {}, "bad arguments: not valid JSON"
        else:
            result = "episode over" if name == "done" else (run_tool(arm, name, args, demo, jaw_open) or "ok")
        if name == "done":
            claimed = bool(args.get("success"))
        results.append((name, args, result))
        messages.append({"role": "tool", "tool_call_id": tc["id"], "content": result})
        print(f"[{call}] {name} {args} -> {result}")
        arm.caption = [c + (f"  => {result}"[:60] if c.startswith(f"-> {name} ") else "") for c in arm.caption]
    log.write(json.dumps({"call": call, "latency_s": round(latency, 2), "usage": usage, "text": msg.get("content"),
                          "tools": results}) + "\n")
    log.flush()
    res["claimed"] = claimed
    if claimed is not None:
        return
    # keep the demo and the newest view; older views lose their images (the context would grow without bound)
    for m in messages[2:]:
        if m["role"] == "user":
            m["content"] = [c for c in m["content"] if c["type"] == "text"]
    imgs, obs = observation(arm, "After your last action" if results else
                            "No tool was called. Act through the tools; call done when finished")
    messages.append(obs)
    res["imgs"] = imgs


COLUMNS = ["time", "model", "demo", "scene", "placed", "model_claimed", "calls", "seconds", "tokens_in", "tokens_out",
           "run", "note", "cost_usd", "stopped", "counted", "setup", "tubes"]


def setup_id(a):
    """Fingerprint of everything the model's chances depend on besides the model: prompt, tools' limits, demo, grip.
    Attempts are only comparable within one setup id."""
    parts = [TOOLS, SYSTEM, TWO_TUBES if a.tubes == 2 else "", MAX_MOVE, SPEED, TURN_SPEED, FLOOR, CLEAR, a.demo, a.grip]
    return hashlib.sha1(repr(parts).encode()).hexdigest()[:8]


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="model name at the API, or 'manual' to type the calls yourself")
    p.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    p.add_argument("--provider", default="", help="OpenRouter provider(s), comma-separated, e.g. google-vertex/us")
    p.add_argument("--key-env", default="OPENROUTER_API_KEY", help="environment variable holding the API key "
                   "('' for a local server without one)")
    p.add_argument("--port")
    p.add_argument("--grip", type=int, default=50, help="gripper torque cap, %% of max (LeRobot's default 50; the "
                   "demos were recorded at 50). Higher holds tighter; don't leave it squeezing for minutes")
    p.add_argument("--id", default="lab_follower2")
    p.add_argument("--front", type=int, default=0, help="camera index")
    p.add_argument("--wrist", type=int, default=1, help="camera index")
    p.add_argument("--dataset", default=DATASET)
    p.add_argument("--demo", type=int, default=25, help="which recorded episode is the demonstration")
    p.add_argument("--scene", default="", help="test-spot label, logged with the result")
    p.add_argument("--calls", type=int, default=40, help="model calls allowed per episode")
    p.add_argument("--tubes", type=int, choices=(1, 2), default=1, help="2: both tubes into the rack (for fun)")
    p.add_argument("--dry-run", action="store_true", help="no robot: the arm only moves in the kinematic model")
    return p


def main(argv=None):
    """One attempt. Returns its results.csv row as a dict (None for a dry run)."""
    a = parser().parse_args(argv)
    if a.tubes == 2 and a.calls == 40:
        a.calls = 80

    key = os.environ.get(a.key_env) if a.key_env else None
    if a.model != "manual" and a.key_env and not key:
        raise SystemExit(f"{a.key_env} is not set in this shell (export it first; it is never printed)")
    demo = load_demo(a.dataset, a.demo)
    jaw_open = max(demo["jaw opened above the tube"][0][5], 35)  # demo opened to 22 % for an 18 % tube: no margin
    arm = DryArm(demo["start"][0], list(demo["start"][1:])) if a.dry_run else \
        Arm(a.port, a.id, {"front": a.front, "wrist": a.wrist}, a.grip)

    out = os.path.join(HERE, "runs", time.strftime("%Y%m%d-%H%M%S") + "_" + a.model.replace("/", "_"))
    os.makedirs(out)
    log = open(os.path.join(out, "log.jsonl"), "w")
    if not a.dry_run:
        arm.record(os.path.join(out, "video.mp4"))

    content = [{"type": "text", "text": "DEMONSTRATION (task: pick up the tube and stand it upright in the rack)."}]
    for name, (raw, front, wrist) in demo.items():
        content += [{"type": "text", "text": f"Keyframe '{name}': {describe(raw, arm.cal)}."}, image(grid(front)),
                    image(wrist)]
    if not a.dry_run:
        print("Arm to the demo's start pose.")
        err = go(arm, np.r_[real.to_sim(demo["start"][0], arm.cal)[:5], arm.read()[5]], 3.0)
        if err:
            arm.close()
            raise SystemExit(f"Couldn't reach the start pose ({err}). Move the arm upright by hand and rerun.")
    imgs, obs = observation(arm, "NOW, the current scene. Do the task")
    messages = [{"role": "system", "content": SYSTEM + (TWO_TUBES if a.tubes == 2 else "")},
                {"role": "user", "content": content + obs["content"]}]
    tool_list = tools(demo)
    t0, claimed, n_in, n_out, cost, call, stopped = time.perf_counter(), None, 0, 0, 0.0, 0, ""
    try:
        for call in range(a.calls):
            res = {}
            step(a, key, arm, messages, tool_list, demo, jaw_open, imgs, out, log, call, res)
            n_in, n_out, cost, claimed = n_in + res["in"], n_out + res["out"], cost + res["cost"], res["claimed"]
            if claimed is not None:
                break
            imgs = res["imgs"]
    except KeyboardInterrupt:
        stopped = {"s": "safety", "l": "loop"}.get(input("\n\nStopped. Why? [s]afety, [l]oop / stuck, [o]ther: my setup "
                                                        "problem, doesn't count ").strip().lower()[:1], "other")
    seconds = time.perf_counter() - t0
    if a.dry_run:
        print(f"dry run over: {call + 1} calls, {seconds:.0f} s, ${cost:.4f} -> {out}")
        return None
    what = "both tubes standing in slots" if a.tubes == 2 else "the tube standing in the slot"
    placed = input(f"\nModel says {'success' if claimed else 'failure' if claimed is False else 'nothing'}. "
                   f"Is {what}? [y/n] ").strip().lower() == "y"
    note = input("Note (Enter to skip): ")
    arm.close()
    path = os.path.join(HERE, "results.csv")
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(COLUMNS)
        row = dict(zip(COLUMNS, [time.strftime("%Y-%m-%d %H:%M"), a.model, a.demo, a.scene, int(placed), claimed,
                                 call + 1, round(seconds), n_in, n_out, os.path.basename(out), note, round(cost, 4),
                                 stopped, int(stopped != "other"), setup_id(a), a.tubes]))
        w.writerow(row.values())
    print(f"{'placed' if placed else 'not placed'}; {call + 1} calls, {seconds:.0f} s, ${cost:.4f} -> {out}")
    return row


if __name__ == "__main__":
    main()
