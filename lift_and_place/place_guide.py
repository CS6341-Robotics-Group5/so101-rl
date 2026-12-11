"""Live placement guide for the wall camera: where the rack and the vial are now, against where policy-C-r2 placed
from on 2026-12-03, read the same way real_place.py reads them (vision.detect_rack / detect_vial, table-board pose).
Read-only: it opens the wall camera, never the arm. Stop it before real_place.py (one process per camera).

    cd lift_and_place
    python place_guide.py            # -> http://127.0.0.1:8770 (the app's browser pane: launch.json "place-guide")

The page shows the wall frame with the target rack outline (green), the rack as found now (orange), and the vial band
(cyan: 19-23 cm out, 2-9 cm right of the base axis), plus the numbers and which way to move each.
Targets (real-ledger 2026-12-03): C-r2's places had the rack corner at 18.5-19.6 fwd / 6.4-6.9 left (12-03's tape:
19.2 / 7.0) and vials 19.0-23.7 fwd / -2.1 to -8.9 left. Past 24 cm out, or the rack nearer than ~18, the preview
refuses the scene (2026-12-07: the real elbow stops at ~81.7 deg)."""
import argparse
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "lift"))
sys.path.insert(0, os.path.join(HERE, ".."))
import vision                      # noqa: E402
from so101 import scene            # noqa: E402
from so101.lift import PAN_XY      # noqa: E402

cv2 = vision.cv2
RACK_TOP = scene.MAT_TOP + scene.RACK_H
RACK_TARGET = np.array([19.2, 7.0])        # cm fwd / left of the base axis: 12-03's tape
RACK_TOL = 0.8                             # cm: within this, the rack is "on target" (12-03's places: 18.5-19.6)
VIAL_FWD = (19.0, 23.0)                    # cm out: C-r2's 12-03 places 19.0-23.7; the preview refuses > 24
VIAL_LEFT = (-9.0, -2.0)                   # cm left (negative = right of the base axis)
STATE = {"jpg": None, "info": {}}
SCENE_CSV = os.path.join(HERE, "scenes", "collect_s3.csv")
TARGET = {"scene": None, "rack": RACK_TARGET.copy(), "fwd": VIAL_FWD, "left": VIAL_LEFT, "cap": None}


def scenes():
    """collect_s3.csv's rows by id (the rack fixed at its taped spot)."""
    import csv
    with open(SCENE_CSV) as f:
        return {r["scene_id"]: r for r in csv.DictReader(f)}


def set_scene(scene_id):
    """A scene from the list: its rack corner, and its vial within 1 cm (fwd and left), cap within 20 deg. None: the
    general band."""
    if not scene_id:
        TARGET.update(scene=None, rack=RACK_TARGET.copy(), fwd=VIAL_FWD, left=VIAL_LEFT, cap=None)
        return
    r = scenes()[scene_id]
    f, l = float(r["vial_fwd_cm"]), float(r["vial_left_cm"])
    TARGET.update(scene=scene_id, rack=np.array([float(r["rack_fwd_cm"]), float(r["rack_left_cm"])]),
                  fwd=(f - 1, f + 1), left=(l - 1, l + 1), cap=float(r["cap_deg"]))


def cm(xy):
    return 100 * (np.asarray(xy)[:2] - PAN_XY)


def world(fwd_left_cm, z):
    return np.r_[np.asarray(fwd_left_cm) / 100 + PAN_XY, z]


def square(corner_cm, yaw, z):
    """The rack's 12 cm top square from its near-right corner (cm) and yaw, as world points."""
    c, s = np.cos(yaw), np.sin(yaw)
    pts = [[0, 0], [0.12, 0], [0.12, 0.12], [0, 0.12]]
    return [world(np.asarray(corner_cm) + 100 * np.array([c * x - s * y, s * x + c * y]), z) for x, y in pts]


def poly(img, cam, pts, colour, thick=2):
    px = vision.project(cam, pts).astype(np.int32)
    cv2.polylines(img, [px.reshape(-1, 1, 2)], True, colour, thick)


def advice_rack(now):
    if now is None:
        return "rack not found: is it on the mat, in view?", False
    d = TARGET["rack"] - now
    if np.abs(d).max() <= RACK_TOL:
        return "rack on target", True
    say = []
    if abs(d[0]) > RACK_TOL:
        say.append(f"{abs(d[0]):.1f} cm {'away from' if d[0] > 0 else 'toward'} the robot")
    if abs(d[1]) > RACK_TOL:
        say.append(f"{abs(d[1]):.1f} cm to the robot's {'left' if d[1] > 0 else 'right'}")
    return "move the rack " + " and ".join(say), False


def advice_vial(now, cap=None):
    if now is None:
        return "vial not found", False
    say = []
    fwd, left = TARGET["fwd"], TARGET["left"]
    if now[0] > fwd[1]:
        say.append(f"{now[0] - fwd[1]:.1f} cm toward the robot")
    elif now[0] < fwd[0]:
        say.append(f"{fwd[0] - now[0]:.1f} cm away from the robot")
    if now[1] > left[1]:
        say.append(f"{now[1] - left[1]:.1f} cm to the robot's right")
    elif now[1] < left[0]:
        say.append(f"{left[0] - now[1]:.1f} cm to the robot's left")
    turn = "" if TARGET["cap"] is None or cap is None else         f"; turn the cap {abs(d):.0f} deg {'left' if d > 0 else 'right'}" if abs(d := (TARGET["cap"] - cap + 180) % 360 - 180) > 20 else ""
    ok = not say and not turn
    return ("vial in place" if ok else ("move the vial " + " and ".join(say) if say else "vial in place") + turn), ok


def step(img, cam0):
    """Draw the guide on a wall frame: returns the drawn frame (also kept in STATE, with the advice in STATE["info"])."""
    cam = vision.table_pose(img, cam0) or cam0
    out = img.copy()
    vision.draw_mat(out, cam)
    # targets: the rack outline (green) and the vial band (cyan, at the lying vial's axis height)
    poly(out, cam, square(TARGET["rack"], np.radians(1.0), RACK_TOP), (0, 220, 0), 2)
    fwd, left = TARGET["fwd"], TARGET["left"]
    band = [world([f, l], vision.LYING_Z) for f, l in ((fwd[0], left[0]), (fwd[1], left[0]),
                                                       (fwd[1], left[1]), (fwd[0], left[1]))]
    poly(out, cam, band, (255, 255, 0), 2)
    rack = vision.detect_rack(img, cam)
    rack_now = rack_yaw = None
    if rack is not None:
        rack_now, rack_yaw = cm(rack[0]), rack[1]
        poly(out, cam, square(rack_now, rack_yaw, RACK_TOP), (0, 140, 255), 2)
    found = vision.detect_vial(img, cam)
    vial_now = cap_deg = None
    if found is not None:
        pos, axis = found[0], found[1]
        vial_now, cap_deg = cm(pos), np.degrees(np.arctan2(axis[1], axis[0]))
        ends = vision.project(cam, [pos, pos + 0.04 * axis]).astype(int)
        cv2.circle(out, tuple(ends[0]), 6, (255, 0, 255), 2)
        cv2.arrowedLine(out, tuple(ends[0]), tuple(ends[1]), (255, 0, 255), 2)
    rack_say, rack_ok = advice_rack(rack_now)
    vial_say, vial_ok = advice_vial(vial_now, cap_deg)
    STATE["jpg"] = cv2.imencode(".jpg", out)[1].tobytes()
    STATE["info"] = {
        "rack": None if rack_now is None else f"{rack_now[0]:.1f} fwd, {rack_now[1]:.1f} left, turned "
                                              f"{np.degrees(rack_yaw):.0f} deg",
        "rack_target": f"{TARGET['rack'][0]:.1f} fwd, {TARGET['rack'][1]:.1f} left" + ("" if TARGET["scene"] else " (12-03's tape)"),
        "scene": TARGET["scene"] or "",
        "rack_say": rack_say, "rack_ok": rack_ok,
        "vial": None if vial_now is None else f"{vial_now[0]:.1f} fwd, {vial_now[1]:.1f} left, cap {cap_deg:.0f} deg",
        "vial_target": (f"{np.mean(TARGET['fwd']):.1f} fwd, {np.mean(TARGET['left']):.1f} left, cap {TARGET['cap']:.0f} deg (+-1 cm)"
                        if TARGET["scene"] else f"{VIAL_FWD[0]:.0f}-{VIAL_FWD[1]:.0f} fwd, {VIAL_LEFT[0]:.0f} to {VIAL_LEFT[1]:.0f} left"),
        "vial_say": vial_say, "vial_ok": vial_ok,
        "board": cam.get("table", "table board not seen: camera.json's pose"), "t": time.strftime("%H:%M:%S")}
    return out


PAGE = """<!doctype html><meta charset=utf-8><title>Placement guide</title>
<style>body{font:15px system-ui;margin:12px;background:#111;color:#eee}img{max-width:100%;border:1px solid #444}
.row{display:flex;gap:16px;flex-wrap:wrap}.box{padding:10px 14px;border-radius:8px;background:#222;min-width:260px}
.ok{color:#5d5}.bad{color:#fa4}b{font-size:18px}small{color:#999}</style>
<h2>Placement guide <small>(green = rack target, orange = rack now, cyan = vial band, magenta = vial + cap)</small></h2>
<p>Scene: <select id=sc onchange="fetch('/set?scene='+this.value)"><option value="">any (general band)</option>SCENE_OPTIONS</select></p>
<div class=row><img id=v src="/frame.jpg"><div>
<div class=box><div>Rack now: <b id=rack>-</b></div><div><small>target <span id=rt></span></small></div>
<div id=rs></div></div><br><div class=box><div>Vial now: <b id=vial>-</b></div>
<div><small>band <span id=vt></span></small></div><div id=vs></div></div><br><div id=go class=box></div>
<p><small id=meta></small></p></div></div>
<script>const $=i=>document.getElementById(i);
async function tick(){try{const j=await (await fetch('/info.json')).json();
$('rack').textContent=j.rack||'not found';$('rt').textContent=j.rack_target;$('rs').textContent=j.rack_say;
$('rs').className=j.rack_ok?'ok':'bad';$('vial').textContent=j.vial||'not found';$('vt').textContent=j.vial_target;
$('vs').textContent=j.vial_say;$('vs').className=j.vial_ok?'ok':'bad';
$('go').innerHTML=(j.rack_ok&&j.vial_ok)?'<b class=ok>Ready: both on target</b>':'<b class=bad>Not ready yet</b>';
$('meta').textContent=j.board+' . '+j.t;$('v').src='/frame.jpg?'+Date.now()}catch(e){}setTimeout(tick,400)}tick()</script>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/frame.jpg" and STATE["jpg"]:
            body, kind = STATE["jpg"], "image/jpeg"
        elif path == "/info.json":
            body, kind = json.dumps(STATE["info"]).encode(), "application/json"
        elif path == "/set":
            from urllib.parse import parse_qs, urlparse
            set_scene(parse_qs(urlparse(self.path).query).get("scene", [""])[0])
            body, kind = b"ok", "text/plain"
        elif path == "/":
            opts = "".join(f"<option{' selected' if k == TARGET['scene'] else ''}>{k}</option>" for k in scenes())
            body, kind = PAGE.replace("SCENE_OPTIONS", opts).encode(), "text/html"
        else:
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", type=int, default=0, help="wall camera index (Windows lab laptop: 0)")
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--scene", help="a collect_s3.csv scene id to place (e.g. c3-07); the page can change it")
    args = parser.parse_args()
    set_scene(args.scene)
    cap, cam0 = vision.open_camera(args.camera), vision.load_camera()

    def loop():
        while True:
            try:
                step(vision.grab(cap), cam0)
            except Exception as err:          # keep serving; show the problem on the page
                STATE["info"] = {**STATE["info"], "board": f"error: {err}"}
            time.sleep(0.2)

    threading.Thread(target=loop, daemon=True).start()
    print(f"placement guide: http://127.0.0.1:{args.port}  (Ctrl+C to stop; stop it before real_place.py)")
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
