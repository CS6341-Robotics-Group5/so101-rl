"""Browser wizard for real_place.py, for teammates who never ran it: setup checklist -> choose what to do -> run it
and answer its questions, with live cameras and joints; plus the wall camera's mat calibration. Stdlib server, one
page, no external requests (works offline).

    uv run python wizard.py            # -> http://127.0.0.1:8765 (--no-browser: don't open it; --port N)

While nothing runs, a preview thread shows both cameras (wall: the mat outline as camera.json sees it, so a moved
camera shows at once; wrist: ArUco markers outlined). One process can own a camera, so the preview lets go of both
before a run starts and takes them back after it ends. The run is real_place.py in a pseudo-terminal (its prompts
use input() and flush the keyboard with termios, which needs a terminal), with --live live/: it writes state.json,
wall.jpg, wrist.jpg and phase.txt there and the page polls them."""
import json
import re
import os
try:
    import pty                           # runs from the page need a pseudo-terminal (macOS / Linux)
except ImportError:                      # Windows: the wizard still serves the camera, rack and corner-drag steps;
    pty = None                           # start real runs from a terminal instead
import shutil
import signal
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import glob

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "lift"))
sys.path.insert(0, os.path.join(HERE, ".."))
import real      # noqa: E402
import vision    # noqa: E402
from so101 import scene   # noqa: E402
import place_guide         # noqa: E402  (the live placement guide, drawn on the idle wall preview)

LIVE = os.path.join(HERE, "live")
WRIST_SIZE = (1280, 720)                   # as real_place.WRIST_SIZE (importing real_place loads the policy stack)
RUN = {"proc": None, "fd": None, "out": "", "cmd": []}
CAL = {}                                   # the last solve (pending save)
CAMS = {"index": {"wall": 0, "wrist": 1}, "cap": {}, "status": {}, "frame": {}, "tried": {}, "opened": {}, "pause": False}
LOCK = threading.Lock()                    # held while the preview uses a camera; start() takes it to free them


def mat_corners():
    """The mat's 4 top corners (sim frame, m): far-left, far-right, near-right, near-left (as vision.draw_mat)."""
    c, h = scene.MAT_CENTER, scene.MAT_HALF
    return np.array([[c[0] + sx * h[0], c[1] + sy * h[1], scene.MAT_TOP] for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))])


def solve_mat(cam, pixels):
    """Camera pose (R, t) from the mat's 4 corners clicked in the image; intrinsics kept. Returns (cam, mean px error).
    As vision.extrinsics: planar IPPE around the centre, the solution with the camera above the mat."""
    cv2, world = vision.cv2, mat_corners()
    centre = world.mean(0)
    _, rvecs, tvecs, _ = cv2.solvePnPGeneric(world - centre, np.asarray(pixels, float), cam["K"], cam["dist"],
                                             flags=cv2.SOLVEPNP_IPPE)
    for rvec, tvec in zip(rvecs, tvecs):
        rotation = cv2.Rodrigues(rvec)[0]
        translation = tvec.ravel() - rotation @ centre
        if (-rotation.T @ translation)[2] > centre[2]:
            break
    new = {k: v for k, v in cam.items() if k != "shift"}   # an offset measured against the old pose no longer applies
    new.update(R=rotation, t=translation)
    return new, float(np.linalg.norm(vision.project(new, world) - pixels, axis=1).mean())


# ---- idle camera preview -------------------------------------------------------------------------------------------

def write_jpg(name, img):
    """Atomic: the page never reads a half-written file."""
    os.makedirs(LIVE, exist_ok=True)
    if img.shape[1] > 640:
        img = vision.cv2.resize(img, (640, round(img.shape[0] * 640 / img.shape[1])))
    tmp = os.path.join(LIVE, "tmp_preview_" + name)
    vision.cv2.imwrite(tmp, img)
    os.replace(tmp, os.path.join(LIVE, name))


def annotate(name, img):
    img = img.copy()
    if name == "wall":
        try:     # place_guide's drawing: the mat, the rack target (green) and now (orange), the vial band (cyan)
            img = place_guide.step(img, vision.load_camera())
        except Exception as err:                          # keep the preview going; show why on the page
            place_guide.STATE["info"] = {"board": f"guide error: {err}"}
    else:
        from real_place import outline_markers      # cap markers + the rack marker (its looser detector)
        img = outline_markers(img)
    return img


def release_cams():
    for cap in CAMS["cap"].values():
        cap.release()
    CAMS["cap"].clear()


def preview_step(name, open_camera=vision.open_camera):
    """One frame from camera `name` (opened on first use; a failed open is retried every 5 s) -> live/<name>.jpg."""
    index, label = CAMS["index"][name], "Wall camera" if name == "wall" else "Wrist camera"
    cap = CAMS["cap"].get(name)
    if cap is not None and CAMS["opened"].get(name) != index:   # the index was changed in the form
        cap.release()
        cap = CAMS["cap"].pop(name)
        cap = None
    if cap is None:
        if time.time() - CAMS["tried"].get(name, 0) < 5:
            return
        CAMS["tried"][name] = time.time()
        try:
            # (the index is kept in CAMS, not on cap: cv2.VideoCapture takes no new attributes)
            cap = open_camera(index, *(WRIST_SIZE if name == "wrist" else (640, 480)))
            CAMS["opened"][name] = index
        except (SystemExit, Exception):
            CAMS["status"][name] = f"{label} (index {index}) not found or in use"
            return
        CAMS["cap"][name] = cap
    ok, img = cap.read()
    if not ok or img is None:
        cap.release()
        CAMS["cap"].pop(name, None)
        CAMS["status"][name] = f"{label} (index {index}) not found or in use"
        return
    CAMS["frame"][name] = (time.time(), img)
    write_jpg(f"{name}.jpg", annotate(name, img))
    CAMS["status"][name] = "ok"


def preview_loop():
    while True:
        with LOCK:
            if running() or CAMS["pause"]:
                release_cams()
            else:
                for name in ("wall", "wrist"):
                    if CAMS["index"][name] >= 0:           # -1: not used (the demo has no wrist camera)
                        preview_step(name)
        time.sleep(0.33)


# ---- the run -------------------------------------------------------------------------------------------------------

def reader(fd):
    """Copy the run's terminal output into RUN["out"] until it exits."""
    while True:
        try:
            chunk = os.read(fd, 4096)
        except OSError:
            break
        if not chunk:
            break
        RUN["out"] += chunk.decode(errors="replace").replace("\r", "")
    proc = RUN["proc"]
    RUN["out"] += f"\n[finished: exit code {proc.wait() if proc else '?'}]\n"


# what the page may pass to real_place.py: its own options only (no --policy / --live paths, no saves), plain values
RUN_FLAGS = {"--sim", "--port", "--dry-run", "--id", "--camera", "--slot", "--episodes", "--cap", "--rack-look",
             "--vial-look", "--wrist-vial", "--marker-check", "--look", "--wrist", "--teach", "--taught", "--tip-dz",
             "--vial-shift", "--gripper-check", "--intrinsics", "--vial-id", "--retry", "--policy", "--session",
             "--stop-after", "--check-dz-offset"}
# flags whose value names a file: only these shapes (a policy folder here, a lens file in lift/)
FILE_ARG = {"--policy": re.compile(r"^policy-[\w-]+$"), "--intrinsics": re.compile(r"^[\w-]+\.json$")}
SAFE_ARG = re.compile(r"^[\w./:+-]+$")


def start(args):
    if running():
        return "a run is already going"
    if pty is None:
        return "runs can't start from the page on Windows: run real_place.py in a terminal (close the wizard first)"
    with LOCK:                                 # let go of the cameras before the run opens them
        CAMS["pause"] = True
        release_cams()
    time.sleep(0.5)                              # macOS takes a moment to hand a camera over
    os.makedirs(LIVE, exist_ok=True)
    for name in ("state.json", "phase.txt", "wall.jpg", "wrist.jpg", "preview.jpg"):   # nothing stale from the preview / last run
        if os.path.exists(os.path.join(LIVE, name)):
            os.remove(os.path.join(LIVE, name))
    cmd = [sys.executable, "-u", "real_place.py", *args, "--live", LIVE]
    master, slave = pty.openpty()
    RUN.update(proc=subprocess.Popen(cmd, cwd=HERE, stdin=slave, stdout=slave, stderr=slave, close_fds=True),
               fd=master, cmd=cmd, out=f"$ {' '.join(cmd)}\n")
    os.close(slave)
    CAMS["pause"] = False                        # the preview stays off while running() is true
    threading.Thread(target=reader, args=(master,), daemon=True).start()
    return "started"


def running():
    return RUN["proc"] is not None and RUN["proc"].poll() is None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):           # quiet: the page polls several times a second
        pass

    def send(self, body, kind="application/json", code=200):
        if isinstance(body, (dict, list)):
            body = json.dumps(body)
        if isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def trusted(self, post=False):
        """Only the wizard's own page may drive the arm: the Host must be this server (a rebound DNS name fails), and a
        POST must carry X-Wizard, a custom header that another site's page can't send without a CORS preflight, which
        this server never answers (2026-11-22 security review)."""
        port = self.server.server_address[1]
        ok = self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")
        if ok and post:
            ok = self.headers.get("X-Wizard") == "1"
        if not ok:
            self.send({"error": "forbidden"}, code=403)
        return ok

    def do_GET(self):
        if not self.trusted():
            return
        path, _, query = self.path.partition("?")
        if path == "/":
            return self.send(PAGE, "text/html; charset=utf-8")
        if path.startswith("/live/"):
            name = os.path.basename(path)
            file = os.path.join(LIVE, name)
            if not os.path.exists(file):
                return self.send(b"", "text/plain", 404)
            with open(file, "rb") as f:
                return self.send(f.read(), "image/jpeg" if name.endswith(".jpg") else "text/plain")
        if path == "/api/output":
            since = int(dict(p.split("=") for p in query.split("&") if "=" in p).get("since", 0))
            busy = "the run is using it" if running() else None
            cams = {n: busy or CAMS["status"].get(n, "starting...") for n in ("wall", "wrist")}
            return self.send({"text": RUN["out"][since:], "next": len(RUN["out"]), "running": running(), "cams": cams,
                              "guide": None if running() else place_guide.STATE["info"]})
        if path == "/api/ports":
            return self.send(sorted(glob.glob("/dev/tty.usbmodem*")))
        self.send({"error": "not found"}, code=404)

    def do_POST(self):
        if not self.trusted(post=True):
            return
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or "{}")
        path = self.path
        if path == "/api/run":
            args = [str(a) for a in body["args"]]
            bad = [a for a in args if (a.startswith("--") and a not in RUN_FLAGS) or not SAFE_ARG.match(a)]
            bad += [f"{a} {b}" for a, b in zip(args, args[1:]) if a in FILE_ARG and not FILE_ARG[a].match(b)]
            if bad:
                return self.send({"msg": f"not allowed: {' '.join(bad)}"})
            return self.send({"msg": start(args)})
        if path == "/api/stop":
            if running():
                RUN["proc"].send_signal(signal.SIGINT)
            return self.send({"msg": "Ctrl-C sent"})
        if path == "/api/input":
            if not running():
                return self.send({"msg": "no run"})
            os.write(RUN["fd"], (body.get("text", "") + "\n").encode())
            return self.send({"msg": "sent"})
        if path == "/api/cams":
            for name in ("wall", "wrist"):
                if str(body.get(name, "")).lstrip("-").isdigit():
                    CAMS["index"][name] = int(body[name])
                    CAMS["tried"][name] = 0
            return self.send({"msg": "ok"})
        if path == "/api/cal/grab":
            if running():
                return self.send({"error": "a run is using the cameras: stop it first"})
            stamp, img = CAMS["frame"].get("wall", (0, None))
            if img is None or time.time() - stamp > 3:
                return self.send({"error": CAMS["status"].get("wall", "the wall camera preview isn't running yet")})
            vision.cv2.imwrite(os.path.join(LIVE, "cal.jpg"), img)
            cam = vision.load_camera()
            CAL.clear()
            return self.send({"w": img.shape[1], "h": img.shape[0],
                              "corners": vision.project(cam, mat_corners()).round(1).tolist()})
        if path == "/api/cal/solve":
            new, err = solve_mat(vision.load_camera(), np.array(body["corners"], float))
            CAL["cam"] = new
            pos = -new["R"].T @ new["t"]
            return self.send({"err": round(err, 2), "corners": vision.project(new, mat_corners()).round(1).tolist(),
                              "camera_cm": (100 * pos).round(1).tolist()})
        if path == "/api/cal/save":
            if "cam" not in CAL:
                return self.send({"error": "press Solve first"})
            shutil.copy(vision.CAMERA_JSON, vision.CAMERA_JSON + ".bak")
            vision.save_camera(CAL.pop("cam"))
            return self.send({"msg": "Saved. The old calibration is kept as camera.json.bak."})
        self.send({"error": "not found"}, code=404)


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>SO-101 Place</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--bg:#f4f3ef;--panel:#ffffff;--sunk:#ecebe6;--fg:#1c1e21;--mute:#636871;--line:#dcd9d0;--accent:#2f6fde;--accent-fg:#fff;
 --ok:#2e7d4f;--warn:#a86b00;--bad:#c23b32;--con:#16181c;--conf:#d5dbe1;--ask:#fff6db;--askline:#e8c35a;--shadow:0 1px 2px rgba(0,0,0,.06)}
@media (prefers-color-scheme:dark){:root{--bg:#121316;--panel:#1b1d21;--sunk:#24272c;--fg:#e9e7e2;--mute:#9aa0a8;--line:#2f3238;
 --accent:#6b9cff;--accent-fg:#0d1117;--ok:#5cc08a;--warn:#e3a640;--bad:#ef6a60;--con:#0b0c0e;--conf:#cfd6dd;--ask:#2a2412;--askline:#8a6d1f;--shadow:none;color-scheme:dark}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
header{display:flex;flex-wrap:wrap;gap:12px 24px;align-items:center;padding:14px max(16px,3vw);border-bottom:1px solid var(--line);background:var(--panel)}
header h1{font-size:17px;margin:0;white-space:nowrap}header h1 span{color:var(--mute);font-weight:400}
.steps{display:flex;gap:6px;flex-wrap:wrap}
.steps button{display:flex;gap:8px;align-items:center;border:0;background:none;color:var(--mute);font:inherit;padding:6px 10px;border-radius:8px;cursor:pointer}
.steps button b{display:inline grid;place-items:center;width:24px;height:24px;border-radius:50%;background:var(--sunk);color:var(--mute);font-size:13px}
.steps button.on{color:var(--fg);background:var(--sunk)}.steps button.on b{background:var(--accent);color:var(--accent-fg)}
.pill{margin-left:auto;padding:3px 12px;border-radius:99px;font-size:13px;background:var(--sunk);color:var(--mute)}
.pill.run{background:var(--ok);color:#fff}
main{max-width:1280px;margin:0 auto;padding:20px max(16px,3vw) 48px;display:grid;gap:16px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:18px 20px;box-shadow:var(--shadow);min-width:0}
h2{font-size:19px;margin:0 0 4px;text-wrap:balance}h3{font-size:12px;text-transform:uppercase;letter-spacing:.07em;color:var(--mute);margin:0 0 10px}
.lead{color:var(--mute);margin:0 0 14px;max-width:70ch}
.check{list-style:none;padding:0;margin:0;display:grid;gap:4px}
.check label{display:flex;gap:12px;align-items:flex-start;padding:9px 10px;border-radius:8px;cursor:pointer}
.check label:hover{background:var(--sunk)}.check input{margin-top:4px;width:18px;height:18px;accent-color:var(--accent);flex:none}
.check small{display:block;color:var(--mute)}
.choices{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px}
.choice{text-align:left;font:inherit;color:inherit;background:var(--panel);border:1.5px solid var(--line);border-radius:12px;padding:14px 16px;cursor:pointer;display:grid;gap:4px}
.choice:hover{border-color:var(--accent)}.choice.on{border-color:var(--accent);box-shadow:0 0 0 3px color-mix(in srgb,var(--accent) 22%,transparent)}
.choice strong{font-size:15.5px}.choice span{color:var(--mute);font-size:13.5px}.tag{justify-self:start;font-size:11px;font-weight:600;letter-spacing:.05em;text-transform:uppercase;color:var(--ok)}
.field{display:grid;grid-template-columns:minmax(180px,1fr) minmax(140px,220px);gap:4px 16px;align-items:center;padding:8px 0;border-top:1px solid var(--line)}
.field:first-child{border-top:0}.field small{grid-column:1;color:var(--mute);font-size:13px}.field>label{font-weight:500}
.field input[type=text],.field input[type=number],.field select{grid-row:1/3;grid-column:2;width:100%;padding:7px 9px;font:inherit;background:var(--bg);color:var(--fg);border:1px solid var(--line);border-radius:7px}
.field input[type=checkbox]{grid-row:1/3;grid-column:2;justify-self:start;width:20px;height:20px;accent-color:var(--accent)}
details summary{cursor:pointer;color:var(--mute);font-weight:600;padding:6px 0}
pre{margin:0;white-space:pre-wrap;word-break:break-word;font:13px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace}
.cmd{display:flex;gap:10px;align-items:flex-start;background:var(--con);color:var(--conf);padding:12px 14px;border-radius:9px}.cmd pre{flex:1;min-width:0}
button.b{font:inherit;padding:8px 16px;border-radius:8px;border:1px solid var(--line);background:var(--panel);color:var(--fg);cursor:pointer}
button.b:hover{border-color:var(--mute)}button.primary{background:var(--accent);border-color:var(--accent);color:var(--accent-fg);font-weight:600}
button.danger{background:var(--bad);border-color:var(--bad);color:#fff;font-weight:600}button.small{padding:4px 10px;font-size:13px}
button:disabled{opacity:.45;cursor:default}
.row{display:flex;gap:10px;flex-wrap:wrap;align-items:center}
.banner{display:flex;gap:16px;align-items:center;flex-wrap:wrap}.banner .what{font-size:13px;color:var(--mute)}
.banner .phase{font-size:22px;font-weight:600;text-wrap:balance}.banner .grow{flex:1;min-width:220px}
.ask{background:var(--ask);border:1px solid var(--askline);border-radius:12px;padding:16px 18px}
.ask .q{font-size:20px;font-weight:600;margin:2px 0 12px;white-space:pre-wrap;text-wrap:balance}.ask.idle{background:var(--sunk);border-color:var(--line)}.ask.idle .q{font-size:16px;font-weight:400;color:var(--mute)}
.ask .row button{min-width:64px}
.cams{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px}
.cam figure{margin:0}.cam .frame{position:relative;aspect-ratio:4/3;background:var(--sunk);border-radius:9px;overflow:hidden;display:grid;place-items:center}
.cam .frame.wide{aspect-ratio:16/9}.cam img{width:100%;height:100%;object-fit:contain;display:block}
.cam .ph{position:absolute;inset:0;display:grid;place-items:center;text-align:center;padding:16px;color:var(--mute)}
.cam figcaption{font-size:13px;color:var(--mute);margin-top:6px}.cam figcaption b{color:var(--fg);font-weight:600}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:14px}
td,th{padding:5px 8px;border-bottom:1px solid var(--line);text-align:right}th{color:var(--mute);font-weight:500;font-size:13px}th:first-child,td:first-child{text-align:left}
.two{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:16px}
.console{background:var(--con);color:var(--conf);padding:12px;border-radius:9px;height:320px;overflow:auto;margin-top:8px}
.note{color:var(--mute);font-size:13.5px}.ok{color:var(--ok)}.bad{color:var(--bad)}
#calwrap{max-width:100%}#calsvg{display:block;width:100%;height:auto;touch-action:none;background:#000;border-radius:9px;cursor:crosshair;user-select:none}
[hidden]{display:none!important}
</style></head><body>
<header><h1>SO-101 Place <span>· vial into rack</span></h1>
<nav class="steps"><button data-s="1" onclick="go(1)"><b>1</b>Set up</button><button data-s="2" onclick="go(2)"><b>2</b>Choose</button><button data-s="3" onclick="go(3)"><b>3</b>Run</button></nav>
<span class="pill" id="pill">idle</span></header>
<main>

<section class="card" id="s1">
<h2>Step 1 · Set up the table</h2><p class="lead">Tick each item. The camera pictures below are live, so you can check the cameras before anything moves.</p>
<ul class="check">
<li><label><input type="checkbox"><span>Arm powered and its USB cable plugged in<small>12 V supply on. The port is set in step 2 (default <code>/dev/tty.usbmodem5A7A0563651</code>; list them with <code>ls /dev/tty.usbmodem*</code>).</small></span></label></li>
<li><label><input type="checkbox"><span>Both cameras show a picture below<small>Wall camera = index 0, wrist camera = index 1. A message instead of a picture means it isn't plugged in, or another app is using it.</small></span></label></li>
<li><label><input type="checkbox"><span>The yellow outline sits on the black mat in the wall picture<small>If it doesn't, the wall camera was moved: use "Calibrate the wall camera" in step 2. Within about 5 cm is fine.</small></span></label></li>
<li><label><input type="checkbox"><span>Rack and vial placed: the guide under the wall picture says <b>Ready</b><small>Green outline = where the rack goes, orange = where it is now; lay the vial in the cyan band, cap pointing away from the robot. Keep the table board and the rack's marker uncovered.</small></span></label></li>
<li><label><input type="checkbox"><span>Nothing else on the mat, hands clear of the arm</span></label></li>
</ul>
<div class="row" style="margin-top:14px"><button class="b primary" onclick="go(2)">Next: choose what to do</button></div>
</section>

<section class="card" id="s2" hidden>
<h2>Step 2 · What do you want to do?</h2><p class="lead">Pick one. The command it runs is shown at the bottom; you can copy it to run it in a terminal instead.</p>
<div class="choices">
<button class="choice" data-a="demo" onclick="pick('demo')"><span class="tag">Recommended</span><strong>Demo (policy-C-r2)</strong><span>The arm picks up the vial and stands it in slot 0. The wall camera checks the gripper twice. One attempt per Start.</span></button>
<button class="choice" data-a="run" onclick="pick('run')"><strong>Run the policy (older setup)</strong><span>Before the gripper check: finds the vial and rack with both cameras, hand corrections.</span></button>
<button class="choice" data-a="marker" onclick="pick('marker')"><strong>Check the rack marker</strong><span>The arm looks at the rack's marker and compares it with the taught slot. Needs a teach first.</span></button>
<button class="choice" data-a="cal" onclick="pick('cal')"><strong>Calibrate the wall camera</strong><span>Drag 4 dots onto the mat's corners. Only needed if the yellow outline is off the mat.</span></button>
<button class="choice" data-a="teach" onclick="pick('teach')"><strong>Teach the slot</strong><span>Only for runs with "taught slot". The arm goes limp; you hold it on a vial in the slot.</span></button>
<button class="choice" data-a="sim" onclick="pick('sim')"><strong>Sim test (no arm)</strong><span>Runs the policy in simulation only. Safe check that everything is installed.</span></button>
</div>
<div id="runopts" style="margin-top:18px">
<h3>For this run</h3>
<div class="field"><label for="capsel">Which way does the cap point?</label><small>Seen from behind the robot. "Camera decides" works when the cap's blue shows.</small>
<select id="capsel"><option value="">Camera decides</option><option value="0">Away from the robot (0&deg;)</option><option value="90">To the left (90&deg;)</option><option value="180">Toward the robot (180&deg;)</option><option value="-90">To the right (&minus;90&deg;)</option><option value="custom">Other angle...</option></select></div>
<div class="field" id="capcustom" hidden><label for="cap">Cap angle (deg)</label><small>0 = away from the robot, 90 = left, counter-clockwise seen from above.</small><input type="number" id="cap" value="45"></div>
<div class="field"><label for="slot">Target slot</label><small>Which hole of the rack, seen from behind the robot.</small>
<select id="slot"><option value="0">Near-right (slot 0)</option><option value="1">Far-right (slot 1)</option><option value="2">Near-left (slot 2)</option><option value="3">Far-left (slot 3, under the marker)</option></select></div>
<div class="field"><label for="episodes">Attempts</label><small>Each attempt asks you to reset the vial first.</small><input type="number" id="episodes" value="1" min="1"></div>
</div>
<div id="demoopts" style="margin-top:18px" hidden>
<h3>For this run</h3>
<div class="field"><label for="checkonly">Calibration check only</label><small>The arm stops above the vial and the rack, then holds: no grasp. Do this once per session first. Good: under 2.5 cm sideways at both.</small><input type="checkbox" id="checkonly"></div>
</div>
<details style="margin-top:12px"><summary>Advanced options</summary>
<div class="field"><label for="port">Arm USB port</label><small>The follower arm's serial port.</small><input type="text" id="port" value="/dev/tty.usbmodem5A7A0563651"></div>
<div class="field"><label for="id">Arm calibration id</label><small>lab_follower = follower 1.</small><input type="text" id="id" value="lab_follower"></div>
<div class="field"><label for="camera">Wall camera index</label><small>Usually 0.</small><input type="number" id="camera" value="0" min="0"></div>
<div class="field"><label for="wrist">Wrist camera index</label><small>Usually 1.</small><input type="number" id="wrist" value="1" min="0"></div>
<div class="field"><label for="vial_look">Vial look</label><small>Before each run the wrist camera reads the cap's markers up close (the precise vial position).</small><input type="checkbox" id="vial_look" checked></div>
<div class="field"><label for="rack_look">Rack look</label><small>The wrist camera reads the rack marker up close: the rack can be anywhere, no teach needed.</small><input type="checkbox" id="rack_look" checked></div>
<div class="field"><label for="wrist_vial">Wrist vial</label><small>The wrist camera keeps updating the vial while the arm approaches it.</small><input type="checkbox" id="wrist_vial" checked></div>
<div class="field"><label for="taught">Taught slot</label><small>Use the slot recorded by "Teach the slot" instead of the rack look (rack must not move).</small><input type="checkbox" id="taught"></div>
<div class="field"><label for="dry">Dry run</label><small>Real cameras, but the arm's moves go to a simulated arm (the real one doesn't move).</small><input type="checkbox" id="dry"></div>
<div class="field"><label for="tip_dz">Height correction (cm)</label><small>Two numbers: at the mat, at the rack. Positive = the arm goes lower. Blank = 2 &minus;1 (measured 2026-11-22).</small><input type="text" id="tip_dz" placeholder="2 -1"></div>
<div class="field"><label for="vial_shift">Grasp correction (cm)</label><small>Forward, left. Shifts where the arm grabs. Blank = &minus;2 1 (measured 2026-11-22).</small><input type="text" id="vial_shift" placeholder="-2 1"></div>
</details>
<h3 style="margin-top:16px">Command</h3>
<div class="cmd"><pre id="cmd"></pre><button class="b small" onclick="copyCmd()" id="copybtn">Copy</button></div>
<div class="row" style="margin-top:14px"><button class="b" onclick="go(1)">Back</button><button class="b primary" id="nextbtn" onclick="next3()">Next: run it</button></div>
</section>

<section class="card" id="s3" hidden>
<div class="banner"><div class="grow"><div class="what" id="what">Run the policy</div><div class="phase" id="phase">Ready. Press Start.</div><div class="note" id="stepline"></div></div>
<div class="row"><button class="b primary" id="startbtn" onclick="run()">Start</button><button class="b danger" id="stopbtn" onclick="stop()" disabled>Stop</button></div></div>
<div class="ask idle" id="ask" style="margin-top:16px"><div class="note">The program asks</div><div class="q" id="q">Nothing to answer right now.</div>
<div class="row"><button class="b primary" onclick="send('')">Enter</button><button class="b" onclick="send('y')">y (yes)</button><button class="b" onclick="send('n')">n (no)</button><button class="b" onclick="send('run')">run</button><button class="b" onclick="send('q')">q (quit)</button>
<input type="text" id="free" placeholder="or type an answer" style="flex:1;min-width:160px;padding:8px 10px;font:inherit;border-radius:8px;border:1px solid var(--line);background:var(--bg);color:var(--fg)" onkeydown="if(event.key=='Enter'){send(this.value);this.value=''}"></div></div>
</section>

<section class="card" id="cal" hidden>
<h2>Calibrate the wall camera</h2>
<p class="lead">1. Grab a picture. 2. Drag the 4 yellow dots onto the black mat's real corners (FL = far-left, FR = far-right, NR = near-right, NL = near-left; "far" = away from the robot). 3. Solve, and check the green dashed outline sits on the mat. 4. Save. The old calibration is kept as a backup; the lens settings are not touched.</p>
<div class="row"><button class="b" onclick="grab()">1 · Grab picture</button><button class="b" onclick="solve()">3 · Solve</button><button class="b primary" onclick="save()">4 · Save</button><button class="b" onclick="go(2)">Done</button><span id="calmsg" class="note"></span></div>
<div id="calwrap" style="margin-top:12px"><svg id="calsvg"></svg></div>
</section>

<section class="card cams" id="cams">
<figure class="cam"><div class="frame"><img id="wallimg" alt="wall camera" hidden><div class="ph" id="wallph">Starting the wall camera...</div></div>
<figcaption><b>Wall camera</b> · before a run: green = rack target, orange = rack now, cyan = vial band, magenta = vial · during the gripper check: green dot = tip seen, red ring = tip the servos believe</figcaption>
<div class="note" id="guide" style="margin-top:6px"></div></figure>
<figure class="cam" id="wristfig"><div class="frame wide"><img id="wristimg" alt="wrist camera" hidden><div class="ph" id="wristph">Starting the wrist camera...</div></div>
<figcaption><b>Wrist camera</b> · ArUco markers are outlined when seen (cap markers, rack marker id 1)</figcaption></figure>
</section>

<section class="card cams" id="prevcard" hidden>
<figure class="cam"><div class="frame"><img id="previmg" alt="sim preview" hidden><div class="ph" id="prevph">The sim preview shows here when a run starts.</div></div>
<figcaption><b>Sim preview</b> · this scene in simulation, from the wall camera's view, before the real arm moves. Green PLACED: press Enter in the box above to run it for real. Red FAILS: skip and move the vial / rack.</figcaption></figure>
</section>

<section class="two" id="s3b" hidden>
<div class="card"><h3>Joints</h3><table><thead><tr><th>joint</th><th>measured (deg)</th><th>commanded (deg)</th></tr></thead><tbody id="joints"><tr><td colspan="3" class="note" style="text-align:left">Shown while the policy runs.</td></tr></tbody></table>
<p class="note" id="est" style="margin:10px 0 0"></p></div>
<div class="card"><details id="condet"><summary>Program output (full log)</summary><pre class="console" id="console"></pre></details></div>
</section>
</main>
<script>
const $=id=>document.getElementById(id);const NAMES=['shoulder pan','shoulder lift','elbow','wrist flex','wrist roll','gripper'];const PAN=[%PAN%];
const TITLES={demo:'Demo (policy-C-r2)',run:'Run the policy',marker:'Check the rack marker',teach:'Teach the slot',sim:'Sim test (no arm)'};
let since=0,step=1,action='run',all='',busy=false;
function go(s){if(s==3&&action=='cal')s='cal';step=s;
 for(const id of ['s1','s2','s3','cal','s3b','prevcard'])$(id).hidden=true;
 if(s=='cal'){$('cal').hidden=false}else{$('s'+s).hidden=false;if(s==3){$('s3b').hidden=false;$('prevcard').hidden=false}}
 $('cams').hidden=(s==2||s=='cal');
 document.querySelectorAll('.steps button').forEach(b=>b.classList.toggle('on',b.dataset.s==String(s=='cal'?2:s)))}
function pick(a){action=a;document.querySelectorAll('.choice').forEach(c=>c.classList.toggle('on',c.dataset.a==a));
 $('runopts').hidden=!(a=='run'||a=='sim');$('demoopts').hidden=a!='demo';$('wristfig').hidden=a=='demo';
 post('/api/cams',{wall:v('camera'),wrist:a=='demo'?-1:v('wrist')});$('nextbtn').textContent=a=='cal'?'Next: calibrate':'Next: run it';show()}
function next3(){go(3)}
const v=id=>$(id).value.trim();
function args(){const a=[];const arm=['--port',v('port'),'--id',v('id')];
 if(action=='marker')return [...arm,'--wrist',v('wrist'),'--marker-check','--look'];
 if(action=='teach')return [...arm,'--teach'];
 if(action=='demo')return ['--port',v('port'),'--camera',v('camera'),'--wrist','-1','--gripper-check','--intrinsics','wall_720.json',
  '--vial-id','plain','--policy','policy-C-r2','--episodes','1','--check-dz-offset','0.8',  // ponytail: camera-angle height bias (12-10), drop after re-aiming the camera
  ...($('checkonly').checked?['--stop-after','1','--session','check']:['--retry','--session','demo'])];
 if(action=='cal')return [];
 if(action=='sim')a.push('--sim');else{a.push(...arm,'--camera',v('camera'),'--wrist',v('wrist'));if($('dry').checked)a.push('--dry-run')}
 a.push('--episodes',v('episodes')||'1','--slot',v('slot'));
 if(action=='run')for(const f of ['vial_look','rack_look','wrist_vial','taught'])if($(f).checked)a.push('--'+f.replace('_','-'));
 const cap=$('capsel').value=='custom'?v('cap'):$('capsel').value;if(cap!=='')a.push('--cap',cap);
 if(v('tip_dz'))a.push('--tip-dz',...v('tip_dz').split(/\s+/));if(v('vial_shift'))a.push('--vial-shift',...v('vial_shift').split(/\s+/));return a}
function show(){$('capcustom').hidden=$('capsel').value!='custom';
 $('cmd').textContent=action=='cal'?'(no command: calibration happens on this page)':'cd lift_and_place && uv run python real_place.py '+args().join(' ');
 $('what').textContent=TITLES[action]||''}
document.querySelectorAll('input,select').forEach(e=>e.addEventListener('input',show));
['camera','wrist'].forEach(id=>$(id).addEventListener('change',()=>post('/api/cams',{wall:v('camera'),wrist:v('wrist')})));
async function post(u,b={}){const r=await fetch(u,{method:'POST',headers:{'Content-Type':'application/json','X-Wizard':'1'},body:JSON.stringify(b)});return r.json()}
async function run(){$('phase').textContent='Starting...';$('previmg').hidden=true;$('prevph').hidden=false;const r=await post('/api/run',{args:args()});if(r.msg!='started')$('phase').textContent=r.msg}
function stop(){post('/api/stop');$('phase').textContent='Stopping (Ctrl-C sent): the arm holds. Answer the next question to park it.'}
function send(t){post('/api/input',{text:t})}
function copyCmd(){navigator.clipboard.writeText($('cmd').textContent).then(()=>{$('copybtn').textContent='Copied';setTimeout(()=>$('copybtn').textContent='Copy',1500)}).catch(()=>{})}
function cam(name,status){const img=$(name+'img'),ph=$(name+'ph');
 const ok=status=='ok'||status=='the run is using it';
 if(!ok){img.hidden=true;ph.hidden=false;ph.textContent=status;return}
 const n=new Image();n.onload=()=>{img.src=n.src;img.hidden=false;ph.hidden=true};
 n.onerror=()=>{img.hidden=true;ph.hidden=false;ph.textContent=status=='ok'?'Waiting for a picture...':'Waiting for the run\'s first picture...'};
 n.src='/live/'+name+'.jpg?'+Date.now()}
async function tick(){
 try{const o=await (await fetch('/api/output?since='+since)).json();since=o.next;
  if(o.text){all+=o.text;const c=$('console');c.textContent=all.slice(-200000);c.scrollTop=c.scrollHeight}
  busy=o.running;$('pill').textContent=busy?'running':'idle';$('pill').classList.toggle('run',busy);
  $('startbtn').disabled=busy;$('stopbtn').disabled=!busy;$('startbtn').textContent=all.includes('[finished')?'Run again':'Start';
  const g=o.guide;$('guide').innerHTML=!g?'':!g.rack_say?(g.board||''):`<b class="${g.rack_ok&&g.vial_ok?'ok':'bad'}">${g.rack_ok&&g.vial_ok?'Ready: both on target':'Not ready'}</b> · rack ${g.rack||'not found'}: <span class="${g.rack_ok?'ok':'bad'}">${g.rack_say}</span> · vial ${g.vial||'not found'}: <span class="${g.vial_ok?'ok':'bad'}">${g.vial_say}</span><br><small>${g.board}</small>`;
  const tail=all.slice(all.lastIndexOf('\n')+1).trim();
  $('q').textContent=busy&&tail?tail:(busy?'Nothing to answer right now: the program is working.':'Nothing to answer right now.');
  $('ask').classList.toggle('idle',!(busy&&tail));
  if(!$('cams').hidden){cam('wall',o.cams.wall);cam('wrist',o.cams.wrist)}
  if(step==3){
   const n=new Image();n.onload=()=>{$('previmg').src=n.src;$('previmg').hidden=false;$('prevph').hidden=true};n.src='/live/preview.jpg?'+Date.now();
   if(busy){const ph=await fetch('/live/phase.txt');if(ph.ok)$('phase').textContent=await ph.text()}
   else if(all){const m=all.match(/(\d+\/\d+ placed)[^\n]*\n[^]*$/);const end=all.match(/\[finished: exit code (\d+)\]\s*$/);
    if(end)$('phase').textContent=(m?m[1]+'. ':'')+(end[1]=='0'?'Finished.':'Stopped (exit code '+end[1]+'): see the full log below.')}
   const s=await fetch('/live/state.json');if(s.ok){const j=await s.json();const d=r=>(r*57.2958).toFixed(1);
    $('joints').innerHTML=NAMES.map((n,i)=>`<tr><td>${n}</td><td>${d(j.q[i])}</td><td>${d(j.target[i])}</td></tr>`).join('');
    const cm=p=>`${(100*(p[0]-PAN[0])).toFixed(1)} cm forward, ${(100*(p[1]-PAN[1])).toFixed(1)} cm left`;
    $('stepline').textContent=`policy step ${j.step} of ${j.steps}${j.real?'':' (simulation / preview)'}${j.held?' · holding the vial':''}`;
    $('est').textContent=`Vial: ${cm(j.vial)} · target slot: ${cm(j.slot_top)} (from the arm's base)`}}
 }catch(e){}
 setTimeout(tick,300)}
// calibration
// M: a margin around the picture, so a corner the camera doesn't see (the far ones) can be put where the mat's edges meet
let pts=[],W=640,H=480,M=160,drag=-1,src='',last=null;const LBL=['FL','FR','NR','NL'];
function draw(solved){if(solved!==undefined)last=solved;solved=last;const s=$('calsvg');s.setAttribute('viewBox',`${-M} ${-M} ${W+2*M} ${H+2*M}`);
 let h=`<rect x="${-M}" y="${-M}" width="${W+2*M}" height="${H+2*M}" fill="#222"/>`+(src?`<image href="${src}" x="0" y="0" width="${W}" height="${H}"/>`:'')
  +`<rect x="0" y="0" width="${W}" height="${H}" fill="none" stroke="#666"/><polygon points="${pts.map(p=>p.join(',')).join(' ')}" fill="none" stroke="#ffd400" stroke-width="2"/>`;
 if(solved)h+=`<polygon points="${solved.map(p=>p.join(',')).join(' ')}" fill="none" stroke="#00e676" stroke-width="2" stroke-dasharray="6 4"/>`;
 pts.forEach((p,i)=>h+=`<circle cx="${p[0]}" cy="${p[1]}" r="10" fill="rgba(255,212,0,.35)" stroke="#ffd400" stroke-width="2" data-i="${i}" style="cursor:grab"/><text x="${p[0]+12}" y="${p[1]-12}" fill="#ffd400" font-size="15" font-weight="600" paint-order="stroke" stroke="#000" stroke-width="3">${LBL[i]}</text>`);
 s.innerHTML=h}
function svgPt(e){const r=$('calsvg').getBoundingClientRect();return [(e.clientX-r.left)*(W+2*M)/r.width-M,(e.clientY-r.top)*(H+2*M)/r.height-M]}
// the svg holds the pointer (draw() rebuilds the dots, so a dot can't), and a press anywhere takes the nearest dot there
$('calsvg').addEventListener('pointerdown',e=>{if(!pts.length)return;const p=svgPt(e);
 drag=pts.reduce((b,q,i)=>Math.hypot(q[0]-p[0],q[1]-p[1])<Math.hypot(pts[b][0]-p[0],pts[b][1]-p[1])?i:b,0);
 $('calsvg').setPointerCapture(e.pointerId);pts[drag]=p.map(x=>Math.round(x*10)/10);draw();e.preventDefault()});
$('calsvg').addEventListener('pointermove',e=>{if(drag>=0){pts[drag]=svgPt(e).map(x=>Math.round(x*10)/10);draw()}});
$('calsvg').addEventListener('pointerup',()=>drag=-1);$('calsvg').addEventListener('pointercancel',()=>drag=-1);
async function grab(){$('calmsg').textContent='Grabbing...';const r=await post('/api/cal/grab');
 if(r.error){$('calmsg').innerHTML='<span class="bad">'+r.error+'</span>';return}W=r.w;H=r.h;pts=r.corners;src='/live/cal.jpg?'+Date.now();draw(null);$('calmsg').textContent='Drag each dot onto its mat corner (or press near a corner: the nearest dot jumps there). A corner outside the picture: put it in the grey margin where the mat\'s two edges would meet.'}
async function solve(){if(!pts.length){$('calmsg').textContent='Grab a picture first.';return}const r=await post('/api/cal/solve',{corners:pts});draw(r.corners);
 $('calmsg').innerHTML=`Mean error <b class="${r.err<3?'ok':'bad'}">${r.err} px</b> (under 3 is good) · camera at ${r.camera_cm.join(', ')} cm from the base (forward, left, up)`}
async function save(){const r=await post('/api/cal/save');$('calmsg').innerHTML=r.msg?'<span class="ok">'+r.msg+'</span>':'<span class="bad">'+r.error+'</span>'}
fetch('/api/ports').then(r=>r.json()).then(p=>{if(p.length){$('port').value=p[0];show()}}).catch(()=>{});
pick('demo');go(1);tick();
</script></body></html>"""


if __name__ == "__main__":
    port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8765
    PAGE = PAGE.replace("%PAN%", ",".join(str(float(v)) for v in real.PAN_XY))
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    if "--no-preview" not in sys.argv:
        threading.Thread(target=preview_loop, daemon=True).start()
    print(f"wizard on http://127.0.0.1:{port} (Ctrl-C quits)")
    if "--no-browser" not in sys.argv:
        webbrowser.open(f"http://127.0.0.1:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        if running():
            RUN["proc"].send_signal(signal.SIGINT)
