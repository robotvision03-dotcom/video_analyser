#!/usr/bin/env python3
"""Raspberry Pi NVR web dashboard with motion-zone polygon editor."""

from __future__ import annotations

import cv2
import hmac
import json
import shutil
import subprocess
import threading
import time

from pathlib import Path
from urllib.parse import quote, urlsplit, urlunsplit

from flask import (
    Flask,
    Response,
    abort,
    jsonify,
    request,
    send_from_directory,
    render_template_string,
)

from events import check_power_loss_on_startup, summarize_events, write_heartbeat
from motion_detect import ZONES_PATH, load_zones, save_zones

CONFIG = Path("/etc/nvr/camera.env")
WEB_CONFIG = Path("/etc/nvr/web.env")
RECORDINGS = Path("/mnt/nvr/recordings")
STATUS = Path("/tmp/nvr-camera-status.json")

HOST = "0.0.0.0"
PORT = 8080

PREVIEW_FPS = 12
JPEG_QUALITY = 70

app = Flask(__name__)

frame_condition = threading.Condition()
latest_frame = None
latest_frame_id = 0
latest_size = (0, 0)


def read_env(path):
    values = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip()
    return values


def camera_url():
    config = read_env(CONFIG)
    parsed = urlsplit(config["CAMERA_RTSP"])
    parsed = parsed._replace(path="/Streaming/Channels/102")
    host = parsed.hostname
    if not host:
        raise ValueError("Invalid camera address")
    if ":" in host:
        host = f"[{host}]"
    if parsed.port:
        host += f":{parsed.port}"
    username = quote(config["CAMERA_USER"], safe="")
    password = quote(config["CAMERA_PASSWORD"], safe="")
    return urlunsplit(
        (
            parsed.scheme,
            f"{username}:{password}@{host}",
            parsed.path,
            parsed.query,
            parsed.fragment,
        )
    )


def camera_worker():
    global latest_frame, latest_frame_id, latest_size

    while True:
        cap = None
        try:
            print("Opening camera substream...")
            cap = cv2.VideoCapture(camera_url(), cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not cap.isOpened():
                print("Camera unavailable. Retrying in 3 seconds.")
                time.sleep(3)
                continue

            print("Camera substream connected.")
            next_encode = 0
            frame_interval = 1.0 / PREVIEW_FPS

            while True:
                success, frame = cap.read()
                if not success:
                    print("Camera frame lost. Reconnecting.")
                    break

                now = time.monotonic()
                if now < next_encode:
                    continue

                success, encoded = cv2.imencode(
                    ".jpg",
                    frame,
                    [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
                )
                next_encode = now + frame_interval

                if success:
                    with frame_condition:
                        latest_frame = encoded.tobytes()
                        latest_frame_id += 1
                        latest_size = (frame.shape[1], frame.shape[0])
                        frame_condition.notify_all()

        except Exception as error:
            print(f"Camera worker error: {type(error).__name__}")
        finally:
            if cap is not None:
                cap.release()
            with frame_condition:
                latest_frame = None
                latest_frame_id += 1
                frame_condition.notify_all()

        print("Reconnecting in 3 seconds.")
        time.sleep(3)


def load_web_credentials():
    config = read_env(WEB_CONFIG)
    username = config.get("WEB_USER")
    password = config.get("WEB_PASSWORD")
    if not username or not password:
        raise ValueError("Dashboard credentials are missing")
    return username, password


@app.before_request
def require_login():
    expected_user, expected_password = load_web_credentials()
    auth = request.authorization
    valid = (
        auth is not None
        and hmac.compare_digest(auth.username or "", expected_user)
        and hmac.compare_digest(auth.password or "", expected_password)
    )
    if not valid:
        return Response(
            "Login required",
            401,
            {"WWW-Authenticate": 'Basic realm="Raspberry Pi NVR"'},
        )


PAGE = r"""
<!DOCTYPE html>
<html>
<head>
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Raspberry Pi NVR</title>
<style>
body { margin:0; padding:20px; background:#111827; color:#f9fafb; font-family:Arial,sans-serif; }
.container { max-width:1400px; margin:auto; }
h1 { margin-bottom:5px; }
h2 { margin-top:0; }
.subtitle, small { color:#9ca3af; }
.cards { display:grid; grid-template-columns:repeat(auto-fit,minmax(140px,1fr)); gap:12px; margin:20px 0; }
.card { background:#1f2937; padding:16px; border-radius:8px; }
.value { font-size:22px; font-weight:bold; }
.green { color:#4ade80; } .red { color:#f87171; } .amber { color:#fbbf24; }
a { color:#60a5fa; }
table { width:100%; border-collapse:collapse; }
td, th { padding:10px 8px; border-bottom:1px solid #374151; text-align:left; vertical-align:top; }
.stage-wrap { position:relative; display:inline-block; width:100%; max-width:100%; }
.stage-wrap img, .stage-wrap canvas { display:block; width:100%; max-width:100%; border-radius:8px; }
#zoneCanvas { position:absolute; left:0; top:0; width:100%; height:100%; cursor:crosshair; }
.toolbar { display:flex; flex-wrap:wrap; gap:8px; margin:12px 0; align-items:center; }
button, select {
  background:#1f2937; color:#f9fafb; border:1px solid #4b5563;
  border-radius:6px; padding:8px 12px; cursor:pointer;
}
button.primary { background:#2563eb; border-color:#1d4ed8; }
button.danger { background:#b91c1c; border-color:#991b1b; }
.hint { background:#1f2937; padding:12px; border-radius:8px; margin:10px 0; }
.main-grid {
  display:grid;
  grid-template-columns: minmax(0, 1.6fr) minmax(280px, 0.9fr);
  gap:18px;
  align-items:start;
}
.panel {
  background:#0b1220;
  border:1px solid #1f2937;
  border-radius:10px;
  padding:14px;
}
.events-panel { position:sticky; top:12px; max-height:calc(100vh - 40px); overflow:auto; }
.events-panel table { font-size:13px; }
.events-panel td:nth-child(1) { white-space:nowrap; color:#9ca3af; width:34%; }
.events-panel td:nth-child(2) { width:22%; }
@media (max-width: 980px) {
  .main-grid { grid-template-columns: 1fr; }
  .events-panel { position:static; max-height:none; }
}
</style>
</head>
<body>
<div class="container">
  <h1>Raspberry Pi NVR</h1>
  <div class="subtitle">4K motion-zone recorder</div>

  <div class="cards">
    <div class="card"><small>Service</small><div id="svc" class="value">{{ status }}</div></div>
    <div class="card"><small>Recorder state</small><div id="recState" class="value amber">...</div></div>
    <div class="card"><small>USB used</small><div class="value">{{ used }} GB</div></div>
    <div class="card"><small>USB free</small><div class="value">{{ free }} GB</div></div>
    <div class="card"><small>Files</small><div class="value">{{ count }}</div></div>
  </div>

  <div class="main-grid">
    <div class="panel">
      <h2>Live camera + motion zone</h2>
      <div class="hint">
        Draw a polygon over the area to watch (doors / driveway).
        Left-click: add corner · Drag yellow handles: adjust · Right-click or Finish: close polygon.
        Only object-like motion inside this zone starts 4K recording (sun/shadow changes are filtered).
      </div>

      <div class="toolbar">
        <label>Mode
          <select id="modeSelect">
            <option value="motion">Motion-triggered</option>
            <option value="continuous">Continuous</option>
          </select>
        </label>
        <button id="btnFinish" class="primary">Finish polygon</button>
        <button id="btnUndo">Undo point</button>
        <button id="btnClear" class="danger">Clear zone</button>
        <button id="btnSave" class="primary">Save zone</button>
        <span id="zoneMsg" class="subtitle"></span>
      </div>

      <div class="stage-wrap" id="stage">
        <img id="live" class="video" src="/live.mjpg" alt="Camera live stream">
        <canvas id="zoneCanvas"></canvas>
      </div>
      <p><small>Live preview uses substream. Recordings use 4K main stream (HEVC copy).</small></p>
    </div>

    <div class="panel events-panel">
      <h2>Event status</h2>
      <div class="hint">Important system events only (power cut / restore).</div>
      <table>
        <tr><th>When</th><th>Type</th><th>Details</th></tr>
        <tbody id="eventsBody">
          <tr><td colspan="3" class="subtitle">Loading events…</td></tr>
        </tbody>
      </table>
    </div>
  </div>

  <h2 style="margin-top:22px;">Recordings</h2>
  <table>
    <tr><th>Filename</th><th>Size</th><th>Download</th></tr>
    {% for file in files %}
    <tr>
      <td>{{ file.name }}</td>
      <td>{{ file.size }}</td>
      <td><a href="/download/{{ file.name }}">Download</a></td>
    </tr>
    {% endfor %}
  </table>
</div>

<script>
const canvas = document.getElementById('zoneCanvas');
const ctx = canvas.getContext('2d');
const img = document.getElementById('live');
const stage = document.getElementById('stage');
const msg = document.getElementById('zoneMsg');
const modeSelect = document.getElementById('modeSelect');

let points = [];      // normalized 0..1
let draft = [];
let dragIndex = -1;
let mode = 'motion';
let stopIdle = 8;

function syncCanvasSize() {
  const w = img.clientWidth || 800;
  const h = img.clientHeight || 450;
  canvas.width = w;
  canvas.height = h;
  canvas.style.width = w + 'px';
  canvas.style.height = h + 'px';
  draw();
}

function toNorm(evt) {
  const rect = canvas.getBoundingClientRect();
  return [
    Math.min(1, Math.max(0, (evt.clientX - rect.left) / rect.width)),
    Math.min(1, Math.max(0, (evt.clientY - rect.top) / rect.height))
  ];
}

function toPx(p) {
  return [p[0] * canvas.width, p[1] * canvas.height];
}

function nearHandle(n, list, radius=12) {
  for (let i = 0; i < list.length; i++) {
    const [x,y] = toPx(list[i]);
    const [nx,ny] = toPx(n);
    if (Math.hypot(x-nx, y-ny) <= radius) return i;
  }
  return -1;
}

function drawPoly(list, closed, stroke, fill) {
  if (list.length === 0) return;
  ctx.beginPath();
  const first = toPx(list[0]);
  ctx.moveTo(first[0], first[1]);
  for (let i = 1; i < list.length; i++) {
    const p = toPx(list[i]);
    ctx.lineTo(p[0], p[1]);
  }
  if (closed && list.length >= 3) ctx.closePath();
  if (fill) { ctx.fillStyle = fill; ctx.fill(); }
  ctx.strokeStyle = stroke;
  ctx.lineWidth = 2;
  ctx.stroke();
  for (const p of list) {
    const [x,y] = toPx(p);
    ctx.beginPath();
    ctx.arc(x, y, 6, 0, Math.PI*2);
    ctx.fillStyle = '#facc15';
    ctx.fill();
    ctx.strokeStyle = '#111827';
    ctx.stroke();
  }
}

function draw() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (points.length >= 3) drawPoly(points, true, '#ef4444', 'rgba(239,68,68,0.25)');
  if (draft.length) drawPoly(draft, false, '#38bdf8', null);
}

async function loadZones() {
  const res = await fetch('/api/zones');
  const data = await res.json();
  points = data.points || [];
  draft = [];
  mode = data.mode || 'motion';
  modeSelect.value = mode;
  stopIdle = data.stop_idle_seconds || 8;
  msg.textContent = points.length >= 3
    ? `Zone loaded (${points.length} points), mode=${mode}`
    : 'No zone yet — draw a polygon on the video';
  draw();
}

async function saveZones() {
  const payload = {
    enabled: true,
    mode: modeSelect.value,
    points: points.length >= 3 ? points : draft.length >= 3 ? draft : points,
    stop_idle_seconds: stopIdle,
    persist_frames: 3
  };
  if ((payload.points || []).length < 3 && payload.mode === 'motion') {
    msg.textContent = 'Need at least 3 points for a motion zone';
    return;
  }
  if (draft.length >= 3 && points.length < 3) {
    points = draft.slice();
    draft = [];
  }
  payload.points = points;
  const res = await fetch('/api/zones', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(payload)
  });
  const data = await res.json();
  if (!res.ok) {
    msg.textContent = data.error || 'Save failed';
    return;
  }
  points = data.points || points;
  draft = [];
  msg.textContent = 'Zone saved — recorder will apply within ~2s';
  draw();
}

canvas.addEventListener('mousedown', (evt) => {
  const n = toNorm(evt);
  if (evt.button === 2) {
    if (draft.length >= 3) { points = draft.slice(); draft = []; draw(); }
    return;
  }
  const target = points.length ? points : draft;
  const idx = nearHandle(n, target);
  if (idx >= 0) {
    dragIndex = idx;
    return;
  }
  if (points.length >= 3) {
    // restart draft when editing existing finished zone by adding new first point
    // only allow dragging handles unless user cleared
    msg.textContent = 'Drag handles to adjust, or Clear zone to redraw';
    return;
  }
  draft.push(n);
  draw();
});

canvas.addEventListener('mousemove', (evt) => {
  if (dragIndex < 0) return;
  const n = toNorm(evt);
  const target = points.length ? points : draft;
  target[dragIndex] = n;
  draw();
});

window.addEventListener('mouseup', () => { dragIndex = -1; });
canvas.addEventListener('contextmenu', (e) => e.preventDefault());

document.getElementById('btnFinish').onclick = () => {
  if (draft.length >= 3) { points = draft.slice(); draft = []; draw(); msg.textContent = 'Polygon closed — click Save zone'; }
  else msg.textContent = 'Need at least 3 points';
};
document.getElementById('btnUndo').onclick = () => {
  if (draft.length) draft.pop();
  else if (points.length) points.pop();
  draw();
};
document.getElementById('btnClear').onclick = () => { points = []; draft = []; draw(); msg.textContent = 'Zone cleared (save to apply)'; };
document.getElementById('btnSave').onclick = saveZones;
modeSelect.onchange = () => { mode = modeSelect.value; };

img.addEventListener('load', syncCanvasSize);
window.addEventListener('resize', syncCanvasSize);
setInterval(syncCanvasSize, 2000);

async function refreshStatus() {
  try {
    const res = await fetch('/api/status');
    const data = await res.json();
    const el = document.getElementById('recState');
    const st = data.status || 'unknown';
    el.textContent = st + (data.mode ? ` (${data.mode})` : '');
    el.className = 'value ' + (st === 'RECORDING' ? 'green' : (st === 'WATCHING' ? 'amber' : 'red'));
  } catch (e) {}
}

async function refreshEvents() {
  try {
    const res = await fetch('/api/events');
    const data = await res.json();
    const body = document.getElementById('eventsBody');
    const events = data.events || [];
    if (!events.length) {
      body.innerHTML = '<tr><td colspan="3" class="subtitle">No events yet</td></tr>';
      return;
    }
    body.innerHTML = events.map(ev => {
      const when = ev.type === 'POWER_OFF'
        ? `${ev.start_local} → ${ev.end_local}`
        : (ev.start_local || ev.created_local || '');
      const cls = ev.type === 'POWER_OFF' ? 'red' : (ev.type.includes('RECORDING') ? 'green' : '');
      return `<tr>
        <td>${when}</td>
        <td class="${cls}"><b>${ev.type}</b></td>
        <td>${ev.message || ''}</td>
      </tr>`;
    }).join('');
  } catch (e) {
    document.getElementById('eventsBody').innerHTML =
      '<tr><td colspan="3" class="subtitle">Could not load events</td></tr>';
  }
}
setInterval(refreshStatus, 2000);
setInterval(refreshEvents, 5000);
refreshStatus();
refreshEvents();
loadZones();
syncCanvasSize();
</script>
</body>
</html>
"""


@app.route("/")
def index():
    usage = shutil.disk_usage(RECORDINGS)
    used = usage.used / (1024 ** 3)
    free = usage.free / (1024 ** 3)

    files = sorted(
        [
            p
            for p in RECORDINGS.iterdir()
            if p.is_file() and p.suffix.lower() == ".mkv"
        ],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    file_data = [
        {"name": path.name, "size": f"{path.stat().st_size / (1024 ** 2):.1f} MB"}
        for path in files[:100]
    ]

    try:
        result = subprocess.run(
            ["systemctl", "is-active", "nvr-recorder"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        status = result.stdout.strip()
    except Exception:
        status = "unknown"

    status_class = "green" if status == "active" else "red"
    return render_template_string(
        PAGE,
        used=f"{used:.2f}",
        free=f"{free:.1f}",
        count=len(files),
        files=file_data,
        status=status,
        status_class=status_class,
    )


@app.route("/live.mjpg")
def live():
    def generate():
        last_frame_id = -1
        while True:
            with frame_condition:
                frame_condition.wait_for(
                    lambda: latest_frame_id != last_frame_id,
                    timeout=5,
                )
                frame = latest_frame
                frame_id = latest_frame_id
            if frame is None or frame_id == last_frame_id:
                continue
            last_frame_id = frame_id
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Cache-Control: no-cache\r\n\r\n"
                + frame
                + b"\r\n"
            )

    return Response(
        generate(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.route("/api/zones", methods=["GET", "POST"])
def api_zones():
    if request.method == "GET":
        return jsonify(load_zones(ZONES_PATH))

    data = request.get_json(silent=True) or {}
    current = load_zones(ZONES_PATH)
    current.update(
        {
            "enabled": bool(data.get("enabled", True)),
            "mode": "continuous" if data.get("mode") == "continuous" else "motion",
            "points": data.get("points") or [],
            "stop_idle_seconds": float(
                data.get("stop_idle_seconds", current.get("stop_idle_seconds", 8))
            ),
            "persist_frames": int(
                data.get("persist_frames", current.get("persist_frames", 3))
            ),
        }
    )
    if current["mode"] == "motion" and len(current["points"]) < 3:
        return jsonify({"error": "Motion mode needs a polygon with at least 3 points"}), 400
    try:
        save_zones(current, ZONES_PATH)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500
    return jsonify(load_zones(ZONES_PATH))


@app.route("/api/status")
def api_status():
    payload = {
        "status": "unknown",
        "message": "",
        "mode": load_zones(ZONES_PATH).get("mode", "motion"),
    }
    if STATUS.exists():
        try:
            payload.update(json.loads(STATUS.read_text(encoding="utf-8")))
        except Exception:
            pass
    with frame_condition:
        payload["preview_size"] = {"width": latest_size[0], "height": latest_size[1]}
    return jsonify(payload)


@app.route("/api/events")
def api_events():
    return jsonify({"events": summarize_events(limit=80)})


@app.route("/download/<filename>")
def download(filename):
    if Path(filename).name != filename or not filename.endswith(".mkv"):
        abort(404)
    return send_from_directory(RECORDINGS, filename, as_attachment=True)


if __name__ == "__main__":
    check_power_loss_on_startup(source="dashboard")
    write_heartbeat(source="dashboard")
    threading.Thread(target=camera_worker, daemon=True).start()
    app.run(host=HOST, port=PORT, threaded=True, use_reloader=False)
