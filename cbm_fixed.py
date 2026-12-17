#!/usr/bin/env python3
"""
CODA AI BABY MONITOR - POSE PRIMARY + MONEV3 OPTIONAL + FALL DETECTION
- Default track-source = pose
- Pose dapat mengunci servo (LOCKED)
- Fall detection dari pose
- Servo holding saat LOCKED
- Kelas TENGKURAP dan TELENTANG diabaikan untuk tracking
- **FIX**: Setiap bounding box (pose/deteksi) mereset timer "bayi hilang" setiap frame
- **FIX BARU**: Inferensi deteksi (monev3) SELALU dijalankan setiap interval,
  terlepas dari --track-source, supaya cooldown unsafe_position bisa direset
  oleh bounding box dari model APAPUN (monev3 maupun pose), bukan cuma model
  yang dipakai untuk servo tracking.
"""

import os, csv, time, argparse, threading, sys, statistics
import numpy as np
from math import gcd
from flask import Flask, jsonify, Response, request, make_response
from flask_cors import CORS
from flask_socketio import SocketIO
import sounddevice as sd
from scipy.signal import resample_poly
import cv2

# ================== TensorFlow Lite ==================
try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    try:
        from tflite_runtime.interpreter import Interpreter
    except ImportError:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter

# ================== Visual (Hailo) ==================
VISUAL_ENABLED = False
try:
    import sys as _sys, types as _types
    if "pykms" not in _sys.modules:
        _pykms = _types.ModuleType("pykms")
        class _DummyPF: pass
        for _f in ["RGB888","BGR888","RGB565","BGR565","YUYV","YVYU","UYVY","VYUY",
                   "NV12","NV21","XRGB8888","XBGR8888","ARGB8888","ABGR8888",
                   "YUV420","YVU420","NV16","NV61"]:
            setattr(_DummyPF, _f, 0)
        _pykms.PixelFormat = _DummyPF
        _sys.modules["pykms"] = _pykms
    from picamera2 import Picamera2
    from hailo_platform import (HEF, VDevice, HailoStreamInterface, InferVStreams,
                                ConfigureParams, InputVStreamParams, OutputVStreamParams, FormatType)
    VISUAL_ENABLED = True
except ImportError as e:
    print(f"[WARN] Visual tidak tersedia: {e}")

# ================== Pan-Tilt Servo ==================
PAN_TILT_AVAILABLE = False
try:
    from pantilt import PanTiltTracker
    PAN_TILT_AVAILABLE = True
except ImportError as e:
    print(f"[WARN] Pan-tilt tidak tersedia: {e}")

# ================== KONFIGURASI ==================
MODEL_PATH = "yamnet.tflite"
CLASS_MAP_PATH = "yamnet_class_map.csv"
TARGET_SR = 16000
BLOCK_DURATION = 3.0
BLOCK_SIZE = int(TARGET_SR * BLOCK_DURATION)
NATIVE_SR = 48000
NATIVE_BLOCK_3S = int(NATIVE_SR * 3.0)
NATIVE_CHUNK = int(NATIVE_SR * 1.5)

ALARM_COOLDOWN = 3
TOP_K = 3

CRY_KEYWORDS    = ["cry", "sob", "whimper", "wail"]
SCREAM_KEYWORDS = ["scream", "shout", "yell"]
COUGH_KEYWORDS  = ["cough"]

CLASS_NAMES = [
    "TELENTANG",   # 0
    "TENGKURAP",   # 1
    "HEAD",        # 2
    "open eye",    # 3
    "CLOSE EYE",   # 4
    "OPEN MOUTH",  # 5
    "CLOSE MOUTH", # 6
    "PERSON"       # 7
]
PERSON_CLASS_ID = CLASS_NAMES.index("PERSON")

# Kelas yang tidak boleh digunakan untuk tracking (servo tidak akan mengejar)
EXCLUDED_TRACK_CLASSES = ["TENGKURAP", "TELENTANG"]

CLASS_PRIORITY = {
    "HEAD": 1,
    "TENGKURAP": 2,
    "TELENTANG": 3,
    "PERSON": 3,
}
DEFAULT_CLASS_PRIORITY = 99

def get_class_priority(name):
    return CLASS_PRIORITY.get(name, DEFAULT_CLASS_PRIORITY)

STREAM_RES        = (640, 640)      # resolusi kamera
INFERENCE_INTERVAL = 2
MISSING_TIMEOUT   = 30
JPEG_QUALITY      = 50
BBOX_HOLD_SECONDS = 1.0
PERSON_CONF_THRESH = 0.10

COLOR_PALETTE = [
    (0, 255, 0), (255, 0, 0), (0, 0, 255), (0, 255, 255),
    (255, 0, 255), (255, 255, 0), (128, 0, 128), (0, 128, 255), (255, 128, 0)
]

def get_color(cls_id):
    return COLOR_PALETTE[cls_id % len(COLOR_PALETTE)]

# ===== KONSTANTA POSE =====
NUM_KEYPOINTS = 17
REG_MAX = 16
SKELETON = [
    (15,13),(13,11),(16,14),(14,12),(11,12),
    (5,11),(6,12),(5,6),(5,7),(6,8),(7,9),(8,10),
    (1,2),(0,1),(0,2),(1,3),(2,4)
]

# -------------------- Visualisasi zona tracking --------------------
def _dashed_line(img, pt1, pt2, color, thickness=1, dash_len=8):
    dist = int(np.hypot(pt2[0]-pt1[0], pt2[1]-pt1[1]))
    if dist == 0:
        return
    n = max(1, dist // (dash_len * 2))
    for i in range(n + 1):
        r1 = (i * 2 * dash_len) / dist
        r2 = min((i * 2 * dash_len + dash_len) / dist, 1.0)
        x1 = int(pt1[0] + (pt2[0]-pt1[0]) * r1)
        y1 = int(pt1[1] + (pt2[1]-pt1[1]) * r1)
        x2 = int(pt1[0] + (pt2[0]-pt1[0]) * r2)
        y2 = int(pt1[1] + (pt2[1]-pt1[1]) * r2)
        cv2.line(img, (x1, y1), (x2, y2), color, thickness)

def draw_tracking_zone(frame, centerzone_ratio):
    h, w = frame.shape[:2]
    cx, cy = w // 2, h // 2
    dz_w = max(1, int((w / 2) * centerzone_ratio))
    dz_h = max(1, int((h / 2) * centerzone_ratio))
    left, right = cx - dz_w, cx + dz_w
    top, bottom = cy - dz_h, cy + dz_h
    color = (0, 255, 255)
    _dashed_line(frame, (left, top), (right, top), color)
    _dashed_line(frame, (left, bottom), (right, bottom), color)
    _dashed_line(frame, (left, top), (left, bottom), color)
    _dashed_line(frame, (right, top), (right, bottom), color)
    cv2.line(frame, (cx-8, cy), (cx+8, cy), color, 1)
    cv2.line(frame, (cx, cy-8), (cx, cy+8), color, 1)
    cv2.putText(frame, "ATAS",  (cx-18, max(12, top-8)),       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    cv2.putText(frame, "BAWAH", (cx-24, min(h-6, bottom+18)),  cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    cv2.putText(frame, "KIRI",  (max(2, left-38), cy+5),       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    cv2.putText(frame, "KANAN", (min(w-55, right+6), cy+5),    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

# ================== FALL DETECTION ==================
def detect_fall_from_pose(pose_results, frame_h, frame_w,
                          bbox_ratio_thresh=0.5,
                          head_lower_hip_offset=0.0,
                          min_conf=0.25):
    """
    Deteksi jatuh dari hasil pose:
    1. Bounding box rasio tinggi/lebar < threshold (tubuh horizontal)
    2. Posisi kepala (dari bahu) lebih rendah daripada pinggul
    """
    for pres in pose_results:
        if pres['conf'] < min_conf:
            continue

        x1, y1, x2, y2 = pres['box']
        box_h = max(1, y2 - y1)
        box_w = max(1, x2 - x1)
        ratio = box_h / box_w

        # Kondisi 1: tubuh melebar (horizontal)
        if ratio > bbox_ratio_thresh:
            continue

        kp = pres['kpts']
        # Keypoint indices: 5=shoulderL, 6=shoulderR, 11=hipL, 12=hipR
        # Minimal 3 dari 4 keypoint terlihat
        vis = [kp[5][2] > 0.3, kp[6][2] > 0.3, kp[11][2] > 0.3, kp[12][2] > 0.3]
        if sum(vis) < 2:
            continue

        # Midpoint bahu & pinggul
        sh_mid_y = (kp[5][1] + kp[6][1]) / 2
        hip_mid_y = (kp[11][1] + kp[12][1]) / 2

        # Kondisi 2: kepala (bahu) berada di bawah pinggul
        if sh_mid_y > hip_mid_y + head_lower_hip_offset:
            return True

    return False

# ================== STATE ==================
state_lock = threading.Lock()
shared_state = {
    "baby_crying": False,
    "baby_screaming": False,
    "baby_coughing": False,
    "unsafe_position": False,
    "baby_falling": False,
    "amplitude": 0.0,
    "alarm_active_until": 0.0,
    "servo_status": "SEARCHING"
}

def set_state(k, v):
    with state_lock:
        shared_state[k] = v

def get_state():
    with state_lock:
        return shared_state.copy()

servo_tracker_ref = {"tracker": None}

latest_frame = None
frame_lock = threading.Lock()

def get_latest_frame():
    with frame_lock:
        return latest_frame

def set_latest_frame(frame):
    global latest_frame
    with frame_lock:
        latest_frame = frame

# ================== FLASK ==================
app = Flask(__name__)
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*")
alert_event = threading.Event()

@app.route("/")
def index():
    return Response("""<!DOCTYPE html>
<html>
<head>
    <title>CODA AI Baby Monitor - Pose Primary</title>
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <style>
        body { margin:0; background:#0f172a; color:#fff; font-family:system-ui,-apple-system,sans-serif; display:flex; flex-direction:column; align-items:center; justify-content:center; min-height:100vh; }
        .card { background:#1e293b; padding:1.5rem; border-radius:1rem; box-shadow:0 10px 25px rgba(0,0,0,0.5); text-align:center; max-width:90vw; }
        img { border-radius:0.75rem; max-width:100%; height:auto; box-shadow:0 4px 12px rgba(0,0,0,0.3); }
        .title { margin-bottom:1rem; font-size:1.25rem; font-weight:700; color:#38bdf8; }
        .badge { display:inline-block; margin-top:0.75rem; padding:0.25rem 0.75rem; border-radius:9999px; font-size:0.875rem; background:#10b981; color:#fff; }
    </style>
</head>
<body>
    <div class="card">
        <div class="title">CODA AI Baby Monitor - Pose Primary + Fall Detection</div>
        <img src="/video_feed" alt="Live Camera Stream" />
        <div><span class="badge">● LIVE STREAMING</span></div>
    </div>
</body>
</html>""", mimetype="text/html")

@app.route("/wifi-config")
def wifi_config():
    return jsonify({"pending": False})

@app.route("/status")
def status():
    s = get_state()
    return jsonify({
        "baby_crying":    s["baby_crying"],
        "baby_screaming": s["baby_screaming"],
        "baby_coughing":  s["baby_coughing"],
        "unsafe_position":s["unsafe_position"],
        "baby_falling":   s["baby_falling"],
        "amplitude":      round(float(s["amplitude"]), 4),
        "servo_status":   s.get("servo_status", "UNKNOWN")
    })

@app.route("/api/monitor")
def api_monitor():
    s = get_state()
    alert = s["baby_crying"] or s["baby_screaming"] or s["baby_coughing"] or s["unsafe_position"] or s["baby_falling"]
    return jsonify({
        "baby_crying":    s["baby_crying"],
        "baby_screaming": s["baby_screaming"],
        "baby_coughing":  s["baby_coughing"],
        "unsafe_position":s["unsafe_position"],
        "baby_falling":   s["baby_falling"],
        "amplitude":      round(float(s["amplitude"]), 4),
        "timestamp":      time.strftime("%Y-%m-%d %H:%M:%S"),
        "status":         "ALERT" if alert else "NORMAL",
        "servo_status":   s.get("servo_status", "UNKNOWN")
    })

@app.route("/api/monitor/override", methods=["POST", "OPTIONS"])
def api_monitor_override():
    if request.method == "OPTIONS":
        response = make_response("", 204)
        response.headers["Access-Control-Allow-Origin"] = "*"
        response.headers["Access-Control-Allow-Methods"] = "POST, OPTIONS, GET"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
        return response

    data = request.get_json(silent=True) or {}
    cry    = bool(data.get("baby_crying", False))
    scream = bool(data.get("baby_screaming", False))
    cough  = bool(data.get("baby_coughing", False))
    unsafe = bool(data.get("unsafe_position", False))
    falling = bool(data.get("baby_falling", False))
    amp    = float(data.get("amplitude", 0.0))

    if amp > 0:
        set_state("amplitude", min(1.0, max(0.0, amp)))

    if cry or scream or cough or unsafe or falling:
        trigger_alarm(cry=cry, scream=scream, cough=cough, unsafe=unsafe, falling=falling)
    else:
        with state_lock:
            if "baby_crying" in data:     shared_state["baby_crying"] = cry
            if "baby_screaming" in data:  shared_state["baby_screaming"] = scream
            if "baby_coughing" in data:   shared_state["baby_coughing"] = cough
            if "unsafe_position" in data: shared_state["unsafe_position"] = unsafe
            if "baby_falling" in data:    shared_state["baby_falling"] = falling

    response = jsonify({"status": "ok", "state": get_state()})
    response.headers["Access-Control-Allow-Origin"] = "*"
    return response

@app.route("/api/servo")
def api_servo():
    tracker = servo_tracker_ref["tracker"]
    if tracker is None:
        return jsonify({"enabled": False, "message": "Pan-tilt tidak aktif"})
    s = tracker.get_status()
    s["enabled"] = True
    s["servo_status"] = get_state().get("servo_status", "UNKNOWN")
    return jsonify(s)

@app.route("/api/servo/manual", methods=["POST", "OPTIONS"])
def api_servo_manual():
    if request.method == "OPTIONS":
        response = make_response("", 204)
        response.headers["Access-Control-Allow-Origin"] = "*"
        response.headers["Access-Control-Allow-Methods"] = "POST, OPTIONS"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type"
        return response

    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Body JSON diperlukan"}), 400

    tracker = servo_tracker_ref.get("tracker")
    if tracker is None:
        return jsonify({"error": "Pan-tilt tracker tidak aktif"}), 503

    try:
        duration = float(data.get("duration", 0.3))
        if "pan" in data and "tilt" in data:
            pan  = float(data["pan"])
            tilt = float(data["tilt"])
            tracker.set_manual_angles(pan, tilt, duration)
            s = tracker.get_status()
            response = jsonify({
                "success": True,
                "mode": "absolute",
                "pan":  s["pan_angle"],
                "tilt": s["tilt_angle"],
                "manual_mode": True
            })
            response.headers["Access-Control-Allow-Origin"] = "*"
            return response

        delta_pan  = float(data.get("delta_pan",  0.0))
        delta_tilt = float(data.get("delta_tilt", 0.0))
        if delta_pan != 0 or delta_tilt != 0:
            tracker.set_manual_delta(delta_pan, delta_tilt, duration)
            s = tracker.get_status()
            response = jsonify({
                "success": True,
                "mode": "delta",
                "pan":  s["pan_angle"],
                "tilt": s["tilt_angle"],
                "manual_mode": True
            })
            response.headers["Access-Control-Allow-Origin"] = "*"
            return response

        return jsonify({"error": "Sertakan 'pan'+'tilt' atau 'delta_pan'+'delta_tilt'"}), 400

    except (ValueError, TypeError) as e:
        return jsonify({"error": f"Nilai tidak valid: {e}"}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/servo/mode", methods=["POST", "OPTIONS"])
def api_servo_mode():
    if request.method == "OPTIONS":
        response = make_response("", 204)
        response.headers["Access-Control-Allow-Origin"] = "*"
        response.headers["Access-Control-Allow-Methods"] = "POST, OPTIONS"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type"
        return response

    data = request.get_json(silent=True) or {}
    tracker = servo_tracker_ref.get("tracker")
    if tracker is None:
        return jsonify({"error": "Pan-tilt tracker tidak aktif"}), 503
    manual = bool(data.get("manual", False))
    if manual:
        tracker.enable_manual_mode()
    else:
        tracker.disable_manual_mode()
    response = jsonify({"success": True, "manual_mode": tracker._manual_mode})
    response.headers["Access-Control-Allow-Origin"] = "*"
    return response

@app.route("/alert-stream")
def alert_stream():
    alert_event.wait(timeout=30)
    s = get_state()
    alert_event.clear()
    alert_type = "none"
    if s["baby_falling"]:      alert_type = "fall"
    elif s["baby_crying"]:      alert_type = "cry"
    elif s["baby_screaming"]:   alert_type = "scream"
    elif s["baby_coughing"]:    alert_type = "cough"
    elif s["unsafe_position"]:  alert_type = "unsafe"
    return jsonify({
        "alert": s["baby_crying"] or s["baby_screaming"] or s["baby_coughing"] or s["unsafe_position"] or s["baby_falling"],
        "type": alert_type
    })

def generate_frames():
    encode_param = [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY, cv2.IMWRITE_JPEG_OPTIMIZE, 1]
    while True:
        frame = get_latest_frame()
        if frame is not None:
            ret, jpeg = cv2.imencode(".jpg", frame, encode_param)
            if ret:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n\r\n")
            time.sleep(0.05)
        else:
            time.sleep(0.02)

@app.route("/video_feed")
def video_feed():
    resp = Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    resp.headers["Pragma"] = "no-cache"
    resp.headers["Expires"] = "0"
    return resp

# ================== ALARM ==================
def trigger_alarm(cry=False, scream=False, cough=False, unsafe=False, falling=False):
    now = time.time()
    with state_lock:
        shared_state["alarm_active_until"] = now + ALARM_COOLDOWN
        if cry:      shared_state["baby_crying"] = True
        if scream:   shared_state["baby_screaming"] = True
        if cough:    shared_state["baby_coughing"] = True
        if unsafe:   shared_state["unsafe_position"] = True
        if falling:  shared_state["baby_falling"] = True
    msg = []
    if cry:    msg.append("MENANGIS")
    if scream: msg.append("BERTERIAK")
    if cough:  msg.append("BATUK")
    if unsafe: msg.append("HILANG/BAHAYA")
    if falling: msg.append("JATUH")
    if msg:
        print("\n" + "="*50)
        print(f"BAYI {' | '.join(msg)}!")
        print("="*50 + "\n")
        socketio.emit("alert", get_state())
        alert_event.set()

def reset_expired_alarm():
    with state_lock:
        if time.time() > shared_state["alarm_active_until"]:
            shared_state["baby_crying"]     = False
            shared_state["baby_screaming"]  = False
            shared_state["baby_coughing"]   = False
            shared_state["unsafe_position"] = False
            shared_state["baby_falling"]    = False

# ================== AUDIO THREAD ==================
def audio_thread():
    interpreter = Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()
    runner = interpreter.get_signature_runner("serving_default")

    class_labels = []
    with open(CLASS_MAP_PATH, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            class_labels.append(row["display_name"])

    cry_idx, scream_idx, cough_idx = set(), set(), set()
    for i, name in enumerate(class_labels):
        low = name.lower()
        if any(k in low for k in CRY_KEYWORDS):    cry_idx.add(i)
        if any(k in low for k in SCREAM_KEYWORDS): scream_idx.add(i)
        if any(k in low for k in COUGH_KEYWORDS):  cough_idx.add(i)

    mic = 0
    for i, d in enumerate(sd.query_devices()):
        if "AB13X" in d["name"]:
            mic = i
    print(f"[AUDIO] Menggunakan mic {mic}")

    import queue
    audio_queue = queue.Queue(maxsize=10)
    stream = sd.InputStream(
        samplerate=NATIVE_SR, channels=1, dtype="float32", device=mic,
        blocksize=NATIVE_CHUNK,
        callback=lambda indata, frames, time_info, status: audio_queue.put(indata.copy())
    )
    stream.start()

    buf1 = np.zeros(NATIVE_BLOCK_3S, dtype=np.float32)
    buf2 = np.zeros(NATIVE_BLOCK_3S, dtype=np.float32)
    toggle = True

    def resample(blk):
        if blk.ndim > 1:
            blk = blk.mean(axis=1)
        g = gcd(NATIVE_SR, TARGET_SR)
        up, down = TARGET_SR // g, NATIVE_SR // g
        out = resample_poly(blk, up, down)
        if len(out) < BLOCK_SIZE:
            out = np.pad(out, (0, BLOCK_SIZE - len(out)))
        return out[:BLOCK_SIZE].astype(np.float32)

    print("[AUDIO] Mendengarkan... (ranking only, tanpa threshold)")
    while True:
        try:
            chunk = audio_queue.get(timeout=2.0)
            chunk = chunk.flatten()[:NATIVE_CHUNK]
            if toggle:
                buf1 = np.roll(buf1, -NATIVE_CHUNK); buf1[-NATIVE_CHUNK:] = chunk; active = buf1
            else:
                buf2 = np.roll(buf2, -NATIVE_CHUNK); buf2[-NATIVE_CHUNK:] = chunk; active = buf2
            toggle = not toggle

            audio_16k = resample(active)
            amp = min(float(np.sqrt(np.mean(audio_16k**2)) * 10), 1.0)
            set_state("amplitude", amp)

            scores  = np.mean(runner(waveform=audio_16k)["scores"], axis=0)
            top_idx = np.argsort(scores)[-TOP_K:][::-1]

            cry_d = scream_d = cough_d = False
            for idx in top_idx:
                if idx in cry_idx:    cry_d   = True
                if idx in scream_idx: scream_d = True
                if idx in cough_idx:  cough_d  = True

            if cry_d or scream_d or cough_d:
                trigger_alarm(cry=cry_d, scream=scream_d, cough=cough_d)
            else:
                reset_expired_alarm()

            ts = time.strftime("%H:%M:%S")
            print(f"[{ts}]", end=" ")
            for rank, idx in enumerate(top_idx):
                if idx in cry_idx:    mark = "CRY"
                elif idx in scream_idx: mark = "SCR"
                elif idx in cough_idx:  mark = "CGH"
                else: mark = ""
                print(f"{rank+1}.{mark}{class_labels[idx][:15]}({scores[idx]:.2f})", end=" ")
            print(f"| amp={amp:.2f} C:{cry_d} S:{scream_d} K:{cough_d}")

        except queue.Empty:
            print("[AUDIO] Queue timeout, restarting stream...")
            stream.stop(); stream.close(); time.sleep(1)
            stream = sd.InputStream(
                samplerate=NATIVE_SR, channels=1, dtype="float32", device=mic,
                blocksize=NATIVE_CHUNK,
                callback=lambda indata, frames, time_info, status: audio_queue.put(indata.copy())
            )
            stream.start()
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"[AUDIO ERROR] {e}")
            time.sleep(0.5)

# ================== FUNGSI LETTERBOX ==================
def letterbox(img, new_shape=(736, 736), color=(114, 114, 114)):
    shape = img.shape[:2]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
    dw = new_shape[1] - new_unpad[0]
    dh = new_shape[0] - new_unpad[1]
    dw //= 2; dh //= 2
    if shape[::-1] != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top    = dh
    bottom = new_shape[0] - new_unpad[1] - dh
    left   = dw
    right  = new_shape[1] - new_unpad[0] - dw
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img, (left, top), r

# ================== DECODER OBB (monev3) ==================
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def softmax(x, axis=-1):
    e = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e / np.sum(e, axis=axis, keepdims=True)

def decode_dfl(box_raw, stride, reg_max):
    H, W, _ = box_raw.shape
    box = box_raw.reshape(H, W, 4, reg_max)
    box = softmax(box, axis=-1)
    bins = np.arange(reg_max, dtype=np.float32)
    return np.sum(box * bins, axis=-1) * stride

def decode_stride_det(out_dict, stride, out_names, reg_max, conf_thresh):
    box_raw   = np.array(out_dict[out_names["box"]])[0].astype(np.float32)
    cls_raw   = np.array(out_dict[out_names["cls"]])[0].astype(np.float32)
    angle_raw = np.array(out_dict[out_names["angle"]])[0].astype(np.float32)
    H, W, _   = box_raw.shape

    cls_id = np.argmax(cls_raw, axis=-1)
    conf   = np.max(cls_raw, axis=-1)

    dist = decode_dfl(box_raw, stride, reg_max)
    l, t, r, b = dist[...,0], dist[...,1], dist[...,2], dist[...,3]
    angle = (sigmoid(angle_raw[...,0]) - 0.25) * np.pi
    ys, xs = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    ax = (xs + 0.5) * stride
    ay = (ys + 0.5) * stride
    xf = (r - l) / 2.0; yf = (b - t) / 2.0
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    cx = ax + (xf*cos_a - yf*sin_a)
    cy = ay + (xf*sin_a + yf*cos_a)
    w = l + r; h = t + b
    mask = conf > conf_thresh
    mask &= (w > 2) & (h > 2)
    if not np.any(mask):
        return np.empty((0, 7))
    return np.stack([cx[mask], cy[mask], w[mask], h[mask], angle[mask],
                     conf[mask], cls_id[mask].astype(np.float32)], axis=-1)

def postproc_det(out, frame_shape, offset, scale, output_map, num_classes, reg_max,
                  conf_thresh=0.5, iou_thresh=0.45, person_conf_thresh=0.3):
    all_dets = []
    for stride, names in output_map.items():
        d = decode_stride_det(out, stride, names, reg_max, conf_thresh)
        if len(d):
            all_dets.append(d)
    if not all_dets:
        return []
    dets = np.concatenate(all_dets, axis=0)
    unique_classes = np.unique(dets[:, 6].astype(int))
    final_keep = []
    for cls_id in unique_classes:
        mask = dets[:, 6] == cls_id
        cls_dets = dets[mask]
        if not len(cls_dets):
            continue
        boxes  = [((float(x[0]), float(x[1])), (float(x[2]), float(x[3])),
                   float(np.degrees(x[4]))) for x in cls_dets]
        scores = [float(x[5]) for x in cls_dets]
        keep   = cv2.dnn.NMSBoxesRotated(boxes, scores, conf_thresh, iou_thresh)
        if len(keep):
            keep = keep.flatten() if isinstance(keep, np.ndarray) else list(keep)
            final_keep.extend(np.where(mask)[0][keep])
    if not final_keep:
        return []
    final_dets = dets[final_keep]
    left, top  = offset
    oh, ow     = frame_shape[:2]
    results = []
    for det in final_dets:
        cx, cy, w, h, ang, conf, cls_id = det
        if int(cls_id) == PERSON_CLASS_ID and conf < person_conf_thresh:
            continue
        cx = (cx - left) / scale
        cy = (cy - top)  / scale
        w  = w / scale
        h  = h / scale
        cx = max(0, min(cx, ow - 1))
        cy = max(0, min(cy, oh - 1))
        results.append((float(cx), float(cy), float(w), float(h),
                        float(np.degrees(ang)), float(conf), int(cls_id)))
    return results

def detect_output_layers_det(hef, model_h, model_w, num_classes=None):
    out_infos = hef.get_output_vstream_infos()
    output_map = {}
    for info in out_infos:
        shape = info.shape
        if len(shape) == 3:
            h, w, c = shape[0], shape[1], shape[2]
        elif len(shape) == 4:
            dims = [d for d in shape if d != 1]
            if len(dims) == 3:
                h, w, c = dims
            else:
                continue
        else:
            continue
        sh = model_h // h
        if sh not in [8, 16, 32]:
            continue
        name_lower = info.name.lower()
        if c == 1:
            if "cls" in name_lower or "class" in name_lower:
                tipe = "cls"
            else:
                tipe = "angle"
        elif c in (64, 80, 128) or (c % 16 == 0 and c >= 32):
            tipe = "box"
        elif num_classes is not None and c == num_classes:
            tipe = "cls"
        elif c < 32 and c > 1:
            tipe = "cls"
        else:
            continue
        if sh not in output_map:
            output_map[sh] = {}
        output_map[sh][tipe] = info.name
    return output_map

# ================== DECODER POSE ==================
def decode_pose(out, output_map, frame_shape, offset, scale, conf_thresh, iou_thresh, cls_is_presigmoid):
    all_boxes=[]; all_kpts=[]
    for stride, names in output_map.items():
        if 'box' not in names or 'cls' not in names or 'kpt' not in names: continue
        box_raw = np.array(out[names['box']])[0].astype(np.float32)
        cls_raw = np.array(out[names['cls']])[0].astype(np.float32)
        kpt_raw = np.array(out[names['kpt']])[0].astype(np.float32)
        H,W,_ = box_raw.shape
        conf = cls_raw[...,0] if cls_is_presigmoid else sigmoid(cls_raw[...,0])
        dist = decode_dfl(box_raw, stride, 16)
        l,t,r,b = dist[...,0], dist[...,1], dist[...,2], dist[...,3]
        ys,xs = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
        ax=(xs+0.5)*stride; ay=(ys+0.5)*stride
        x1=ax-l; y1=ay-t; x2=ax+r; y2=ay+b
        kpt = kpt_raw.reshape(H,W,NUM_KEYPOINTS,3)
        kpt_x = (kpt[...,0]*2.0 + xs[...,None]) * stride
        kpt_y = (kpt[...,1]*2.0 + ys[...,None]) * stride
        kpt_v = sigmoid(kpt[...,2])
        mask = conf > conf_thresh
        if not np.any(mask): continue
        boxes = np.stack([x1[mask], y1[mask], x2[mask], y2[mask], conf[mask]], axis=-1)
        kpts = np.stack([kpt_x[mask], kpt_y[mask], kpt_v[mask]], axis=-1)
        all_boxes.append(boxes); all_kpts.append(kpts)
    if not all_boxes: return []
    boxes = np.concatenate(all_boxes, axis=0)
    kpts = np.concatenate(all_kpts, axis=0)
    boxes_xywh = [(b[0], b[1], b[2]-b[0], b[3]-b[1]) for b in boxes]
    scores = [b[4] for b in boxes]
    keep = cv2.dnn.NMSBoxes(boxes_xywh, scores, conf_thresh, iou_thresh)
    keep = keep.flatten() if len(keep) else []
    left,top = offset; oh,ow = frame_shape[:2]
    res=[]
    for i in keep:
        x1,y1,x2,y2,conf = boxes[i]
        x1 = (x1-left)/scale; y1=(y1-top)/scale
        x2 = (x2-left)/scale; y2=(y2-top)/scale
        x1=max(0,min(x1,ow-1)); y1=max(0,min(y1,oh-1))
        x2=max(0,min(x2,ow-1)); y2=max(0,min(y2,oh-1))
        kp = kpts[i].copy()
        kp[:,0] = (kp[:,0]-left)/scale
        kp[:,1] = (kp[:,1]-top)/scale
        visible_kp = kp[:,2] > 0.3
        pose_conf = float(np.mean(kp[visible_kp, 2])) if np.any(visible_kp) else float(conf)
        res.append({"box": (float(x1),float(y1),float(x2),float(y2)), "conf": pose_conf, "kpts": kp})
    return res

def detect_output_layers_pose(hef, model_h, model_w):
    out_infos = hef.get_output_vstream_infos()
    output_map = {}
    for info in out_infos:
        shape = info.shape
        if len(shape) == 3:
            h, w, c = shape[0], shape[1], shape[2]
        elif len(shape) == 4:
            dims = [d for d in shape if d != 1]
            if len(dims) == 3:
                h, w, c = dims
            else:
                continue
        else:
            continue
        sh = model_h // h
        if sh not in [8, 16, 32]:
            continue
        name_lower = info.name.lower()
        if c == 1:
            tipe = "cls"
        elif c == 51 or c == NUM_KEYPOINTS * 3:
            tipe = "kpt"
        elif c in (64, 80, 128) or c % 16 == 0:
            tipe = "box"
        else:
            continue
        if sh not in output_map:
            output_map[sh] = {}
        output_map[sh][tipe] = info.name
    for stride in list(output_map.keys()):
        if not all(k in output_map[stride] for k in ("box","cls","kpt")):
            del output_map[stride]
    return output_map

# ================== VISUAL THREAD (PARALLEL FULL-FRAME) ==================
def visual_thread(det_hef_path, pose_hef_path, conf_thresh, pose_conf, iou_thresh,
                  no_convert, rotate_180=False, fps=15.0,
                  pan_tilt_enabled=False, pan_pin="BOARD32", tilt_pin="BOARD33",
                  invert_pan=False, invert_tilt=False, track_class_name="ALL",
                  pan_gain=15.0, tilt_gain=15.0,
                  show_zone=True, centerzone_ratio=0.08,
                  center_pan=0.0, center_tilt=0.0,
                  pan_min=-90.0, pan_max=90.0,
                  tilt_min=-90.0, tilt_max=90.0,
                  track_conf_thresh=0.15, lost_timeout=2.0,
                  bbox_smooth_alpha=0.25,
                  lock_hold_duration=1.5,
                  servo_monitor=False, servo_monitor_hz=5.0, servo_monitor_log=None,
                  track_max_step_deg=0.4, scan_speed_deg_s=25.0,
                  search_jump_deg=10.0, search_pan_span=120.0, search_tilt_span=90.0,
                  search_move_min_s=0.6, search_move_max_s=2.2,
                  search_confirm_pause_s=0.5,
                  cls_raw_logit=False,
                  track_source="pose",  # default: pose primary
                  fall_bbox_ratio=0.5,
                  fall_head_offset=0.05,
                  fall_conf=0.25,
                  **kwargs):
    if not VISUAL_ENABLED:
        print("[VISUAL] Hailo/Picamera2 tidak tersedia.")
        return

    det_hef_path = os.path.expanduser(det_hef_path)
    pose_hef_path = os.path.expanduser(pose_hef_path)
    if not os.path.isfile(det_hef_path) or not os.path.isfile(pose_hef_path):
        print("[VISUAL] HEF tidak ditemukan.")
        return

    print("[VISUAL] Membuka Picamera2...")
    try:
        picam = Picamera2()
        config = picam.create_video_configuration(main={"size": STREAM_RES, "format": "RGB888"})
        config["controls"]["FrameRate"] = fps
        picam.configure(config)
        picam.start()
        time.sleep(2)
        print(f"[VISUAL] Kamera berjalan di {fps} fps.")
    except Exception as e:
        print(f"[VISUAL] Gagal buka kamera: {e}")
        return

    try:
        hef_d = HEF(det_hef_path)
        hef_p = HEF(pose_hef_path)
    except Exception as e:
        print(f"[VISUAL] Gagal memuat HEF: {e}")
        picam.close(); return

    def get_input_size(hef, default=640):
        in_infos = hef.get_input_vstream_infos()
        if not in_infos:
            return default, default
        shape = in_infos[0].shape
        dims = [d for d in shape if d>1 and d!=3]
        dims.sort(reverse=True)
        return (dims[0], dims[1]) if len(dims)>=2 else (default, default)

    model_h_d, model_w_d = get_input_size(hef_d, 736)
    model_h_p, model_w_p = get_input_size(hef_p, 640)
    print(f"[VISUAL] Model deteksi input: {model_h_d}x{model_w_d}")
    print(f"[VISUAL] Model pose input: {model_h_p}x{model_w_p}")

    output_map_d = detect_output_layers_det(hef_d, model_h_d, model_w_d, num_classes=len(CLASS_NAMES))
    for stride in list(output_map_d.keys()):
        if not all(k in output_map_d[stride] for k in ("box","cls","angle")):
            del output_map_d[stride]
    output_map_p = detect_output_layers_pose(hef_p, model_h_p, model_w_p)

    if not output_map_p:
        print("[VISUAL] Gagal deteksi output layer pose (butuh box+cls+kpt)")
        picam.close(); return

    if not output_map_d:
        print("[WARN] Output map deteksi tidak ditemukan, hanya pose yang akan digunakan (tracking & reset cooldown).")

    print("[VISUAL] Output map pose:", output_map_p)
    if output_map_d:
        print("[VISUAL] Output map deteksi:", output_map_d)

    try:
        target = VDevice()
    except Exception as e:
        print(f"[VISUAL] Gagal VDevice: {e}")
        picam.close(); return

    params_p = ConfigureParams.create_from_hef(hef_p, interface=HailoStreamInterface.PCIe)
    net_p = target.configure(hef_p, params_p)[0]
    net_params_p = net_p.create_params()
    inp_params_p = InputVStreamParams.make(net_p, format_type=FormatType.UINT8)
    out_params_p = OutputVStreamParams.make(net_p, format_type=FormatType.FLOAT32)
    inp_name_p = hef_p.get_input_vstream_infos()[0].name

    # ============================================================
    # FIX: Siapkan inferensi deteksi (monev3) SELALU kalau model
    # tersedia -- TIDAK lagi digantung ke track_source.
    # Alasan: bbox dari monev3 harus tetap dipakai untuk mereset
    # timer "bayi hilang" (unsafe_position) walau servo tracking
    # sedang pakai sumber "pose".
    # ============================================================
    if output_map_d:
        params_d = ConfigureParams.create_from_hef(hef_d, interface=HailoStreamInterface.PCIe)
        net_d = target.configure(hef_d, params_d)[0]
        net_params_d = net_d.create_params()
        inp_params_d = InputVStreamParams.make(net_d, format_type=FormatType.UINT8)
        out_params_d = OutputVStreamParams.make(net_d, format_type=FormatType.FLOAT32)
        inp_name_d = hef_d.get_input_vstream_infos()[0].name
        input_size_d = (model_h_d, model_w_d)
    else:
        net_d = None
        inp_name_d = None
        input_size_d = None

    input_size_p = (model_h_p, model_w_p)
    frame_counter = 0
    last_detections = []
    last_detection_time = 0.0
    last_pose_results = []
    last_seen = time.time()  # inisialisasi

    if ',' in track_class_name:
        target_classes = [c.strip().upper() for c in track_class_name.split(',')]
    else:
        target_classes = [track_class_name.upper()]
    track_all = "ALL" in target_classes

    tracker = None
    if pan_tilt_enabled and PAN_TILT_AVAILABLE:
        try:
            tracker = PanTiltTracker(
                pan_pin=pan_pin, tilt_pin=tilt_pin,
                pan_range=(pan_min,pan_max), tilt_range=(tilt_min,tilt_max),
                invert_pan=invert_pan, invert_tilt=invert_tilt,
                pan_gain_deg=pan_gain, tilt_gain_deg=tilt_gain,
                correction_duration_s=2.0, check_interval_s=2.0,
                min_outside_duration_s=1.0, centerzone_ratio=centerzone_ratio,
                area_outside_ratio=0.3, center_pan=center_pan, center_tilt=center_tilt,
                pan_span_deg=80.0, tilt_span_deg=80.0,
                lost_timeout=lost_timeout, bbox_smooth_alpha=bbox_smooth_alpha,
                enable_monitor=servo_monitor, monitor_hz=servo_monitor_hz,
                monitor_log_path=servo_monitor_log,
                track_max_step_deg=track_max_step_deg,
                lock_hold_duration=lock_hold_duration,
                scan_speed_deg_s=scan_speed_deg_s,
                search_jump_deg=search_jump_deg,
                search_pan_span=search_pan_span,
                search_tilt_span=search_tilt_span,
                search_move_min_s=search_move_min_s,
                search_move_max_s=search_move_max_s,
                search_confirm_pause_s=search_confirm_pause_s,
            )
            servo_tracker_ref["tracker"] = tracker
            print(f"[PANTILT] Tracker aktif (pan={pan_pin}, tilt={tilt_pin})")
        except Exception as e:
            print(f"[PANTILT] Gagal init servo: {e}")
            tracker = None

    print(f"[VISUAL] Mulai visual dengan track_source={track_source}...")
    try:
        # Buka inferensi pose
        with InferVStreams(net_p, inp_params_p, out_params_p) as infer_p:
            # Buka inferensi deteksi jika model tersedia (selalu, terlepas dari track_source)
            if net_d is not None:
                infer_d = InferVStreams(net_d, inp_params_d, out_params_d)
                infer_d.__enter__()
            else:
                infer_d = None

            while True:
                try:
                    frame_rgb = picam.capture_array()
                    frame_display = frame_rgb if no_convert else cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                    current_time = time.time()

                    detections_to_draw = []
                    pose_to_draw = last_pose_results
                    if current_time - last_detection_time <= BBOX_HOLD_SECONDS:
                        detections_to_draw = last_detections

                    frame_counter += 1
                    if frame_counter % INFERENCE_INTERVAL == 0:
                        # ---- JALANKAN POSE DI FRAME PENUH (selalu jalan) ----
                        img_pad_p, off_p, sc_p = letterbox(frame_rgb, new_shape=input_size_p)
                        inp_p = img_pad_p.astype(np.uint8)[np.newaxis]
                        with net_p.activate(net_params_p):
                            out_p = infer_p.infer({inp_name_p: inp_p})
                        new_pose_results = decode_pose(out_p, output_map_p, frame_display.shape, off_p, sc_p,
                                                       pose_conf, 0.45, not cls_raw_logit)
                        last_pose_results = new_pose_results
                        pose_to_draw = new_pose_results

                        # ---- FALL DETECTION dari POSE (selalu jalan) ----
                        fall_detected = detect_fall_from_pose(
                            new_pose_results,
                            frame_display.shape[0],
                            frame_display.shape[1],
                            bbox_ratio_thresh=fall_bbox_ratio,
                            head_lower_hip_offset=fall_head_offset,
                            min_conf=fall_conf
                        )
                        if fall_detected:
                            set_state("baby_falling", True)
                            trigger_alarm(falling=True)
                            print("[FALL] JATUH TERDETEKSI!")
                        else:
                            with state_lock:
                                if shared_state["baby_falling"]:
                                    shared_state["baby_falling"] = False

                        # ============================================================
                        # FIX: JALANKAN DETEKSI (monev3) SELALU jika modelnya tersedia,
                        # bukan hanya saat track_source in ('det','both').
                        # Ini memastikan bbox monev3 tetap terhitung untuk mereset
                        # timer unsafe_position, walau servo tracking pakai pose.
                        # ============================================================
                        new_dets = []
                        if infer_d is not None:
                            img_pad_d, off_d, sc_d = letterbox(frame_rgb, new_shape=input_size_d)
                            inp_d = img_pad_d.astype(np.uint8)[np.newaxis]
                            with net_d.activate(net_params_d):
                                out_d = infer_d.infer({inp_name_d: inp_d})
                            new_dets = postproc_det(out_d, frame_display.shape, off_d, sc_d,
                                                    output_map_d, len(CLASS_NAMES), REG_MAX,
                                                    conf_thresh=conf_thresh, iou_thresh=iou_thresh,
                                                    person_conf_thresh=PERSON_CONF_THRESH)
                            last_detections = new_dets
                            last_detection_time = current_time
                            detections_to_draw = new_dets

                        # ===== UPDATE TRACKER (tetap ikut --track-source) =====
                        if tracker is not None and not tracker._manual_mode:
                            track_candidates = []

                            if track_source in ('det', 'both'):
                                for d in new_dets:
                                    if d[5] >= track_conf_thresh:
                                        cls_name = CLASS_NAMES[d[6]] if d[6] < len(CLASS_NAMES) else ""
                                        # ABAIKAN TENGKURAP DAN TELENTANG
                                        if cls_name in EXCLUDED_TRACK_CLASSES:
                                            continue
                                        if track_all or (cls_name.upper() in target_classes):
                                            track_candidates.append({
                                                'cx': d[0], 'cy': d[1], 'w': d[2], 'h': d[3],
                                                'conf': d[5],
                                                'priority': get_class_priority(cls_name),
                                                'source': 'det'
                                            })

                            if track_source in ('pose', 'both'):
                                for p in new_pose_results:
                                    if p['conf'] >= track_conf_thresh:
                                        x1,y1,x2,y2 = p['box']
                                        cx = (x1+x2)/2
                                        cy = (y1+y2)/2
                                        w = x2-x1
                                        h = y2-y1
                                        track_candidates.append({
                                            'cx': cx, 'cy': cy, 'w': w, 'h': h,
                                            'conf': p['conf'],
                                            'priority': get_class_priority("PERSON"),
                                            'source': 'pose'
                                        })

                            if track_candidates:
                                best = min(track_candidates, key=lambda c: (c['priority'], -c['conf']))
                                cx, cy, w, h = best['cx'], best['cy'], best['w'], best['h']
                                fh, fw = frame_display.shape[:2]
                                tracker.notify_seen()
                                tracker.update_from_bbox(cx, cy, w, h, fw, fh)
                                set_state("servo_status", "LOCKED" if tracker.get_status().get("locked", False) else "CENTERING")
                            else:
                                set_state("servo_status", "SEARCHING")

                    # ---- GAMBAR SKELETON + BBOX POSE ----
                    for pres in pose_to_draw:
                        kp = pres["kpts"]
                        for i, j in SKELETON:
                            if kp[i][2] > 0.3 and kp[j][2] > 0.3:
                                pt1 = (int(kp[i][0]), int(kp[i][1]))
                                pt2 = (int(kp[j][0]), int(kp[j][1]))
                                if rotate_180:
                                    oh, ow = frame_display.shape[:2]
                                    pt1 = (ow - pt1[0], oh - pt1[1])
                                    pt2 = (ow - pt2[0], oh - pt2[1])
                                cv2.line(frame_display, pt1, pt2, (255, 128, 0), 2)
                        for x, y, v in kp:
                            if v > 0.3:
                                if rotate_180:
                                    oh, ow = frame_display.shape[:2]
                                    x, y = ow - x, oh - y
                                cv2.circle(frame_display, (int(x), int(y)), 3, (0, 0, 255), -1)
                        px1, py1, px2, py2 = [int(v) for v in pres["box"]]
                        if rotate_180:
                            oh, ow = frame_display.shape[:2]
                            px1, px2 = ow - px2, ow - px1
                            py1, py2 = oh - py2, oh - py1
                        cv2.rectangle(frame_display, (px1, py1), (px2, py2), (0, 255, 0), 2)
                        cv2.putText(frame_display, f"POSE {pres['conf']:.2f}", (px1, max(10, py1 - 5)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

                    # ---- GAMBAR BOUNDING BOX OBB (monev3) jika ada hasil untuk digambar ----
                    # Catatan: sekarang deteksi selalu jalan, jadi ini akan tergambar
                    # setiap ada hasil, tidak lagi terikat langsung ke track_source.
                    for (cx, cy, w, h, ang, conf, cls_id) in detections_to_draw:
                        if rotate_180:
                            oh, ow = frame_display.shape[:2]
                            cx, cy = ow - cx, oh - cy
                            ang += 180.0
                        label = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else f"cls{cls_id}"
                        color = get_color(cls_id)
                        pts = cv2.boxPoints(((cx, cy), (w, h), ang)).astype(np.int32)
                        cv2.polylines(frame_display, [pts], True, color, 2)
                        tx, ty = int(cx - w/2), int(cy - h/2) - 5
                        cv2.putText(frame_display, f"{label} {conf:.2f}", (tx, max(10, ty)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

                    if tracker is not None and show_zone:
                        draw_tracking_zone(frame_display, tracker.centerzone_ratio)

                    servo_status = get_state().get("servo_status", "UNKNOWN")
                    cv2.putText(frame_display, f"Servo: {servo_status}", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

                    if get_state().get("baby_falling"):
                        cv2.putText(frame_display, "FALL DETECTED!", (10, 60),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    elif get_state().get("baby_crying") or get_state().get("baby_screaming") or get_state().get("baby_coughing"):
                        cv2.putText(frame_display, "ALARM!", (10, 60),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    if get_state().get("unsafe_position"):
                        cv2.putText(frame_display, "UNSAFE POSITION!", (10, 90),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

                    set_latest_frame(frame_display)

                    # ============================================================
                    # FIX INTI: Reset timer "bayi hilang" (unsafe_position) ke 0
                    # detik jika ADA bounding box dari MODEL APAPUN --
                    # baik dari pose (last_pose_results) MAUPUN dari
                    # deteksi monev3 (last_detections). Karena sekarang
                    # inferensi det selalu jalan tiap interval (lihat di atas),
                    # last_detections akan selalu ter-update meskipun
                    # track_source="pose", sehingga reset ini benar-benar
                    # mempertimbangkan kedua model.
                    # ============================================================
                    has_any_bbox = (len(last_pose_results) > 0) or (len(last_detections) > 0)
                    if has_any_bbox:
                        last_seen = time.time()
                        # FIX: unsafe_position (bayi hilang dari pandangan) adalah
                        # konsep yang berbeda dari baby_falling (bayi terdeteksi jatuh).
                        # Selama ada bounding box (dari model apapun), bayi JELAS
                        # masih terlihat -> unsafe_position harus direset ke False,
                        # terlepas dari status baby_falling. Guard "if not baby_falling"
                        # yang lama menyebabkan unsafe_position nyangkut True selamanya
                        # kalau baby_falling ikut nyangkut True (mis. false-positive
                        # dari detect_fall_from_pose saat bayi tidur horizontal).
                        set_state("unsafe_position", False)

                    # ---- Update unsafe_position berdasarkan last_seen ----
                    # Tidak lagi digantung ke baby_falling -- murni berdasarkan
                    # apakah ada bounding box yang terlihat dalam MISSING_TIMEOUT detik.
                    if time.time() - last_seen > MISSING_TIMEOUT:
                        set_state("unsafe_position", True)
                        trigger_alarm(unsafe=True)
                    else:
                        set_state("unsafe_position", False)

                except Exception as e:
                    print(f"[VISUAL ERROR] {e}")
                    time.sleep(0.5)
    finally:
        if tracker is not None:
            tracker.stop()
            print("[PANTILT] Tracker dihentikan.")
        picam.close()
        print("[VISUAL] Stopped.")

# ================== MAIN ==================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CODA AI Baby Monitor - POSE PRIMARY + FALL")
    parser.add_argument("--model",            default="yamnet.tflite")
    parser.add_argument("--classmap",         default="yamnet_class_map.csv")
    parser.add_argument("--visual",           action="store_true")
    parser.add_argument("--det-hef",          default="~/visual/monev3.hef")
    parser.add_argument("--pose-hef",         default="~/visual/yolo11n-pose.hef")
    parser.add_argument("--conf",             type=float, default=0.5, help="Conf deteksi (monev3)")
    parser.add_argument("--pose-conf",        type=float, default=0.2, help="Conf pose")
    parser.add_argument("--iou",              type=float, default=0.45)
    parser.add_argument("--missing-timeout",  type=int, default=MISSING_TIMEOUT)
    parser.add_argument("--rotate-180",       action="store_true")
    parser.add_argument("--no-convert",       action="store_true")
    parser.add_argument("--fps",              type=float, default=15.0)
    parser.add_argument("--jpeg-quality",     type=int, default=50,
                        choices=range(10,101), metavar="[10-100]")
    parser.add_argument("--cls-raw-logit",    action="store_true", help="Untuk pose")

    # Pan-Tilt
    parser.add_argument("--pan-tilt",         action="store_true")
    parser.add_argument("--pan-pin",          default="BOARD32")
    parser.add_argument("--tilt-pin",         default="BOARD33")
    parser.add_argument("--invert-pan",       action="store_true")
    parser.add_argument("--invert-tilt",      action="store_true")
    parser.add_argument("--track-class",      default="ALL",
                        help="Target class(es), comma separated (e.g. HEAD,PERSON)")
    parser.add_argument("--pan-gain",         type=float, default=15.0)
    parser.add_argument("--tilt-gain",        type=float, default=15.0)
    parser.add_argument("--hide-zone",        action="store_true")
    parser.add_argument("--centerzone",       type=float, default=0.08,
                        help="Zona center (0-1)")
    parser.add_argument("--center-pan",       type=float, default=0.0)
    parser.add_argument("--center-tilt",      type=float, default=0.0)
    parser.add_argument("--pan-min",          type=float, default=-90.0)
    parser.add_argument("--pan-max",          type=float, default=90.0)
    parser.add_argument("--tilt-min",         type=float, default=-90.0)
    parser.add_argument("--tilt-max",         type=float, default=90.0)
    parser.add_argument("--track-conf-thresh", type=float, default=0.15)
    parser.add_argument("--lost-timeout",     type=float, default=2.0)
    parser.add_argument("--bbox-smooth",      type=float, default=0.25)
    parser.add_argument("--lock-hold-duration", type=float, default=1.5)
    parser.add_argument("--servo-monitor",    action="store_true")
    parser.add_argument("--servo-monitor-hz", type=float, default=5.0)
    parser.add_argument("--servo-monitor-log", default=None)
    parser.add_argument("--track-step",       type=float, default=0.4)
    parser.add_argument("--scan-speed",       type=float, default=25.0)
    parser.add_argument("--search-jump",      type=float, default=10.0)
    parser.add_argument("--search-pan-span",  type=float, default=120.0)
    parser.add_argument("--search-tilt-span", type=float, default=90.0)
    parser.add_argument("--search-move-min",  type=float, default=0.6)
    parser.add_argument("--search-move-max",  type=float, default=2.2)
    parser.add_argument("--search-confirm-pause", type=float, default=0.5)
    parser.add_argument("--track-source", choices=["det", "pose", "both"], default="pose",
                        help="Sumber bounding box untuk TRACKING SERVO (default: pose). "
                             "Catatan: deteksi monev3 tetap selalu dijalankan untuk "
                             "keperluan reset cooldown unsafe_position, terlepas dari flag ini.")

    # Fall detection
    parser.add_argument("--fall-bbox-ratio", type=float, default=0.5,
                        help="Maksimum rasio tinggi/lebar untuk deteksi jatuh")
    parser.add_argument("--fall-head-offset", type=float, default=0.05,
                        help="Offset tambahan untuk posisi kepala di bawah pinggul")
    parser.add_argument("--fall-conf", type=float, default=0.25,
                        help="Minimum confidence pose untuk deteksi jatuh")

    args = parser.parse_args()

    MISSING_TIMEOUT = args.missing_timeout
    MODEL_PATH      = os.path.expanduser(args.model)
    CLASS_MAP_PATH  = os.path.expanduser(args.classmap)
    JPEG_QUALITY    = args.jpeg_quality

    # Validasi
    assert 0.0 <= args.centerzone < 1.0,               "--centerzone harus 0..1"
    assert 0.0 <= args.track_conf_thresh <= 1.0,       "--track-conf-thresh harus 0..1"
    assert args.lost_timeout > 0,                      "--lost-timeout harus > 0"
    assert 0.0 < args.bbox_smooth <= 1.0,              "--bbox-smooth harus >0..1"
    assert args.servo_monitor_hz > 0,                  "--servo-monitor-hz harus > 0"
    assert args.lock_hold_duration >= 0,               "--lock-hold-duration harus >= 0"
    assert args.track_step > 0,                        "--track-step harus > 0"
    assert args.scan_speed > 0,                        "--scan-speed harus > 0"
    assert args.search_jump >= 0,                      "--search-jump harus >= 0"
    assert args.search_pan_span > 0,                   "--search-pan-span harus > 0"
    assert args.search_tilt_span > 0,                  "--search-tilt-span harus > 0"
    assert args.search_move_min > 0,                   "--search-move-min harus > 0"
    assert args.search_move_max >= args.search_move_min, "--search-move-max harus >= --search-move-min"
    assert args.search_confirm_pause >= 0,             "--search-confirm-pause harus >= 0"
    assert 0.0 < args.fall_bbox_ratio <= 1.0,          "--fall-bbox-ratio harus >0 dan <=1"
    assert args.fall_head_offset >= 0,                 "--fall-head-offset harus >=0"
    assert 0.0 <= args.fall_conf <= 1.0,               "--fall-conf harus 0..1"

    print("="*60)
    print("CODA AI Baby Monitor - POSE PRIMARY + FALL DETECTION")
    print(f"Audio    : ON (Top-{TOP_K} ranking, tanpa threshold)")
    print(f"Visual   : {'ON' if args.visual and VISUAL_ENABLED else 'OFF'}")
    print(f"Pan-Tilt : {'ON' if args.pan_tilt else 'OFF'}")
    print(f"Kamera   : {STREAM_RES[0]}x{STREAM_RES[1]} @ {args.fps}fps | JPEG={args.jpeg_quality}")
    print(f"Det HEF  : {args.det_hef}")
    print(f"Pose HEF : {args.pose_hef}")
    print(f"Conf deteksi: {args.conf}, pose: {args.pose_conf}, IoU={args.iou}")
    print(f"Track source (servo): {args.track_source}")
    print(f"Deteksi (monev3) SELALU aktif untuk reset cooldown unsafe_position")
    print(f"Excluded tracking classes: {EXCLUDED_TRACK_CLASSES}")
    print(f"Fall detection: BBOX_RATIO={args.fall_bbox_ratio}, HEAD_OFFSET={args.fall_head_offset}, CONF={args.fall_conf}")
    if args.pan_tilt:
        print(f"Pan Range: [{args.pan_min:.1f} .. {args.pan_max:.1f}] deg (Center: {args.center_pan:.1f})")
        print(f"Tilt Range: [{args.tilt_min:.1f} .. {args.tilt_max:.1f}] deg (Center: {args.center_tilt:.1f})")
        print(f"Track class(es): {args.track_class}")
        print(f"Centerzone={args.centerzone} | LostTimeout={args.lost_timeout}s | TrackConf={args.track_conf_thresh}")
        print(f"BboxSmooth={args.bbox_smooth} | Tracking Step={args.track_step}deg/frame")
        print(f"Search: jump={args.search_jump}deg | pan_span=+-{args.search_pan_span}deg | "
              f"tilt_span=+-{args.search_tilt_span}deg | speed={args.scan_speed}deg/s | "
              f"move_dur=[{args.search_move_min}s..{args.search_move_max}s] | confirm_pause={args.search_confirm_pause}s")
        print(f"ServoMonitor: {'ON' if args.servo_monitor else 'OFF'}")
    print("="*60)

    # Start Flask
    threading.Thread(
        target=lambda: socketio.run(app, host="0.0.0.0", port=8000,
                                    debug=False, allow_unsafe_werkzeug=True),
        daemon=True
    ).start()
    time.sleep(1)
    print("[SERVER] HTTP berjalan di http://0.0.0.0:8000")

    # Audio thread
    threading.Thread(target=audio_thread, daemon=True).start()

    # Visual thread
    if args.visual and VISUAL_ENABLED:
        threading.Thread(
            target=visual_thread,
            args=(args.det_hef, args.pose_hef, args.conf, args.pose_conf, args.iou, args.no_convert),
            kwargs=dict(
                rotate_180=args.rotate_180,
                fps=args.fps,
                pan_tilt_enabled=args.pan_tilt,
                pan_pin=args.pan_pin,
                tilt_pin=args.tilt_pin,
                invert_pan=args.invert_pan,
                invert_tilt=args.invert_tilt,
                track_class_name=args.track_class,
                pan_gain=args.pan_gain,
                tilt_gain=args.tilt_gain,
                show_zone=not args.hide_zone,
                centerzone_ratio=args.centerzone,
                center_pan=args.center_pan,
                center_tilt=args.center_tilt,
                pan_min=args.pan_min,
                pan_max=args.pan_max,
                tilt_min=args.tilt_min,
                tilt_max=args.tilt_max,
                track_conf_thresh=args.track_conf_thresh,
                lost_timeout=args.lost_timeout,
                bbox_smooth_alpha=args.bbox_smooth,
                lock_hold_duration=args.lock_hold_duration,
                servo_monitor=args.servo_monitor,
                servo_monitor_hz=args.servo_monitor_hz,
                servo_monitor_log=args.servo_monitor_log,
                track_max_step_deg=args.track_step,
                scan_speed_deg_s=args.scan_speed,
                search_jump_deg=args.search_jump,
                search_pan_span=args.search_pan_span,
                search_tilt_span=args.search_tilt_span,
                search_move_min_s=args.search_move_min,
                search_move_max_s=args.search_move_max,
                search_confirm_pause_s=args.search_confirm_pause,
                cls_raw_logit=args.cls_raw_logit,
                track_source=args.track_source,
                fall_bbox_ratio=args.fall_bbox_ratio,
                fall_head_offset=args.fall_head_offset,
                fall_conf=args.fall_conf,
            ),
            daemon=True
        ).start()

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n[MAIN] Program dihentikan.")
