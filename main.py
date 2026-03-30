"""
TimeLapseCam Linux — Flask Web Application
Main entry point with all API routes.
"""
import io
import os
import threading
import time
from datetime import datetime

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request, send_from_directory

from services.settings_helper import SettingsHelper
from services.event_log_service import EventLogService, EventItem
from services.security_audit_log import SecurityAuditLog
from services.camera_service import CameraService
from services.audio_service import AudioService
from services.detection_service import ObjectDetectionService
from services.transcription_service import TranscriptionService
from services.google_drive_backup import GoogleDriveBackup

# ── App Setup ────────────────────────────────────────────────────────

app = Flask(__name__,
            static_folder="static",
            template_folder="templates")

# Prefer the 500GB drive if mounted, otherwise fallback to Documents
DRIVE_MOUNT = "/media/m27/data"
if not os.path.exists(DRIVE_MOUNT):
    # Fallback to UUID if label hasn't been updated yet
    DRIVE_MOUNT = "/media/m27/f6bcf0b5-4c87-482e-8109-b0dc37ada562"

if os.path.exists(DRIVE_MOUNT):
    DOCUMENTS_DIR = os.path.join(DRIVE_MOUNT, "TimeLapseCam")
else:
    DOCUMENTS_DIR = os.path.join(os.path.expanduser("~"), "Documents", "TimeLapseCam")

os.makedirs(DOCUMENTS_DIR, exist_ok=True)

# ── Services ─────────────────────────────────────────────────────────

camera_service = CameraService()
audio_service = AudioService()
detection_service = ObjectDetectionService()
event_log_service = EventLogService()
transcription_service = TranscriptionService()
gdrive_backup = GoogleDriveBackup()
audit_log: SecurityAuditLog | None = None

# ── Recording State ──────────────────────────────────────────────────

recording_state = {
    "is_recording": False,
    "is_armed": False,
    "status": "Ready",
    "start_time": None,
    "final_video_path": "",
    "temp_video_path": "",
    "temp_audio_path": "",
    "person_frame_count": 0,
    "last_hourly_snapshot": None,
    "model_loaded": False,
    "recent_events": [],
    "gdrive_status": "",
    "countdown_remaining": 0,
}

PERSON_UPLOAD_LIMIT = 100
video_writer: cv2.VideoWriter | None = None
video_writer_lock = threading.Lock()
last_frame_write_time = 0.0


def init_services():
    """Initialize services on startup."""
    global audit_log
    try:
        cloud_path = None  # rclone handles cloud, no local mount needed
        audit_log = SecurityAuditLog(DOCUMENTS_DIR, cloud_path)
        audit_log.log("STARTUP", "Application started")
    except Exception as ex:
        print(f"[AuditLog] Init error: {ex}")

    recording_state["gdrive_status"] = gdrive_backup.get_status()


# ── MJPEG Streaming ──────────────────────────────────────────────────

def generate_mjpeg():
    """Generator that yields MJPEG frames for the live preview."""
    while True:
        frame = camera_service.latest_frame
        if frame is not None:
            # Resize for web preview (max 640px wide)
            h, w = frame.shape[:2]
            if w > 640:
                scale = 640 / w
                frame = cv2.resize(frame, (640, int(h * scale)))

            _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
            )
        else:
            # Send a blank frame placeholder
            blank = np.zeros((360, 640, 3), dtype=np.uint8)
            cv2.putText(blank, "No Camera Feed", (160, 190),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (100, 100, 100), 2)
            _, buffer = cv2.imencode(".jpg", blank)
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
            )
        time.sleep(0.1)  # ~10 fps for web preview


# ── Frame Processing (runs during recording) ─────────────────────────

def on_frame_for_recording(frame: np.ndarray):
    """Called from camera thread for each frame during recording."""
    global video_writer, last_frame_write_time

    if not recording_state["is_recording"]:
        return

    now = time.time()
    if now - last_frame_write_time < 1.0:
        return  # 1 FPS recording

    last_frame_write_time = now

    with video_writer_lock:
        if video_writer is None:
            h, w = frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            video_writer = cv2.VideoWriter(
                recording_state["temp_video_path"], fourcc, 1, (w, h)
            )

        if video_writer and video_writer.isOpened():
            video_writer.write(frame)

    # Detection in background
    if recording_state["model_loaded"]:
        threading.Thread(target=_smart_detect, args=(frame.copy(),), daemon=True).start()


def _smart_detect(frame: np.ndarray):
    """Run detection on a frame and handle alerts."""
    try:
        if not recording_state["is_recording"]:
            return

        results = detection_service.detect(frame, confidence_threshold=0.4)
        person_detected = any(r.label == "person" and r.confidence > 0.4 for r in results)

        if person_detected:
            count = recording_state["person_frame_count"]
            if count < PERSON_UPLOAD_LIMIT:
                recording_state["person_frame_count"] = count + 1
                timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
                date_folder = datetime.now().strftime("%Y-%m-%d")

                # Save locally
                alerts_dir = os.path.join(DOCUMENTS_DIR, "Alerts", date_folder)
                os.makedirs(alerts_dir, exist_ok=True)
                local_path = os.path.join(alerts_dir, f"ALERT_{timestamp}.jpg")
                cv2.imwrite(local_path, frame)

                # Upload to cloud
                gdrive_backup.upload_alert_frame(local_path, date_folder)

                if count == 0:
                    elapsed = time.time() - (recording_state["start_time"] or time.time())
                    event_log_service.log_event("Security", "Person detected — uploading frames", elapsed)
                    if audit_log:
                        audit_log.log("PERSON_DETECTED", "Person detected — starting alert upload")

                recording_state["status"] = f"🚨 Person detected! Frame {count+1}/{PERSON_UPLOAD_LIMIT}"

                if recording_state["person_frame_count"] >= PERSON_UPLOAD_LIMIT:
                    gdrive_backup.security_lockdown()
                    recording_state["gdrive_status"] = gdrive_backup.get_status()
                    if audit_log:
                        audit_log.log("SECURITY_LOCKDOWN",
                                      f"Google Drive disconnected — {PERSON_UPLOAD_LIMIT} alert frames uploaded")
        else:
            if recording_state["person_frame_count"] > 0:
                recording_state["person_frame_count"] = 0

            # Hourly snapshot
            last_snap = recording_state["last_hourly_snapshot"]
            if last_snap is None or (time.time() - last_snap) >= 3600:
                timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                snap_path = os.path.join(DOCUMENTS_DIR, "Alerts", f"Snapshot_{timestamp}.jpg")
                os.makedirs(os.path.dirname(snap_path), exist_ok=True)
                cv2.imwrite(snap_path, frame)
                gdrive_backup.upload_file(snap_path, "Alerts")
                recording_state["last_hourly_snapshot"] = time.time()

    except Exception as ex:
        print(f"[Detection] Error: {ex}")


# ── Routes: Pages ────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    """MJPEG stream endpoint for live camera preview."""
    return Response(
        generate_mjpeg(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


# ── Routes: Camera ───────────────────────────────────────────────────

@app.route("/api/cameras", methods=["GET"])
def get_cameras():
    devices = camera_service.get_available_cameras()
    return jsonify([{"index": d.index, "name": d.name} for d in devices])


@app.route("/api/cameras/select", methods=["POST"])
def select_camera():
    data = request.json or {}
    idx = data.get("index", 0)
    try:
        camera_service.stop_preview()
        camera_service.initialize(idx)
        camera_service.start_preview(callback=on_frame_for_recording)
        return jsonify({"status": "ok", "message": f"Camera {idx} active"})
    except Exception as ex:
        return jsonify({"status": "error", "message": str(ex)}), 500


# ── Routes: Recording ────────────────────────────────────────────────

@app.route("/api/recording/start", methods=["POST"])
def start_recording():
    global video_writer, last_frame_write_time

    if recording_state["is_recording"]:
        return jsonify({"status": "error", "message": "Already recording"})

    try:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        recording_state["final_video_path"] = os.path.join(DOCUMENTS_DIR, f"Recording_{timestamp}.mp4")
        recording_state["temp_video_path"] = os.path.join(DOCUMENTS_DIR, f"temp_vid_{timestamp}.mp4")
        recording_state["temp_audio_path"] = os.path.join(DOCUMENTS_DIR, f"temp_audio_{timestamp}.wav")

        event_log_service.initialize(recording_state["final_video_path"])

        # Start audio (non-fatal — recording proceeds without audio if it fails)
        try:
            audio_service.start_recording(
                recording_state["temp_audio_path"],
                level_callback=_on_audio_level,
            )
        except Exception as audio_ex:
            print(f"[Audio] Could not start audio recording: {audio_ex}")
            recording_state["temp_audio_path"] = ""  # Signal: no audio

        video_writer = None
        last_frame_write_time = 0.0
        recording_state["start_time"] = time.time()
        recording_state["person_frame_count"] = 0
        recording_state["last_hourly_snapshot"] = time.time()
        recording_state["is_recording"] = True
        recording_state["status"] = "Recording..."

        event_log_service.log_event("System", "Recording Started", 0.0)
        if audit_log:
            audit_log.log("RECORDING_START", f"Recording started: {recording_state['final_video_path']}")

        # Load detection model in background
        if not recording_state["model_loaded"]:
            threading.Thread(target=_load_detection_model, daemon=True).start()

        return jsonify({"status": "ok", "message": "Recording started"})
    except Exception as ex:
        recording_state["is_recording"] = False
        return jsonify({"status": "error", "message": str(ex)}), 500


@app.route("/api/recording/stop", methods=["POST"])
def stop_recording():
    global video_writer

    if not recording_state["is_recording"]:
        return jsonify({"status": "error", "message": "Not recording"})

    recording_state["is_recording"] = False
    recording_state["status"] = "Stopping..."

    try:
        audio_service.stop_recording()
        with video_writer_lock:
            if video_writer:
                video_writer.release()
                video_writer = None

        elapsed = time.time() - (recording_state["start_time"] or time.time())
        event_log_service.log_event("System", "Recording Stopped", elapsed)
        if audit_log:
            audit_log.log("RECORDING_STOP", f"Recording stopped after {elapsed/60:.1f} minutes")

        # Merge audio + video with ffmpeg
        recording_state["status"] = "Merging audio/video..."
        _merge_media(
            recording_state["temp_video_path"],
            recording_state["temp_audio_path"],
            recording_state["final_video_path"],
        )

        # Backup to Google Drive
        json_path = os.path.splitext(recording_state["final_video_path"])[0] + ".json"
        gdrive_backup.upload_recording(recording_state["final_video_path"], json_path)

        recording_state["status"] = f"Saved: {os.path.basename(recording_state['final_video_path'])}"
        return jsonify({"status": "ok", "message": recording_state["status"]})
    except Exception as ex:
        recording_state["status"] = f"Stop error: {ex}"
        return jsonify({"status": "error", "message": str(ex)}), 500


@app.route("/api/recording/status", methods=["GET"])
def recording_status():
    return jsonify({
        "is_recording": recording_state["is_recording"],
        "status": recording_state["status"],
        "gdrive_status": recording_state["gdrive_status"],
        "elapsed_sec": int(time.time() - recording_state["start_time"]) if recording_state["start_time"] and recording_state["is_recording"] else 0,
    })


def _on_audio_level(level: float):
    """Handle audio level changes — detect loud noises."""
    if level > 0.8 and recording_state["is_recording"]:
        elapsed = time.time() - (recording_state["start_time"] or time.time())
        event_log_service.log_event("Sound", "Loud Noise Detected", elapsed)


def _load_detection_model():
    try:
        detection_service.initialize()
        recording_state["model_loaded"] = True
        print("[Detection] Model loaded successfully")
    except Exception as ex:
        print(f"[Detection] Model load error: {ex}")


def _merge_media(video_path: str, audio_path: str, output_path: str):
    """Re-encode 1 FPS time-lapse video to H.264 (browser-compatible).

    Tries NVIDIA NVENC GPU encoder first for speed, falls back to libx264 CPU.
    """
    import subprocess

    if not os.path.exists(video_path):
        print("[Merge] No video file to process")
        return

    has_audio = audio_path and os.path.exists(audio_path)

    # Try hardware encoders first (NVENC, QSV, legacy VAAPI), then fall back to CPU (libx264)
    # Format: (enc_name, enc_args, extra_input_args)
    encoders = [
        ("h264_nvenc", ["-preset", "p4", "-cq", "28", "-g", "30"], []),
        ("h264_qsv", ["-preset", "fast", "-global_quality", "28", "-g", "30"], []),
        ("h264_vaapi", ["-qp", "28", "-g", "30"], ["-vaapi_device", "/dev/dri/renderD128"]),
        ("libx264", ["-preset", "fast", "-crf", "28", "-g", "30"], []),
    ]

    for i, (enc_name, enc_args, extra_input_args) in enumerate(encoders):
        is_last = (i == len(encoders) - 1)
        try:
            cmd = ["ffmpeg"] + extra_input_args + ["-y", "-i", video_path]
            if has_audio:
                cmd += ["-i", audio_path]
            
            # Hardware-specific filter chaining
            vf_string = "setpts=1/30*PTS"
            if enc_name == "h264_vaapi":
                vf_string += ",format=nv12,hwupload"
                
            cmd += ["-vf", vf_string, "-r", "30", "-c:v", enc_name] + enc_args
            if has_audio:
                cmd += ["-c:a", "aac", "-b:a", "128k", "-shortest"]
            else:
                cmd += ["-an"]
            cmd += ["-movflags", "+faststart", output_path]

            print(f"[Merge] Trying {enc_name}...")
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
            if result.returncode == 0 and os.path.exists(output_path) and os.path.getsize(output_path) > 0:
                size_mb = os.path.getsize(output_path) / 1024 / 1024
                print(f"[Merge] Success with {enc_name} ({size_mb:.1f} MB)")
                return
            else:
                if is_last:
                    print(f"[Merge] {enc_name} failed: {result.stderr[-300:]}")
                else:
                    print(f"[Merge] {enc_name} unsupported or failed. Falling back to next encoder.")
        except Exception as ex:
            if is_last:
                print(f"[Merge] {enc_name} error: {ex}")
            else:
                print(f"[Merge] {enc_name} error. Falling back...")

    # Last resort: raw copy (mpeg4 codec, won't play in all browsers)
    print("[Merge] All encoders failed, copying raw file")
    import shutil
    shutil.copy2(video_path, output_path)


# ── Routes: Review ───────────────────────────────────────────────────

@app.route("/api/recordings", methods=["GET"])
def list_recordings():
    VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov", ".webm"}
    files = []
    if os.path.isdir(DOCUMENTS_DIR):
        for fname in sorted(os.listdir(DOCUMENTS_DIR), reverse=True):
            ext = os.path.splitext(fname)[1].lower()
            if ext in VIDEO_EXTS:
                fpath = os.path.join(DOCUMENTS_DIR, fname)
                transcripts = TranscriptionService.find_transcripts(fpath)
                files.append({
                    "name": fname,
                    "path": fpath,
                    "created": datetime.fromtimestamp(os.path.getctime(fpath)).strftime("%Y-%m-%d %H:%M"),
                    "has_transcript": len(transcripts) > 0,
                    "size_mb": round(os.path.getsize(fpath) / 1024 / 1024, 1),
                })
    return jsonify(files)


@app.route("/api/recordings/play/<path:filename>")
def play_recording(filename):
    """Serve a recording file for HTML5 video playback."""
    return send_from_directory(DOCUMENTS_DIR, filename)


@app.route("/api/recordings/events", methods=["GET"])
def get_events():
    path = request.args.get("path", "")
    if not path:
        return jsonify([])
    json_path = os.path.splitext(path)[0] + ".json"
    events = EventLogService.load_log(json_path)
    return jsonify([{
        "timestamp_sec": e.timestamp_sec,
        "timestamp_display": e.timestamp_display,
        "type": e.type,
        "description": e.description,
    } for e in events])


@app.route("/api/recordings/analyze", methods=["POST"])
def analyze_recording():
    data = request.json or {}
    path = data.get("path", "")
    if not path or not os.path.exists(path):
        return jsonify({"status": "error", "message": "File not found"})

    def do_analyze():
        try:
            if not detection_service.is_initialized:
                detection_service.initialize()

            json_path = os.path.splitext(path)[0] + ".json"
            event_log_service.initialize(path)

            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                return

            fps = cap.get(cv2.CAP_PROP_FPS) or 1
            frame_idx = 0

            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                ts = frame_idx / fps
                results = detection_service.detect(frame)
                for r in results:
                    event_log_service.log_event("Object", f"Detected {r.label} ({r.confidence:.0%})", ts)
                frame_idx += 1

            cap.release()
        except Exception as ex:
            print(f"[Analyze] Error: {ex}")

    threading.Thread(target=do_analyze, daemon=True).start()
    return jsonify({"status": "ok", "message": "Analysis started"})


# ── Routes: Transcription ────────────────────────────────────────────

@app.route("/api/transcribe", methods=["POST"])
def transcribe():
    data = request.json or {}
    path = data.get("path", "")
    model = data.get("model", "base")

    if not path:
        return jsonify({"status": "error", "message": "No file specified"})

    def do_transcribe():
        transcription_service.transcribe(path, model)

    threading.Thread(target=do_transcribe, daemon=True).start()
    return jsonify({"status": "ok", "message": f"Transcription started with '{model}'"})


@app.route("/api/transcripts", methods=["GET"])
def get_transcripts():
    path = request.args.get("path", "")
    if not path:
        return jsonify([])
    transcripts = TranscriptionService.find_transcripts(path)
    return jsonify([{
        "file_path": t.file_path,
        "model_name": t.model_name,
        "created_date": t.created_date,
    } for t in transcripts])


@app.route("/api/transcript/content", methods=["GET"])
def get_transcript_content():
    path = request.args.get("path", "")
    if not path:
        return jsonify({"text": "", "segments": []})
    text = TranscriptionService.read_transcript(path)
    segments = TranscriptionService.parse_segments(text)
    return jsonify({
        "text": text,
        "segments": [{
            "start": s.start,
            "end": s.end,
            "text": s.text,
            "time_label": s.time_label,
        } for s in segments],
    })


# ── Routes: Settings ─────────────────────────────────────────────────

@app.route("/api/settings", methods=["GET"])
def get_settings():
    return jsonify({
        "preview_enabled": SettingsHelper.get("PreviewEnabled", True),
        "delay_minutes": SettingsHelper.get("DelayStartMinutes", 10),
        "whisper_model": SettingsHelper.get("WhisperModel", "base"),
        "debug_log": SettingsHelper.get("ShowTranscriptDebugLog", False),
        "ffmpeg_available": TranscriptionService.ensure_ffmpeg(),
        "ffmpeg_path": TranscriptionService.get_ffmpeg_path(),
        "gdrive_status": gdrive_backup.get_status(),
        "rclone_installed": GoogleDriveBackup.is_rclone_installed(),
        "rclone_configured": GoogleDriveBackup.is_remote_configured(),
    })


@app.route("/api/settings", methods=["POST"])
def update_settings():
    data = request.json or {}
    for key, value in data.items():
        SettingsHelper.set(key, value)
    return jsonify({"status": "ok"})


# ── Routes: Import ───────────────────────────────────────────────────

@app.route("/api/import", methods=["POST"])
def import_video():
    if "file" not in request.files:
        return jsonify({"status": "error", "message": "No file uploaded"})

    uploaded = request.files.getlist("file")
    imported = 0
    for f in uploaded:
        if f.filename:
            dest = os.path.join(DOCUMENTS_DIR, f.filename)
            if os.path.exists(dest):
                name, ext = os.path.splitext(f.filename)
                dest = os.path.join(DOCUMENTS_DIR, f"{name}_{datetime.now():%Y%m%d_%H%M%S}{ext}")
            f.save(dest)
            imported += 1

    return jsonify({"status": "ok", "message": f"Imported {imported} file(s)"})


# ── Entry Point ──────────────────────────────────────────────────────

if __name__ == "__main__":
    init_services()

    # Try to initialize first available camera
    cameras = camera_service.get_available_cameras()
    if cameras:
        try:
            camera_service.initialize(cameras[0].index)
            camera_service.start_preview(callback=on_frame_for_recording)
            print(f"[Camera] Initialized: {cameras[0].name}")
        except Exception as ex:
            print(f"[Camera] Init warning: {ex}")
    else:
        print("[Camera] No cameras detected")

    print("\n╔══════════════════════════════════════════════╗")
    print("║     TimeLapseCam — Linux Edition             ║")
    print("║     http://localhost:5000                     ║")
    print("╚══════════════════════════════════════════════╝\n")

    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
