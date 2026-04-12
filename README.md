# TimeLapseCam — Linux Edition

AI-powered time-lapse security camera for Linux. Records continuous 1 FPS video with audio, runs real-time object detection using RF-DETR, and serves everything through a dark-themed web UI on `localhost:5000`.

Built for long unattended runs (tested stable over 6+ days). Handles USB camera disconnects, system reboots, and shutdown signals gracefully.

## Features

### Recording
- **Time-lapse capture** — 1 FPS video recording with continuous 44.1kHz audio
- **GPU-accelerated encoding** — NVIDIA NVENC (H.264) with libx264 CPU fallback
- **Automatic merge** — FFmpeg combines video + audio into a single browser-playable MP4
- **Hourly snapshots** — Periodic still images saved to `~/Documents/TimeLapseCam/Alerts/`

### AI Detection
- **RF-DETR** — Roboflow's 2025 state-of-the-art transformer detector (DINOv2 backbone, no NMS needed)
- **Person alerts** — Saves alert frames locally and uploads to Google Drive via rclone
- **Security lockdown** — After 100 alert frames, revokes the OAuth token to protect cloud evidence
- **Sound detection** — Loud noise events logged to the recording timeline

### Transcription
- **Whisper** — GPU-accelerated speech-to-text via `faster-whisper`
- **Segment timestamps** — Clickable transcript segments synced to video playback

### Reliability
- **Shutdown protection** — `systemd-inhibit` blocks GNOME/PackageKit from rebooting while recording
- **Graceful SIGTERM handling** — Saves partial recording and merges media on system shutdown
- **USB camera recovery** — Auto-reconnects with exponential backoff after USB hub disconnects (EMI)
- **Bounded thread pool** — Detection runs on a 2-worker pool instead of spawning threads per frame
- **Temp file cleanup** — Orphaned temp files from previous sessions are cleaned on recording start
- **Tamper-proof audit log** — SHA-256 hash-chain JSONL log of all security events

### Web UI
- **Live MJPEG preview** — ~10 FPS camera stream in the browser
- **Recording playback** — Review past recordings with event timeline overlay
- **Dark glassmorphism theme** — Modern dark UI

## Quick Start

```bash
# Clone
git clone https://github.com/dparksports/robot-linux.git
cd robot-linux

# Create virtual environment
python3 -m venv env
source env/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run
python main.py
```

Open [http://localhost:5000](http://localhost:5000) in your browser.

## System Requirements

| Requirement | Details |
|---|---|
| **OS** | Ubuntu 22.04+ / Debian 12+ |
| **Python** | 3.10+ |
| **FFmpeg** | `sudo apt install ffmpeg` |
| **Camera** | USB webcam or built-in |
| **Audio** | PortAudio — `sudo apt install portaudio19-dev` |
| **GPU** (optional) | NVIDIA with CUDA for RF-DETR and NVENC encoding |

## Dependencies

**Core** (required):
```
flask>=3.0
opencv-python>=4.8
numpy>=1.24
```

**AI** (optional, large downloads):
```
rfdetr>=1.0           # RF-DETR object detection (~2GB model)
faster-whisper>=1.0   # Whisper transcription
```

**Audio** (optional):
```
pyaudio>=0.2.14       # Microphone recording (requires portaudio19-dev)
```

## Google Drive Backup

```bash
sudo apt install rclone
rclone config  # Create a remote named "gdrive" → Google Drive → authenticate
```

When a person is detected, the app uploads alert frames to Google Drive. After 100 frames, it revokes the OAuth token — cloud copies are protected even if the local machine is compromised.

## Project Structure

```
robot-linux/
├── main.py                    # Flask app, routes, recording logic
├── services/
│   ├── audio_service.py       # PyAudio microphone recording
│   ├── camera_service.py      # OpenCV capture with USB recovery
│   ├── detection_service.py   # RF-DETR object detection
│   ├── event_log_service.py   # Recording event timeline
│   ├── google_drive_backup.py # rclone-based cloud backup
│   ├── security_audit_log.py  # SHA-256 hash-chain audit log
│   ├── settings_helper.py     # Persistent JSON settings
│   └── transcription_service.py # faster-whisper transcription
├── templates/
│   └── index.html             # Web UI page
├── static/
│   ├── app.js                 # Frontend JavaScript
│   └── style.css              # Dark glassmorphism theme
├── requirements.txt
├── LICENSE                    # Apache 2.0
└── README.md
```

## License

Copyright 2026 dparksports

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for details.
