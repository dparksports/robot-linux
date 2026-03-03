# TimeLapseCam — Linux Edition

AI-powered time-lapse security camera for Linux with web UI.

## Features

- **Time-lapse recording** — 1 FPS video + continuous audio capture
- **AI object detection** — RF-DETR (2025 SOTA transformer detector) for person/object alerts
- **Security lockdown** — Uploads evidence to Google Drive via rclone, then revokes OAuth token
- **Tamper-proof audit log** — SHA-256 hash-chain JSONL log
- **Whisper transcription** — faster-whisper with GPU acceleration
- **Web UI** — Dark glassmorphism theme at http://localhost:5000
- **Sound detection** — Loud noise alerts logged to event timeline

## Quick Start

```bash
# Setup
python3.10 -m venv env
source env/bin/activate
pip install -r requirements.txt

# Optional AI deps (large downloads):
pip install rfdetr          # RF-DETR detection (~2GB)
pip install faster-whisper  # Whisper transcription
pip install pyaudio         # Audio recording

# Run
python main.py
# Open http://localhost:5000
```

## Google Drive Backup (optional)

```bash
sudo apt install rclone
rclone config  # Create remote named "gdrive" → Google Drive → authenticate
```

On person detection, the app uploads evidence frames then revokes the OAuth token to protect cloud copies.

## Requirements

- Python 3.10+
- ffmpeg (`sudo apt install ffmpeg`)
- Webcam (USB or built-in)

## License

Apache 2.0
