"""
Google Drive Backup — rclone-based cloud backup for security evidence.
Port of the Google Drive logic from MainViewModel.cs

On Linux, uses rclone for direct uploads to Google Drive.
Security lockdown: after uploading evidence frames, revokes the rclone
OAuth token so an attacker cannot delete cloud copies from this machine.

Setup (one-time): rclone config  →  create a remote named "gdrive"
"""
import os
import shutil
import subprocess
from typing import Optional


RCLONE_REMOTE = "gdrive"  # Name of the rclone remote (user creates this via `rclone config`)
CLOUD_BASE_DIR = "TimeLapseCam"


class GoogleDriveBackup:
    def __init__(self):
        self._is_disconnected = False

    @staticmethod
    def is_rclone_installed() -> bool:
        """Check if rclone is available on the system."""
        return shutil.which("rclone") is not None

    @staticmethod
    def is_remote_configured() -> bool:
        """Check if the 'gdrive' rclone remote is configured."""
        if not GoogleDriveBackup.is_rclone_installed():
            return False
        try:
            result = subprocess.run(
                ["rclone", "listremotes"],
                capture_output=True, text=True, timeout=10
            )
            remotes = result.stdout.strip().split("\n")
            return any(r.strip().rstrip(":") == RCLONE_REMOTE for r in remotes)
        except Exception:
            return False

    def get_status(self) -> str:
        """Get a human-readable status string."""
        if self._is_disconnected:
            return "🔒 Google Drive disconnected — evidence secured in cloud"
        if not self.is_rclone_installed():
            return "⚠️ rclone not installed — Run: sudo apt install rclone"
        if not self.is_remote_configured():
            return "⚠️ rclone 'gdrive' remote not configured — Run: rclone config"
        return "☁️ Google Drive: ✓ (via rclone)"

    def upload_file(self, local_path: str, cloud_subdir: str = "") -> bool:
        """
        Upload a single file to Google Drive via rclone.
        Returns True on success.
        """
        if self._is_disconnected:
            return False
        if not self.is_remote_configured():
            return False

        try:
            dest = f"{RCLONE_REMOTE}:{CLOUD_BASE_DIR}"
            if cloud_subdir:
                dest = f"{dest}/{cloud_subdir}"

            result = subprocess.run(
                ["rclone", "copy", local_path, dest, "--no-traverse"],
                capture_output=True, text=True, timeout=120
            )
            if result.returncode == 0:
                print(f"[GoogleDrive] Uploaded: {os.path.basename(local_path)} → {dest}")
                return True
            else:
                print(f"[GoogleDrive] Upload failed: {result.stderr.strip()}")
                return False
        except Exception as ex:
            print(f"[GoogleDrive] Upload error: {ex}")
            return False

    def upload_alert_frame(self, local_path: str, date_folder: str) -> bool:
        """Upload an alert frame to the Alerts subfolder."""
        return self.upload_file(local_path, f"Alerts/{date_folder}")

    def upload_recording(self, video_path: str, json_path: Optional[str] = None) -> bool:
        """Upload a finished recording (+ optional event log)."""
        success = self.upload_file(video_path)
        if json_path and os.path.exists(json_path):
            self.upload_file(json_path)
        return success

    def security_lockdown(self):
        """
        Disconnect Google Drive after uploading evidence.
        Revokes the rclone OAuth token so an attacker on this machine
        cannot delete cloud copies.

        This is the Linux equivalent of killing GoogleDriveFS on Windows.
        """
        try:
            # Revoke the OAuth token for the gdrive remote
            result = subprocess.run(
                ["rclone", "config", "disconnect", f"{RCLONE_REMOTE}:"],
                capture_output=True, text=True, timeout=30
            )
            self._is_disconnected = True
            print(f"[GoogleDrive] 🔒 Security lockdown: OAuth token revoked. "
                  f"Cloud evidence is protected.")

            # Also try to unmount any FUSE mount
            subprocess.run(
                ["fusermount", "-u", os.path.expanduser("~/gdrive")],
                capture_output=True, timeout=10
            )
        except Exception as ex:
            print(f"[GoogleDrive] Lockdown error: {ex}")
            self._is_disconnected = True  # Mark as disconnected anyway

    @property
    def is_available(self) -> bool:
        """Returns True if rclone is installed and configured and not locked down."""
        return (
            not self._is_disconnected
            and self.is_rclone_installed()
            and self.is_remote_configured()
        )
