"""
Security Audit Log — SHA-256 hash-chain tamper-proof log.
Port of SecurityAuditLog.cs

Each entry includes a hash of (previous_hash + entry_data),
making it impossible to modify or delete entries without detection.
"""
import hashlib
import json
import os
import threading
from datetime import datetime, timezone
from typing import Tuple, Optional


class SecurityAuditLog:
    def __init__(self, local_folder: str, cloud_folder: Optional[str] = None):
        date_folder = datetime.now().strftime("%Y-%m-%d")

        local_dir = os.path.join(local_folder, "TimeLapseCam", "AuditLog", date_folder)
        os.makedirs(local_dir, exist_ok=True)
        self.local_log_path = os.path.join(local_dir, "security_audit.jsonl")

        self._cloud_log_path: Optional[str] = None
        if cloud_folder:
            cloud_dir = os.path.join(cloud_folder, "TimeLapseCam", "AuditLog", date_folder)
            os.makedirs(cloud_dir, exist_ok=True)
            self._cloud_log_path = os.path.join(cloud_dir, "security_audit.jsonl")

        self._last_hash = "GENESIS"
        self._lock = threading.Lock()
        self._load_last_hash()

    def _load_last_hash(self):
        try:
            if os.path.exists(self.local_log_path):
                with open(self.local_log_path, "r") as f:
                    lines = f.read().strip().split("\n")
                if lines and lines[-1]:
                    entry = json.loads(lines[-1])
                    self._last_hash = entry.get("hash", "GENESIS")
        except Exception:
            pass

    def log(self, event_type: str, message: str):
        with self._lock:
            try:
                timestamp = datetime.now(timezone.utc).isoformat()
                entry = {
                    "timestamp": timestamp,
                    "event_type": event_type,
                    "message": message,
                    "previous_hash": self._last_hash,
                }

                data_to_hash = f"{entry['previous_hash']}|{timestamp}|{event_type}|{message}"
                entry["hash"] = self._compute_sha256(data_to_hash)
                self._last_hash = entry["hash"]

                line = json.dumps(entry) + "\n"

                with open(self.local_log_path, "a") as f:
                    f.write(line)

                if self._cloud_log_path:
                    with open(self._cloud_log_path, "a") as f:
                        f.write(line)

                print(f"[AuditLog] {event_type}: {message} (hash: {entry['hash'][:8]}...)")
            except Exception as ex:
                print(f"[AuditLog] Error: {ex}")

    @staticmethod
    def verify_log(log_file_path: str) -> Tuple[bool, str]:
        try:
            if not os.path.exists(log_file_path):
                return False, "Log file not found"

            with open(log_file_path, "r") as f:
                lines = [l.strip() for l in f.readlines() if l.strip()]

            if not lines:
                return True, "Empty log"

            previous_hash = "GENESIS"
            for i, line in enumerate(lines):
                entry = json.loads(line)

                if entry.get("previous_hash") != previous_hash:
                    return False, f"Line {i+1}: Hash chain broken"

                data_to_hash = (
                    f"{entry['previous_hash']}|{entry['timestamp']}"
                    f"|{entry['event_type']}|{entry['message']}"
                )
                expected = SecurityAuditLog._compute_sha256(data_to_hash)
                if entry.get("hash") != expected:
                    return False, f"Line {i+1}: Entry hash invalid — data was modified"

                previous_hash = entry["hash"]

            return True, f"Log verified: {len(lines)} entries, chain intact ✓"
        except Exception as ex:
            return False, f"Verification error: {ex}"

    @staticmethod
    def _compute_sha256(data: str) -> str:
        return hashlib.sha256(data.encode("utf-8")).hexdigest()
