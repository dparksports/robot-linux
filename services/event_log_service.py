"""
Event Log Service — JSON event list alongside each recording.
Port of EventLogService.cs
"""
import json
import os
import threading
from dataclasses import dataclass, field, asdict
from typing import List, Optional


@dataclass
class EventItem:
    timestamp_sec: float = 0.0  # seconds from start
    type: str = ""
    description: str = ""

    @property
    def timestamp_display(self) -> str:
        m, s = divmod(int(self.timestamp_sec), 60)
        h, m = divmod(m, 60)
        return f"{h:02d}:{m:02d}:{s:02d}"


class EventLogService:
    def __init__(self):
        self._log_file_path: str = ""
        self._events: List[EventItem] = []
        self._lock = threading.Lock()

    def initialize(self, video_file_path: str):
        base, _ = os.path.splitext(video_file_path)
        self._log_file_path = base + ".json"
        with self._lock:
            self._events.clear()

    def log_event(self, event_type: str, description: str, timestamp_sec: float):
        item = EventItem(
            timestamp_sec=timestamp_sec,
            type=event_type,
            description=description,
        )
        with self._lock:
            self._events.append(item)
        self._save_log()

    def _save_log(self):
        try:
            with self._lock:
                snapshot = list(self._events)
            data = [asdict(e) for e in snapshot]
            with open(self._log_file_path, "w") as f:
                json.dump(data, f, indent=2)
        except Exception as ex:
            print(f"[EventLog] Save error: {ex}")

    @staticmethod
    def load_log(json_path: str) -> List[EventItem]:
        if not os.path.exists(json_path):
            return []
        try:
            with open(json_path, "r") as f:
                data = json.load(f)
            return [EventItem(**d) for d in data]
        except Exception:
            return []
