"""
Settings Helper — JSON key-value store.
Port of SettingsHelper.cs
"""
import json
import os
import threading

_SETTINGS_DIR = os.path.join(os.path.expanduser("~"), ".config", "timelapsecam")
_SETTINGS_FILE = os.path.join(_SETTINGS_DIR, "settings.json")
_lock = threading.Lock()
_cache: dict = {}


def _load():
    global _cache
    try:
        if os.path.exists(_SETTINGS_FILE):
            with open(_SETTINGS_FILE, "r") as f:
                _cache = json.load(f)
    except Exception:
        _cache = {}


def _save():
    try:
        os.makedirs(_SETTINGS_DIR, exist_ok=True)
        with open(_SETTINGS_FILE, "w") as f:
            json.dump(_cache, f, indent=2)
    except Exception:
        pass


# Load on import
_load()


class SettingsHelper:
    @staticmethod
    def get(key: str, default=None):
        with _lock:
            return _cache.get(key, default)

    @staticmethod
    def set(key: str, value):
        with _lock:
            _cache[key] = value
            _save()

    @staticmethod
    def remove(key: str):
        with _lock:
            if key in _cache:
                del _cache[key]
                _save()
