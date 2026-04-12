"""
Camera Service — OpenCV-based camera capture.
Port of CameraService.cs (WinRT MediaCapture → cv2.VideoCapture)
"""
import cv2
import glob
import os
import threading
import time
from typing import Callable, List, Optional, Tuple

import numpy as np


class CameraDevice:
    def __init__(self, index: int, name: str):
        self.index = index
        self.name = name

    def __repr__(self):
        return f"CameraDevice({self.index}, {self.name!r})"


class CameraService:
    def __init__(self):
        self._capture: Optional[cv2.VideoCapture] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._frame_callback: Optional[Callable[[np.ndarray], None]] = None
        self._lock = threading.Lock()
        self._current_device_index: int = -1
        self._latest_frame: Optional[np.ndarray] = None

    @staticmethod
    def get_available_cameras() -> List[CameraDevice]:
        """Enumerate available video devices on Linux."""
        devices = []

        # Method 1: Scan /dev/video* (Linux-specific)
        video_devs = sorted(glob.glob("/dev/video*"))
        seen_indices = set()
        for dev in video_devs:
            try:
                idx = int(dev.replace("/dev/video", ""))
                if idx in seen_indices:
                    continue
                seen_indices.add(idx)

                # Try to read the device name from sysfs
                name = f"Camera {idx}"
                sysfs_name = f"/sys/class/video4linux/video{idx}/name"
                if os.path.exists(sysfs_name):
                    with open(sysfs_name, "r") as f:
                        name = f.read().strip()

                # Quick open test to see if it's a real capture device
                cap = cv2.VideoCapture(idx)
                if cap.isOpened():
                    devices.append(CameraDevice(idx, name))
                    cap.release()
            except Exception:
                continue

        # Fallback: if no /dev/video* found, probe indices 0-4
        if not devices:
            for idx in range(5):
                try:
                    cap = cv2.VideoCapture(idx)
                    if cap.isOpened():
                        devices.append(CameraDevice(idx, f"Camera {idx}"))
                        cap.release()
                except Exception:
                    continue

        return devices

    def initialize(self, device_index: int = 0):
        """Open a camera device."""
        with self._lock:
            if self._capture is not None:
                self._capture.release()

            self._capture = cv2.VideoCapture(device_index)
            if not self._capture.isOpened():
                raise RuntimeError(f"Could not open camera at index {device_index}")

            self._current_device_index = device_index

            # Set reasonable defaults
            self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    @property
    def frame_size(self) -> Tuple[int, int]:
        """Returns (width, height) of current capture."""
        if self._capture and self._capture.isOpened():
            w = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            return w, h
        return 0, 0

    @property
    def latest_frame(self) -> Optional[np.ndarray]:
        return self._latest_frame

    def start_preview(self, callback: Optional[Callable[[np.ndarray], None]] = None):
        """Start capturing frames in a background thread."""
        if self._running:
            return
        self._frame_callback = callback
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    def stop_preview(self):
        """Stop background capture."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=3)
            self._thread = None

    def _capture_loop(self):
        """Background thread: read frames and invoke callback.

        Includes automatic reconnection if the camera feed is lost
        (e.g. USB hub EMI disconnect). After ~10 sec of failed reads,
        releases and re-opens the camera device.
        """
        consecutive_failures = 0
        reconnect_attempts = 0
        MAX_FAILURES_BEFORE_RECONNECT = 300  # ~10 sec at 30fps

        while self._running:
            with self._lock:
                if self._capture is None or not self._capture.isOpened():
                    # Camera gone — try to reconnect if we know the device
                    if self._current_device_index >= 0:
                        print(f"[Camera] Device closed, attempting reconnect...")
                        try:
                            self._capture = cv2.VideoCapture(self._current_device_index)
                            if self._capture.isOpened():
                                self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                                self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                                print(f"[Camera] Reconnected to device {self._current_device_index}")
                                reconnect_attempts = 0
                                consecutive_failures = 0
                                continue
                        except Exception as ex:
                            print(f"[Camera] Reconnect error: {ex}")
                    break

                ret, frame = self._capture.read()

            if ret and frame is not None:
                consecutive_failures = 0
                reconnect_attempts = 0
                self._latest_frame = frame
                if self._frame_callback:
                    try:
                        self._frame_callback(frame)
                    except Exception as ex:
                        print(f"[Camera] Callback error: {ex}")
            else:
                consecutive_failures += 1
                if consecutive_failures >= MAX_FAILURES_BEFORE_RECONNECT:
                    reconnect_attempts += 1
                    backoff = min(2 ** reconnect_attempts, 30)
                    print(f"[Camera] Lost camera feed ({consecutive_failures} failures), "
                          f"reconnect attempt {reconnect_attempts} in {backoff}s...")
                    with self._lock:
                        if self._capture:
                            self._capture.release()
                        time.sleep(backoff)
                        try:
                            self._capture = cv2.VideoCapture(self._current_device_index)
                            if self._capture.isOpened():
                                self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                                self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                                print(f"[Camera] Reconnected successfully")
                                consecutive_failures = 0
                            else:
                                print(f"[Camera] Reconnect failed, will retry")
                        except Exception as ex:
                            print(f"[Camera] Reconnect error: {ex}")
                            consecutive_failures = 0  # Reset to retry after backoff
                else:
                    time.sleep(0.01)

            # Target ~30 fps capture
            time.sleep(0.033)

    def read_frame(self) -> Optional[np.ndarray]:
        """Read a single frame (synchronous)."""
        with self._lock:
            if self._capture is None or not self._capture.isOpened():
                return None
            ret, frame = self._capture.read()
            if ret:
                self._latest_frame = frame
                return frame
        return None

    def release(self):
        """Release the camera."""
        self.stop_preview()
        with self._lock:
            if self._capture:
                self._capture.release()
                self._capture = None
