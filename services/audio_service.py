"""
Audio Service — PyAudio-based microphone recording + level detection.
Port of AudioService.cs (NAudio WASAPI → PyAudio)
"""
import os
import struct
import threading
import time
import wave
from typing import Callable, List, Optional

try:
    import pyaudio
except ImportError:
    pyaudio = None  # Graceful degradation if not installed


class AudioService:
    RATE = 44100
    CHANNELS = 1
    FORMAT_WIDTH = 2  # 16-bit PCM = 2 bytes per sample
    CHUNK = 1024

    def __init__(self):
        self._pa: Optional["pyaudio.PyAudio"] = None
        self._stream = None
        self._writer: Optional[wave.Wave_write] = None
        self._is_recording = False
        self._thread: Optional[threading.Thread] = None
        self._level_callback: Optional[Callable[[float], None]] = None
        self._on_chunk_rotated: Optional[Callable[[str], None]] = None
        self._output_path_base = ""
        self._chunk_index = 1
        self._bytes_written = 0
        # 1.5 GB = ~4.96 hours of 44.1kHz 16-bit mono audio (well below 4GB WAV limit)
        self._MAX_BYTES = int(1.5 * 1024 * 1024 * 1024)

    @staticmethod
    def get_input_devices() -> List[str]:
        """List available audio input devices."""
        if pyaudio is None:
            return ["(pyaudio not installed)"]
        pa = pyaudio.PyAudio()
        devices = []
        for i in range(pa.get_device_count()):
            info = pa.get_device_info_by_index(i)
            if info.get("maxInputChannels", 0) > 0:
                devices.append(info["name"])
        pa.terminate()
        return devices

    def start_recording(
        self,
        output_path_base: str,
        device_name: Optional[str] = None,
        level_callback: Optional[Callable[[float], None]] = None,
        on_chunk_rotated: Optional[Callable[[str], None]] = None,
    ):
        """Start recording audio to a WAV file."""
        if pyaudio is None:
            raise RuntimeError("pyaudio is not installed. Run: pip install pyaudio")

        if self._is_recording:
            self.stop_recording()

        self._level_callback = level_callback
        self._on_chunk_rotated = on_chunk_rotated
        self._output_path_base = output_path_base
        self._chunk_index = 1
        self._bytes_written = 0
        self._pa = pyaudio.PyAudio()

        # Find device index
        device_index = None
        if device_name:
            for i in range(self._pa.get_device_count()):
                info = self._pa.get_device_info_by_index(i)
                if info["name"] == device_name and info.get("maxInputChannels", 0) > 0:
                    device_index = i
                    break

        # Ensure output directory exists
        out_dir = os.path.dirname(output_path_base)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        # Open initial WAV writer
        self._open_new_writer()

        # Open audio stream
        fmt = pyaudio.paInt16
        kwargs = {
            "format": fmt,
            "channels": self.CHANNELS,
            "rate": self.RATE,
            "input": True,
            "frames_per_buffer": self.CHUNK,
        }
        if device_index is not None:
            kwargs["input_device_index"] = device_index

        self._stream = self._pa.open(**kwargs)
        self._is_recording = True
        self._thread = threading.Thread(target=self._record_loop, daemon=True)
        self._thread.start()

    def _open_new_writer(self):
        """Close current wave file and open a new chunk."""
        if self._writer:
            try:
                self._writer.close()
            except Exception:
                pass

        base, ext = os.path.splitext(self._output_path_base)
        chunk_path = f"{base}_part{self._chunk_index:03d}{ext}"
        
        self._writer = wave.open(chunk_path, "wb")
        self._writer.setnchannels(self.CHANNELS)
        self._writer.setsampwidth(self.FORMAT_WIDTH)
        self._writer.setframerate(self.RATE)
        self._bytes_written = 0

        print(f"[Audio] Started chunk {self._chunk_index}: {os.path.basename(chunk_path)}")
        
        if self._on_chunk_rotated:
            try:
                self._on_chunk_rotated(chunk_path)
            except Exception as ex:
                print(f"[Audio] Notification callback error: {ex}")
                
        self._chunk_index += 1

    def _record_loop(self):
        """Background thread: read audio chunks, write to WAV, compute level."""
        while self._is_recording:
            try:
                data = self._stream.read(self.CHUNK, exception_on_overflow=False)
                if self._writer:
                    self._writer.writeframes(data)
                    self._bytes_written += len(data)

                    # Seamlessly rotate chunks if we exceed rotation limits
                    if self._bytes_written >= self._MAX_BYTES:
                        self._open_new_writer()

                # Compute peak audio level (0.0 to 1.0)
                if self._level_callback:
                    samples = struct.unpack(f"<{self.CHUNK}h", data)
                    peak = max(abs(s) for s in samples) / 32768.0
                    self._level_callback(peak)
            except Exception as ex:
                print(f"[Audio] Record error: {ex}")
                break

    @property
    def is_recording(self) -> bool:
        return self._is_recording

    def stop_recording(self):
        """Stop recording and finalize the WAV file."""
        self._is_recording = False
        if self._thread:
            self._thread.join(timeout=3)
            self._thread = None

        if self._stream:
            try:
                self._stream.stop_stream()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

        if self._writer:
            try:
                self._writer.close()
            except Exception:
                pass
            self._writer = None

        if self._pa:
            try:
                self._pa.terminate()
            except Exception:
                pass
            self._pa = None

    def dispose(self):
        self.stop_recording()
