"""
Transcription Service — Whisper-based audio/video transcription.
Port of TranscriptionService.cs (Whisper.net → faster-whisper)

Uses faster-whisper (CTranslate2) for GPU-accelerated transcription.
Falls back to CPU if CUDA is unavailable.
"""
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, List, Optional, Tuple

try:
    from faster_whisper import WhisperModel
except ImportError:
    WhisperModel = None


AVAILABLE_MODELS = ["tiny", "base", "small", "medium", "large-v2"]


@dataclass
class TranscriptInfo:
    file_path: str = ""
    model_name: str = ""
    created_date: str = ""


@dataclass
class TranscriptSegment:
    start: float = 0.0  # seconds
    end: float = 0.0
    text: str = ""

    @property
    def time_label(self) -> str:
        def fmt(t):
            m, s = divmod(int(t), 60)
            h, m = divmod(m, 60)
            return f"{h:02d}:{m:02d}:{s:02d}"
        return f"{fmt(self.start)} → {fmt(self.end)}"


class TranscriptionService:
    def __init__(self):
        self._progress_callback: Optional[Callable[[str], None]] = None

    @property
    def progress_callback(self) -> Optional[Callable[[str], None]]:
        return self._progress_callback

    @progress_callback.setter
    def progress_callback(self, cb: Optional[Callable[[str], None]]):
        self._progress_callback = cb

    def _report(self, msg: str):
        print(f"[Transcribe] {msg}")
        if self._progress_callback:
            self._progress_callback(msg)

    def transcribe(self, media_file_path: str, model: str = "base") -> Optional[str]:
        """
        Transcribe audio from a media file using faster-whisper.
        Returns path to the transcript file, or None on failure.
        """
        if WhisperModel is None:
            self._report("faster-whisper not installed. Run: pip install faster-whisper")
            return None

        if not os.path.exists(media_file_path):
            self._report(f"File not found: {media_file_path}")
            return None

        dir_path = os.path.dirname(media_file_path) or "."
        base_name = os.path.splitext(os.path.basename(media_file_path))[0]
        transcript_name = f"{base_name}_transcript_{model}.txt"
        transcript_path = os.path.join(dir_path, transcript_name)

        # Step 1: Extract audio to 16kHz mono WAV if needed
        audio_path = media_file_path
        temp_audio = False
        ext = os.path.splitext(media_file_path)[1].lower()

        if ext != ".wav":
            self._report("Extracting audio...")
            if not self.ensure_ffmpeg():
                return None
            audio_path = os.path.join("/tmp", f"whisper_{base_name}_{os.getpid()}.wav")
            if not self._extract_audio(media_file_path, audio_path):
                self._report("Failed to extract audio.")
                return None
            temp_audio = True

        try:
            # Step 2: Load model and transcribe
            self._report(f"Loading Whisper model '{model}'...")
            device = "cuda" if self._cuda_available() else "cpu"
            compute_type = "float16" if device == "cuda" else "int8"

            whisper_model = WhisperModel(model, device=device, compute_type=compute_type)

            self._report(f"Transcribing with '{model}' on {device}...")
            segments_iter, info = whisper_model.transcribe(audio_path, language=None)

            lines = []
            for seg in segments_iter:
                def fmt(t):
                    m, s = divmod(int(t), 60)
                    h, m = divmod(m, 60)
                    return f"{h:02d}:{m:02d}:{s:02d}"
                line = f"[{fmt(seg.start)} --> {fmt(seg.end)}] {seg.text.strip()}"
                lines.append(line)

            if not lines:
                self._report("No speech detected.")
                return None

            # Step 3: Write transcript
            header = f"[Transcribed with Whisper model: {model}, Date: {datetime.now():%Y-%m-%d %H:%M:%S}]"
            content = f"{header}\n\n" + "\n".join(lines)
            with open(transcript_path, "w") as f:
                f.write(content)

            self._report(f"✅ Saved: {transcript_name}")
            return transcript_path

        except Exception as ex:
            self._report(f"Error: {ex}")
            return None
        finally:
            if temp_audio and os.path.exists(audio_path):
                try:
                    os.remove(audio_path)
                except Exception:
                    pass

    @staticmethod
    def ensure_ffmpeg() -> bool:
        """Check if ffmpeg is available."""
        return shutil.which("ffmpeg") is not None

    @staticmethod
    def get_ffmpeg_path() -> str:
        return shutil.which("ffmpeg") or "ffmpeg"

    def _extract_audio(self, video_path: str, output_wav: str) -> bool:
        """Extract audio to 16kHz mono WAV using ffmpeg."""
        try:
            ffmpeg = self.get_ffmpeg_path()
            cmd = [
                ffmpeg, "-i", video_path,
                "-vn", "-acodec", "pcm_s16le",
                "-ar", "16000", "-ac", "1",
                "-y", output_wav,
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            if result.returncode != 0:
                last_line = result.stderr.strip().split("\n")[-1] if result.stderr else "Unknown error"
                self._report(f"ffmpeg error: {last_line}")
                return False
            return os.path.exists(output_wav)
        except Exception as ex:
            self._report(f"ffmpeg error: {ex}")
            return False

    @staticmethod
    def _cuda_available() -> bool:
        try:
            import torch
            return torch.cuda.is_available()
        except ImportError:
            return False

    @staticmethod
    def find_transcripts(media_file_path: str) -> List[TranscriptInfo]:
        """Find all transcript files for a given recording."""
        results = []
        dir_path = os.path.dirname(media_file_path) or "."
        base_name = os.path.splitext(os.path.basename(media_file_path))[0]
        pattern = f"{base_name}_transcript_"

        if not os.path.isdir(dir_path):
            return results

        for fname in os.listdir(dir_path):
            if fname.startswith(pattern) and fname.endswith(".txt"):
                fpath = os.path.join(dir_path, fname)
                model_name = fname[len(pattern):-4]  # strip prefix and .txt
                results.append(TranscriptInfo(
                    file_path=fpath,
                    model_name=model_name,
                    created_date=datetime.fromtimestamp(os.path.getctime(fpath)).strftime("%Y-%m-%d %H:%M"),
                ))

        return results

    @staticmethod
    def read_transcript(transcript_path: str) -> str:
        if not os.path.exists(transcript_path):
            return ""
        with open(transcript_path, "r") as f:
            return f.read()

    @staticmethod
    def parse_segments(transcript_text: str) -> List[TranscriptSegment]:
        """Parse transcript text into structured segments."""
        segments = []
        if not transcript_text:
            return segments

        pattern = re.compile(r"\[(\d{2}:\d{2}:\d{2})\s*-->\s*(\d{2}:\d{2}:\d{2})\]\s*(.*)")

        for line in transcript_text.split("\n"):
            match = pattern.match(line)
            if match:
                start_str, end_str, text = match.groups()

                def parse_ts(s):
                    parts = s.split(":")
                    return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])

                text = text.strip()
                if text:
                    segments.append(TranscriptSegment(
                        start=float(parse_ts(start_str)),
                        end=float(parse_ts(end_str)),
                        text=text,
                    ))

        return segments
