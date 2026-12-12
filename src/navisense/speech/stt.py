"""Speech-to-Text (STT) using Faster-Whisper."""

from __future__ import annotations

import os
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Optional, Union

from navisense.models import TranscriptionResult

AudioInput = Union[str, Path, bytes]


@lru_cache(maxsize=2)
def _load_whisper_model(model_size: str, device: str, compute_type: str):
    """Load and cache the Faster-Whisper model."""
    from faster_whisper import WhisperModel

    return WhisperModel(model_size, device=device, compute_type=compute_type)


class WhisperSTT:
    """Converts spoken user audio into text with language auto-detection."""

    def __init__(
        self,
        model_size: str = "base",
        device: str = "cpu",
        compute_type: str = "int8",
    ):
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type

    def transcribe(
        self,
        audio_input: AudioInput,
        language: Optional[str] = None,
        audio_suffix: str = ".wav",
    ) -> TranscriptionResult:
        """Transcribe an audio file path or raw bytes into text."""
        temp_path: Optional[Path] = None
        try:
            if isinstance(audio_input, (bytes, bytearray)):
                fd, raw_name = tempfile.mkstemp(suffix=audio_suffix)
                os.close(fd)
                temp_path = Path(raw_name)
                temp_path.write_bytes(bytes(audio_input))
                source_path = str(temp_path)
            elif isinstance(audio_input, (str, Path)):
                source_path = str(audio_input)
            else:
                raise TypeError(f"Unsupported audio input type: {type(audio_input)!r}")

            model = _load_whisper_model(self.model_size, self.device, self.compute_type)
            segments, info = model.transcribe(
                source_path,
                language=language,
                vad_filter=True,
                beam_size=5,
            )
            text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()

            # Retry without Silero VAD if VAD stripped short or quiet mic speech.
            if not text:
                segments, info = model.transcribe(
                    source_path,
                    language=language,
                    vad_filter=False,
                    beam_size=5,
                )
                text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()

            return TranscriptionResult(
                text=text,
                language=getattr(info, "language", language or "en") or "en",
                language_probability=round(float(getattr(info, "language_probability", 0.0)), 3),
                duration_seconds=round(float(getattr(info, "duration", 0.0)), 2),
            )
        finally:
            if temp_path and temp_path.exists():
                temp_path.unlink(missing_ok=True)
