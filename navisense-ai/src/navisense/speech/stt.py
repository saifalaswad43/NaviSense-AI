"""Speech-to-Text (STT) using Faster-Whisper with audio peak normalization."""

from __future__ import annotations

import io
import logging
import os
import tempfile
import wave
from functools import lru_cache
from pathlib import Path
from typing import Optional, Union

import numpy as np

from navisense.models import TranscriptionResult

AudioInput = Union[str, Path, bytes]
log = logging.getLogger("navisense.stt")


@lru_cache(maxsize=2)
def _load_whisper_model(model_size: str, device: str, compute_type: str):
    """Load and cache the Faster-Whisper model."""
    from faster_whisper import WhisperModel

    return WhisperModel(model_size, device=device, compute_type=compute_type)


def _normalize_audio_to_16k_wav(source_path: str) -> tuple[Optional[Path], float, float]:
    """Decode any audio file via PyAV, normalize quiet mic gain, and write 16kHz mono WAV.

    Returns (normalized_wav_path_or_None, peak_amplitude, duration_seconds).
    """
    try:
        import av

        container = av.open(source_path)
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            return None, 0.0, 0.0
        stream = audio_streams[0]
        resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
        chunks: list[np.ndarray] = []
        for packet in container.demux(stream):
            for frame in packet.decode():
                for resampled in resampler.resample(frame):
                    arr = resampled.to_ndarray().reshape(-1).astype(np.float32)
                    if arr.size:
                        chunks.append(arr)
        container.close()

        if not chunks:
            return None, 0.0, 0.0
        samples = np.concatenate(chunks)
        duration = float(len(samples) / 16000.0)
        peak = float(np.max(np.abs(samples)))
        if peak < 1e-4:
            return None, peak, duration

        # Boost quiet microphone captures so Whisper receives clear speech levels.
        if peak < 0.65:
            gain = min(30.0, 0.75 / peak)
            samples = np.clip(samples * gain, -1.0, 1.0)

        int16_samples = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
        fd, norm_name = tempfile.mkstemp(suffix="_norm.wav")
        os.close(fd)
        norm_path = Path(norm_name)
        with wave.open(str(norm_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(int16_samples.tobytes())
        return norm_path, peak, duration
    except Exception as exc:
        log.warning("Audio normalization skipped: %s", exc)
        return None, 1.0, 0.0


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
        norm_path: Optional[Path] = None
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

            norm_path, peak, approx_dur = _normalize_audio_to_16k_wav(source_path)
            if peak < 1e-4 and norm_path is None and approx_dur > 0.0:
                log.info("STT skipped: audio signal is silent (peak=%.6f, dur=%.2fs)", peak, approx_dur)
                return TranscriptionResult(
                    text="",
                    language=language or "ar",
                    language_probability=0.0,
                    duration_seconds=round(approx_dur, 2),
                )

            infer_path = str(norm_path) if norm_path is not None else source_path
            model = _load_whisper_model(self.model_size, self.device, self.compute_type)
            segments, info = model.transcribe(
                infer_path,
                language=language,
                vad_filter=True,
                beam_size=5,
            )
            text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()

            # Retry without Silero VAD if VAD stripped short or quiet mic speech.
            if not text:
                segments, info = model.transcribe(
                    infer_path,
                    language=language,
                    vad_filter=False,
                    beam_size=5,
                )
                text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()

            dur = round(float(getattr(info, "duration", approx_dur) or approx_dur), 2)
            det_lang = getattr(info, "language", language or "en") or "en"
            log.info("STT result: lang=%s dur=%.2fs peak=%.4f text=%r", det_lang, dur, peak, text)
            return TranscriptionResult(
                text=text,
                language=det_lang,
                language_probability=round(float(getattr(info, "language_probability", 0.0)), 3),
                duration_seconds=dur,
            )
        finally:
            if temp_path and temp_path.exists():
                temp_path.unlink(missing_ok=True)
            if norm_path and norm_path.exists():
                norm_path.unlink(missing_ok=True)
