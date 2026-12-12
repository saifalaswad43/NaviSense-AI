"""Speech-to-Text (STT) using Faster-Whisper with pure-WAV & PyAV audio normalization."""

from __future__ import annotations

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


def _decode_wav_stdlib(source_path: str) -> Optional[tuple[np.ndarray, int]]:
    """Decode standard PCM WAV using Python's built-in wave module (no PyAV needed)."""
    try:
        with wave.open(source_path, "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            rate = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        if sampwidth == 2:
            arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sampwidth == 4:
            arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        elif sampwidth == 1:
            arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        else:
            return None
        if channels > 1:
            arr = arr.reshape(-1, channels).mean(axis=1)
        if rate != 16000 and arr.size > 0:
            duration = arr.size / float(rate)
            new_len = max(1, int(round(duration * 16000)))
            x_old = np.linspace(0.0, 1.0, num=arr.size, endpoint=False)
            x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
            arr = np.interp(x_new, x_old, arr).astype(np.float32)
        return arr.astype(np.float32), 16000
    except Exception:
        return None


def _load_and_normalize_audio(source_path: str) -> tuple[Optional[np.ndarray], float, float]:
    """Decode audio into normalized 16kHz mono float32 samples.

    Passing numpy arrays directly to Faster-Whisper avoids `av.open(..., metadata_errors=...)`
    incompatibility across PyAV versions.
    """
    samples: Optional[np.ndarray] = None
    if source_path.lower().endswith(".wav"):
        wav_res = _decode_wav_stdlib(source_path)
        if wav_res is not None:
            samples, _ = wav_res

    if samples is None:
        try:
            import av

            container = av.open(source_path)
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                container.close()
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
            if chunks:
                samples = np.concatenate(chunks)
        except Exception as exc:
            log.warning("PyAV audio decode failed: %s", exc)
            return None, 1.0, 0.0

    if samples is None or samples.size == 0:
        return None, 0.0, 0.0

    duration = float(len(samples) / 16000.0)
    peak = float(np.max(np.abs(samples)))
    if peak < 1e-4:
        return None, peak, duration

    # Boost quiet microphone captures so Whisper receives clear speech levels.
    if peak < 0.65:
        gain = min(30.0, 0.75 / peak)
        samples = np.clip(samples * gain, -1.0, 1.0).astype(np.float32)

    return samples, peak, duration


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

            samples, peak, approx_dur = _load_and_normalize_audio(source_path)
            if peak < 1e-4 and samples is None and approx_dur > 0.0:
                log.info("STT skipped: audio signal is silent (peak=%.6f, dur=%.2fs)", peak, approx_dur)
                return TranscriptionResult(
                    text="",
                    language=language or "ar",
                    language_probability=0.0,
                    duration_seconds=round(approx_dur, 2),
                )

            audio_target: Union[np.ndarray, str] = samples if samples is not None else source_path
            model = _load_whisper_model(self.model_size, self.device, self.compute_type)
            segments, info = model.transcribe(
                audio_target,
                language=language,
                vad_filter=True,
                beam_size=5,
            )
            text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()

            # Retry without Silero VAD if VAD stripped short or quiet mic speech.
            if not text:
                segments, info = model.transcribe(
                    audio_target,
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
