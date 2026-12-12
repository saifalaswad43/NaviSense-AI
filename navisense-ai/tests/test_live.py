"""Tests for live camera + microphone audio encoding helpers."""

import io
import wave
import numpy as np

from navisense.live import pcm_float32_to_wav_bytes


def test_pcm_float32_to_wav_bytes_produces_valid_mono_16khz_wav():
    # 0.5 seconds of a 440Hz sine wave
    sr = 16000
    t = np.linspace(0, 0.5, int(sr * 0.5), endpoint=False, dtype=np.float32)
    samples = 0.25 * np.sin(2 * np.pi * 440.0 * t).astype(np.float32)

    wav_bytes = pcm_float32_to_wav_bytes(samples, sample_rate=sr)
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == sr
        assert wf.getnframes() == len(samples)
