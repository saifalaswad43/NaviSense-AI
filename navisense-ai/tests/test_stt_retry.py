"""Tests for WhisperSTT VAD-fallback retry behavior."""

from types import SimpleNamespace

from navisense.speech import stt as stt_module


class _FakeSegment:
    def __init__(self, text: str):
        self.text = text


class _FakeModel:
    def __init__(self):
        self.calls: list[bool] = []

    def transcribe(self, source_path, language=None, vad_filter=True, beam_size=5):
        self.calls.append(vad_filter)
        info = SimpleNamespace(language="ar", language_probability=0.95, duration=1.2)
        if vad_filter:
            return [], info
        return [_FakeSegment("إيه اللي قدامي؟")], info


def test_whisper_stt_retries_without_vad_when_first_pass_is_empty(monkeypatch):
    fake_model = _FakeModel()
    monkeypatch.setattr(stt_module, "_load_whisper_model", lambda *a, **k: fake_model)

    client = stt_module.WhisperSTT()
    res = client.transcribe(b"RIFF....", audio_suffix=".wav")

    assert fake_model.calls == [True, False]
    assert res.text == "إيه اللي قدامي؟"
    assert res.language == "ar"
