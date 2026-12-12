"""Speech-to-Text and Text-to-Speech package."""

from navisense.speech.stt import WhisperSTT
from navisense.speech.tts import EdgeTTS, detect_script_language

__all__ = ["WhisperSTT", "EdgeTTS", "detect_script_language"]
