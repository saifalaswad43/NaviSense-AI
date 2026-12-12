"""Application configuration loaded from environment variables or .env."""

from __future__ import annotations

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for NaviSense AI components."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    google_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"

    yolo_model_path: str = "yolov8n.pt"
    yolo_confidence_threshold: float = 0.35

    whisper_model_size: str = "base"
    whisper_device: str = "cpu"
    whisper_compute_type: str = "int8"

    tts_voice_ar: str = "ar-EG-SalmaNeural"
    tts_voice_en: str = "en-US-AriaNeural"
    tts_rate: str = "+0%"
    tts_volume: str = "+0%"

    outputs_dir: Path = Path("outputs")

    @property
    def has_gemini_key(self) -> bool:
        key = self.google_api_key.strip()
        return bool(key and key != "your_google_api_key_here")


def get_settings() -> Settings:
    """Return a fresh Settings instance."""
    return Settings()
