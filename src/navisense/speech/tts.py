"""Text-to-Speech (TTS) using Edge-TTS with Arabic & English voice selection."""

from __future__ import annotations

import asyncio
import concurrent.futures
import re
from pathlib import Path
from typing import Optional

ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF]")


def detect_script_language(text: str) -> str:
    """Return 'ar' if text contains Arabic characters, otherwise 'en'."""
    return "ar" if ARABIC_CHAR_RE.search(text or "") else "en"


def _run_coro_sync(coro):
    """Run an async coroutine safely whether or not an event loop is already active."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


class EdgeTTS:
    """Converts NaviSense AI text answers into spoken MP3 audio."""

    def __init__(
        self,
        voice_ar: str = "ar-EG-SalmaNeural",
        voice_en: str = "en-US-AriaNeural",
        rate: str = "+0%",
        volume: str = "+0%",
    ):
        self.voice_ar = voice_ar
        self.voice_en = voice_en
        self.rate = rate
        self.volume = volume

    def select_voice(self, text: str, language_hint: Optional[str] = None) -> str:
        """Choose the voice matching Arabic or English text."""
        lang = language_hint if language_hint in {"ar", "en"} else detect_script_language(text)
        return self.voice_ar if lang == "ar" else self.voice_en

    async def synthesize_async(
        self,
        text: str,
        language_hint: Optional[str] = None,
        rate: Optional[str] = None,
        volume: Optional[str] = None,
    ) -> bytes:
        """Synthesize spoken MP3 audio bytes asynchronously."""
        import edge_tts

        clean_text = (text or "").strip()
        if not clean_text:
            return b""

        voice = self.select_voice(clean_text, language_hint=language_hint)
        communicate = edge_tts.Communicate(
            text=clean_text,
            voice=voice,
            rate=rate or self.rate,
            volume=volume or self.volume,
        )
        chunks: list[bytes] = []
        async for message in communicate.stream():
            if message["type"] == "audio":
                chunks.append(message["data"])
        return b"".join(chunks)

    def synthesize(
        self,
        text: str,
        language_hint: Optional[str] = None,
        output_path: Optional[Path] = None,
        rate: Optional[str] = None,
        volume: Optional[str] = None,
    ) -> bytes:
        """Synthesize spoken MP3 audio bytes synchronously and optionally write to disk."""
        audio_bytes = _run_coro_sync(
            self.synthesize_async(
                text=text,
                language_hint=language_hint,
                rate=rate,
                volume=volume,
            )
        )
        if output_path is not None and audio_bytes:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(audio_bytes)
        return audio_bytes
