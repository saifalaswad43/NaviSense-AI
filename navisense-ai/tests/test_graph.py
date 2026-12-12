"""End-to-end LangGraph orchestration tests with lightweight stub components."""

import io
from PIL import Image

from navisense.agent.graph import build_navisense_graph
from navisense.agent.llm import FallbackReasoner
from navisense.config import Settings
from navisense.models import PerceptionResult, TranscriptionResult
from navisense.perception.spatial import build_detected_object


class StubSTT:
    def __init__(self, text: str, language: str = "ar"):
        self.text = text
        self.language = language

    def transcribe(self, audio_input, language=None, audio_suffix=".wav") -> TranscriptionResult:
        return TranscriptionResult(
            text=self.text,
            language=self.language,
            language_probability=0.98,
            duration_seconds=1.5,
        )


class StubDetector:
    def detect(self, image_input) -> PerceptionResult:
        det = build_detected_object("chair", 0.90, 50, 200, 220, 450, 640, 480)
        return PerceptionResult(image_width=640, image_height=480, detections=[det])


class StubTTS:
    def synthesize(self, text: str, language_hint=None, output_path=None, rate=None, volume=None) -> bytes:
        return f"FAKE_MP3:{language_hint}:{text}".encode("utf-8")


def _dummy_image_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (640, 480), color=(120, 140, 160)).save(buf, format="JPEG")
    return buf.getvalue()


def test_langgraph_full_pipeline_audio_to_spoken_answer():
    graph = build_navisense_graph(
        settings=Settings(google_api_key=""),
        stt=StubSTT(text="ايه اللي قدامي؟", language="ar"),
        detector=StubDetector(),
        reasoner=FallbackReasoner(),
        tts=StubTTS(),
    )

    result = graph.invoke(
        {
            "image_bytes": _dummy_image_bytes(),
            "audio_bytes": b"RIFF....",
            "audio_suffix": ".wav",
            "user_text": "",
            "enable_tts": True,
            "use_vlm_when_needed": True,
            "history": [],
        }
    )

    assert result["user_text"] == "ايه اللي قدامي؟"
    assert result["language_hint"] == "ar"
    assert len(result["perception"].detections) == 1
    assert "chair" in result["final_response"]
    assert result["output_audio_bytes"].startswith(b"FAKE_MP3:ar:")
    assert len(result["history"]) == 2
    assert any("stt_node" in t for t in result["trace"])
    assert any("perception_yolo_node" in t for t in result["trace"])
    assert any("safety_node" in t for t in result["trace"])
    assert any("tts_node" in t for t in result["trace"])


def test_langgraph_skips_tts_when_disabled():
    graph = build_navisense_graph(
        settings=Settings(google_api_key=""),
        stt=StubSTT(text="unused"),
        detector=StubDetector(),
        reasoner=FallbackReasoner(),
        tts=StubTTS(),
    )

    result = graph.invoke(
        {
            "image_bytes": _dummy_image_bytes(),
            "user_text": "Is there a chair on the left?",
            "enable_tts": False,
            "use_vlm_when_needed": False,
            "history": [],
        }
    )

    assert "chair" in result["final_response"].lower()
    assert result.get("output_audio_bytes") is None
    assert not any("tts_node" in t for t in result["trace"])
