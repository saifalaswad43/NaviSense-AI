"""LangGraph StateGraph orchestrating STT, YOLO perception, Gemini VLM/LLM, Safety, and TTS."""

from __future__ import annotations

from typing import Any, Optional

from langgraph.graph import END, START, StateGraph

from navisense.agent.llm import FallbackReasoner, GeminiReasoner
from navisense.agent.safety import apply_safety_and_uncertainty_checks
from navisense.agent.state import NaviSenseState
from navisense.config import Settings, get_settings
from navisense.perception.yolo_detector import YoloDetector
from navisense.speech.stt import WhisperSTT
from navisense.speech.tts import EdgeTTS, detect_script_language


def build_navisense_graph(
    settings: Optional[Settings] = None,
    stt: Optional[WhisperSTT] = None,
    detector: Optional[YoloDetector] = None,
    reasoner: Optional[Any] = None,
    tts: Optional[EdgeTTS] = None,
):
    """Build and compile the NaviSense AI LangGraph workflow."""
    cfg = settings or get_settings()

    stt_client = stt or WhisperSTT(
        model_size=cfg.whisper_model_size,
        device=cfg.whisper_device,
        compute_type=cfg.whisper_compute_type,
    )
    yolo_client = detector or YoloDetector(
        model_path=cfg.yolo_model_path,
        confidence_threshold=cfg.yolo_confidence_threshold,
    )
    if reasoner is not None:
        llm_client = reasoner
    elif cfg.has_gemini_key:
        llm_client = GeminiReasoner(api_key=cfg.google_api_key, model_name=cfg.gemini_model)
    else:
        llm_client = FallbackReasoner()

    tts_client = tts or EdgeTTS(
        voice_ar=cfg.tts_voice_ar,
        voice_en=cfg.tts_voice_en,
        rate=cfg.tts_rate,
        volume=cfg.tts_volume,
    )

    def stt_node(state: NaviSenseState) -> dict[str, Any]:
        """Branch 1: Transcribe user audio to text when text isn't already provided."""
        existing_text = (state.get("user_text") or "").strip()
        if existing_text:
            lang = state.get("language_hint") or detect_script_language(existing_text)
            return {
                "user_text": existing_text,
                "language_hint": lang,
                "trace": ["stt_node: used direct text input"],
            }

        audio_input = state.get("audio_bytes") or state.get("audio_path")
        if not audio_input:
            return {
                "user_text": "",
                "errors": ["No audio or text question was provided."],
                "trace": ["stt_node: missing audio/text"],
            }

        suffix = state.get("audio_suffix", ".wav")
        text = ""
        result = None
        used_gemini_stt = False
        stt_errors: list[str] = []

        try:
            result = stt_client.transcribe(
                audio_input,
                language=state.get("language_hint"),
                audio_suffix=suffix,
            )
            text = result.text.strip()
        except Exception as exc:
            stt_errors.append(f"STT error: {exc}")

        # Fallback to Gemini audio transcription if local Whisper failed or returned empty.
        if not text and hasattr(llm_client, "transcribe_audio"):
            try:
                raw_bytes = (
                    bytes(audio_input)
                    if isinstance(audio_input, (bytes, bytearray))
                    else Path(audio_input).read_bytes()
                )
                mime_map = {
                    ".wav": "audio/wav",
                    ".mp3": "audio/mp3",
                    ".webm": "audio/webm",
                    ".ogg": "audio/ogg",
                    ".m4a": "audio/mp4",
                    ".mp4": "audio/mp4",
                }
                mime = mime_map.get(suffix.lower(), "audio/wav")
                gem_text = llm_client.transcribe_audio(
                    raw_bytes,
                    mime_type=mime,
                    language_hint=state.get("language_hint") or state.get("ui_lang"),
                )
                if gem_text:
                    text = gem_text
                    if result is not None:
                        result.text = gem_text
                    used_gemini_stt = True
            except Exception as gem_exc:
                stt_errors.append(f"Gemini STT fallback error: {gem_exc}")

        if text:
            detected_lang = detect_script_language(text)
            tag = "gemini-stt" if used_gemini_stt else (result.language if result else detected_lang)
            dur = result.duration_seconds if result else 0.0
            return {
                "transcription": result,
                "user_text": text,
                "language_hint": state.get("language_hint") or detected_lang,
                "trace": [f"stt_node: transcribed ({tag}, {dur}s)"],
            }

        return {
            "transcription": result,
            "user_text": "",
            "errors": stt_errors,
            "trace": ["stt_node: empty or failed"],
        }

    def perception_yolo_node(state: NaviSenseState) -> dict[str, Any]:
        """Branch 2: Run YOLO object detection and monocular spatial estimation on the image."""
        image_input = state.get("image_bytes") or state.get("image_path")
        if not image_input:
            return {
                "perception": None,
                "errors": ["No camera or image input was provided."],
                "trace": ["perception_yolo_node: missing image"],
            }

        try:
            perception = yolo_client.detect(image_input)
            return {
                "perception": perception,
                "trace": [f"perception_yolo_node: detected {len(perception.detections)} object(s)"],
            }
        except Exception as exc:
            return {
                "perception": None,
                "errors": [f"YOLO perception error: {exc}"],
                "trace": ["perception_yolo_node: failed"],
            }

    def orchestrator_node(state: NaviSenseState) -> dict[str, Any]:
        """Coordinate intent classification and decide whether VLM inspection is needed."""
        user_text = (state.get("user_text") or "").strip()
        if not user_text:
            return {
                "intent": "unclear",
                "needs_vlm": False,
                "trace": ["orchestrator_node: empty question -> skipping VLM"],
            }

        perception = state.get("perception")
        intent, needs_vlm = llm_client.classify_intent(user_text, perception)
        allow_vlm = state.get("use_vlm_when_needed", True)
        has_image = bool(state.get("image_bytes") or state.get("image_path"))
        should_call_vlm = bool(needs_vlm and allow_vlm and has_image)
        return {
            "intent": intent,
            "needs_vlm": should_call_vlm,
            "trace": [f"orchestrator_node: intent={intent}, needs_vlm={should_call_vlm}"],
        }

    def vlm_scene_node(state: NaviSenseState) -> dict[str, Any]:
        """Invoke Gemini multimodal VLM for rich scene, color, or text-reading details."""
        image_bytes = state.get("image_bytes")
        if not image_bytes and state.get("image_path"):
            with open(state["image_path"], "rb") as f:
                image_bytes = f.read()

        if not image_bytes:
            return {"vlm_observation": "", "trace": ["vlm_scene_node: no image bytes"]}

        try:
            obs = llm_client.describe_scene_with_vlm(
                image_bytes=image_bytes,
                user_text=state.get("user_text", ""),
                perception=state.get("perception"),
            )
            return {
                "vlm_observation": obs,
                "trace": ["vlm_scene_node: scene analyzed" if obs else "vlm_scene_node: empty output"],
            }
        except Exception as exc:
            return {
                "vlm_observation": "",
                "errors": [f"VLM error: {exc}"],
                "trace": ["vlm_scene_node: failed"],
            }

    def reasoning_node(state: NaviSenseState) -> dict[str, Any]:
        """Generate a concise, grounded draft response from YOLO + VLM + history."""
        try:
            draft = llm_client.generate_answer(
                user_text=state.get("user_text", ""),
                perception=state.get("perception"),
                vlm_observation=state.get("vlm_observation", ""),
                history=state.get("history", []),
                language_hint=state.get("language_hint"),
            )
            return {
                "draft_response": draft,
                "trace": ["reasoning_node: generated draft response"],
            }
        except Exception as exc:
            return {
                "draft_response": "",
                "errors": [f"Reasoning error: {exc}"],
                "trace": ["reasoning_node: failed"],
            }

    def safety_node(state: NaviSenseState) -> dict[str, Any]:
        """Review draft response for uncertainty honesty, safety claims, and TTS clarity."""
        final_text, flags = apply_safety_and_uncertainty_checks(
            draft_response=state.get("draft_response", ""),
            user_text=state.get("user_text", ""),
            perception=state.get("perception"),
            vlm_observation=state.get("vlm_observation", ""),
            language_hint=state.get("language_hint"),
            ui_lang=state.get("ui_lang"),
        )
        history = list(state.get("history", []))
        user_text = (state.get("user_text") or "").strip()
        if user_text:
            history.append({"role": "user", "content": user_text})
        history.append({"role": "assistant", "content": final_text})

        return {
            "final_response": final_text,
            "safety_flags": flags,
            "history": history,
            "trace": [f"safety_node: flags={flags or ['clean']}"],
        }

    def tts_node(state: NaviSenseState) -> dict[str, Any]:
        """Convert the final safety-checked response into spoken MP3 audio."""
        final_text = (state.get("final_response") or "").strip()
        if not final_text:
            return {"output_audio_bytes": None, "trace": ["tts_node: skipped empty text"]}

        try:
            audio_bytes = tts_client.synthesize(
                text=final_text,
                language_hint=state.get("language_hint"),
                rate=state.get("tts_rate") or None,
            )
            return {
                "output_audio_bytes": audio_bytes,
                "trace": [f"tts_node: synthesized {len(audio_bytes)} bytes"],
            }
        except Exception as exc:
            return {
                "output_audio_bytes": None,
                "errors": [f"TTS error: {exc}"],
                "trace": ["tts_node: failed"],
            }

    def _route_after_orchestrator(state: NaviSenseState) -> str:
        if not (state.get("user_text") or "").strip():
            return "safety"
        if state.get("needs_vlm"):
            return "vlm_scene"
        return "reasoning"

    def _route_after_safety(state: NaviSenseState) -> str:
        return "tts" if state.get("enable_tts", True) else "done"

    graph = StateGraph(NaviSenseState)
    graph.add_node("stt_node", stt_node)
    graph.add_node("perception_yolo_node", perception_yolo_node)
    graph.add_node("orchestrator_node", orchestrator_node)
    graph.add_node("vlm_scene_node", vlm_scene_node)
    graph.add_node("reasoning_node", reasoning_node)
    graph.add_node("safety_node", safety_node)
    graph.add_node("tts_node", tts_node)

    # Parallel input branches: Audio -> STT and Image -> YOLO Perception
    graph.add_edge(START, "stt_node")
    graph.add_edge(START, "perception_yolo_node")
    graph.add_edge("stt_node", "orchestrator_node")
    graph.add_edge("perception_yolo_node", "orchestrator_node")

    graph.add_conditional_edges(
        "orchestrator_node",
        _route_after_orchestrator,
        {
            "safety": "safety_node",
            "vlm_scene": "vlm_scene_node",
            "reasoning": "reasoning_node",
        },
    )
    graph.add_edge("vlm_scene_node", "reasoning_node")
    graph.add_edge("reasoning_node", "safety_node")
    graph.add_conditional_edges(
        "safety_node",
        _route_after_safety,
        {
            "tts": "tts_node",
            "done": END,
        },
    )
    graph.add_edge("tts_node", END)

    return graph.compile()
