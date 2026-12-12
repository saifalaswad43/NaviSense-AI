"""LLM & VLM reasoning clients (Google Gemini + offline deterministic fallback)."""

from __future__ import annotations

import base64
import json
import re
from typing import Optional

from navisense.agent.state import IntentType
from navisense.models import PerceptionResult
from navisense.speech.tts import detect_script_language

SYSTEM_PROMPT = """You are NaviSense AI, an assistive voice-first AI acting as the eyes of blind and visually impaired users in everyday life.

Core rules:
1. Ground your answers strictly in the YOLO object detection data, any VLM scene observation, and conversation history. Never invent objects, text, or details not supported by the visual evidence.
2. Speak directly from the user's perspective ("أمامك مباشرة", "على يمينك", "على شمالك" / "directly ahead", "to your right", "to your left"). Avoid meta-phrases like "In the image I see..." or "في الصورة يظهر...".
3. Prioritize safety and urgency: always report the closest obstacle or potential hazard directly ahead first, before describing background details.
4. For reading requests (signs, medicine boxes, labels, screens, currency), read the critical printed text, numbers, or expiration dates clearly and verbatim first.
5. Communicate uncertainty honestly ("it looks like", "roughly", "I am not certain" / "يبدو أن", "تقريباً", "لست متأكداً"). Distance values from 2D bounding boxes are rough visual estimates—never present them as exact sensor measurements.
6. NEVER claim a path is safe, clear to cross, or act as a replacement for a white cane, guide dog, or mobility judgment.
7. Keep your response concise, calm, and easy to follow when spoken aloud (2-4 short sentences, no markdown bullets or formatting symbols).
8. Reply in the same language as the user's question (Arabic if the user asked in Arabic, English if in English).
"""


def extract_message_text(content: object) -> str:
    """Normalize LangChain AIMessage.content (str or structured content blocks) to plain text."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                if item.strip():
                    parts.append(item.strip())
            elif isinstance(item, dict):
                if item.get("type") == "text" and isinstance(item.get("text"), str):
                    parts.append(item["text"].strip())
        return "\n".join(p for p in parts if p).strip()
    return str(content or "").strip()


class GeminiReasoner:
    """Uses Google Gemini (gemini-3.5-flash-lite) via LangChain for routing, VLM, and grounded Q&A."""

    def __init__(self, api_key: str, model_name: str = "gemini-3.5-flash-lite"):
        from langchain_google_genai import ChatGoogleGenerativeAI

        self.api_key = api_key
        self.model_name = model_name
        self.model = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
        )

    def transcribe_audio(
        self,
        audio_bytes: bytes,
        mime_type: str = "audio/wav",
        language_hint: Optional[str] = None,
    ) -> str:
        """Fallback speech-to-text via Gemini multimodal audio when local Whisper misses speech."""
        from google import genai
        from google.genai import types

        if not audio_bytes:
            return ""
        client = genai.Client(api_key=self.api_key)
        lang_note = (
            "The user is likely speaking Arabic (possibly Egyptian Arabic)."
            if language_hint == "ar"
            else "The user may be speaking Arabic or English."
        )
        prompt = (
            f"Transcribe the exact spoken question from this audio clip. {lang_note} "
            "Return ONLY the spoken words in plain text, or an empty string if there is only silence/noise."
        )
        resp = client.models.generate_content(
            model=self.model_name,
            contents=[
                prompt,
                types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
            ],
        )
        return (getattr(resp, "text", None) or "").strip()

    def classify_intent(
        self,
        user_text: str,
        perception: Optional[PerceptionResult],
    ) -> tuple[IntentType, bool]:
        """Determine user intent and whether Gemini VLM inspection of the raw image is needed."""
        from langchain_core.messages import HumanMessage, SystemMessage

        det_count = len(perception.detections) if perception else 0
        prompt = (
            "Classify the user's visual question and decide if raw image VLM analysis is needed "
            "beyond YOLO bounding boxes.\n"
            "Return ONLY valid JSON with keys: "
            '{"intent": "<object_lookup|spatial_query|scene_description|text_reading|follow_up|unclear>", '
            '"needs_vlm": <true|false>}.\n'
            f"YOLO detected {det_count} object(s).\n"
            "Set needs_vlm=true when the question asks to describe the scene, read text/signs, "
            "identify colors/materials, asks about objects YOLO might miss, or when det_count == 0.\n"
            f"User question: {user_text}"
        )
        try:
            resp = self.model.invoke(
                [
                    SystemMessage(content="You are a concise JSON intent router."),
                    HumanMessage(content=prompt),
                ]
            )
            raw = extract_message_text(resp.content)
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                data = json.loads(match.group(0))
                intent = data.get("intent", "scene_description")
                valid = {
                    "object_lookup",
                    "spatial_query",
                    "scene_description",
                    "text_reading",
                    "follow_up",
                    "unclear",
                }
                if intent not in valid:
                    intent = "scene_description"
                return intent, bool(data.get("needs_vlm", True))
        except Exception:
            pass
        return _heuristic_route(user_text, perception)

    def describe_scene_with_vlm(
        self,
        image_bytes: bytes,
        user_text: str,
        perception: Optional[PerceptionResult],
    ) -> str:
        """Inspect the raw image with Gemini multimodal VLM alongside YOLO context."""
        from langchain_core.messages import HumanMessage

        b64_img = base64.b64encode(image_bytes).decode("ascii")
        yolo_summary = perception.to_prompt_summary() if perception else "No YOLO data."
        prompt_text = (
            "Analyze this camera image for a blind or visually impaired user.\n"
            f"User question: {user_text}\n\n"
            f"Structured YOLO detections (reference):\n{yolo_summary}\n\n"
            "Provide a factual, concise visual observation answering what is visible, "
            "any readable text if asked, colors/attributes, and note if anything is blurry or unclear. "
            "Do not invent unseen details or state that a path is safe."
        )
        msg = HumanMessage(
            content=[
                {"type": "text", "text": prompt_text},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
                },
            ]
        )
        resp = self.model.invoke([msg])
        return extract_message_text(resp.content)

    def generate_answer(
        self,
        user_text: str,
        perception: Optional[PerceptionResult],
        vlm_observation: str,
        history: list[dict[str, str]],
        language_hint: Optional[str] = None,
    ) -> str:
        """Compose the final conversational, voice-ready response."""
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

        lang = (
            language_hint
            if language_hint in {"ar", "en"}
            else detect_script_language(user_text)
        )
        yolo_summary = perception.to_prompt_summary() if perception else "No YOLO data."

        messages: list = [SystemMessage(content=SYSTEM_PROMPT)]
        for turn in history[-6:]:
            role = turn.get("role")
            content = turn.get("content", "")
            if role == "user":
                messages.append(HumanMessage(content=content))
            elif role == "assistant":
                messages.append(AIMessage(content=content))

        context_prompt = (
            f"Preferred response language: {'Arabic' if lang == 'ar' else 'English'}.\n"
            f"User question: {user_text}\n\n"
            f"=== YOLO Object Detection Output ===\n{yolo_summary}\n\n"
            f"=== VLM Scene Observation ===\n{vlm_observation or 'Not invoked'}\n\n"
            "Compose a concise, natural spoken response directly answering the user's question."
        )
        messages.append(HumanMessage(content=context_prompt))
        resp = self.model.invoke(messages)
        return extract_message_text(resp.content)


class FallbackReasoner:
    """Deterministic offline fallback when no GOOGLE_API_KEY is configured."""

    def classify_intent(
        self,
        user_text: str,
        perception: Optional[PerceptionResult],
    ) -> tuple[IntentType, bool]:
        return _heuristic_route(user_text, perception)

    def describe_scene_with_vlm(
        self,
        image_bytes: bytes,
        user_text: str,
        perception: Optional[PerceptionResult],
    ) -> str:
        return ""

    def generate_answer(
        self,
        user_text: str,
        perception: Optional[PerceptionResult],
        vlm_observation: str,
        history: list[dict[str, str]],
        language_hint: Optional[str] = None,
    ) -> str:
        lang = (
            language_hint
            if language_hint in {"ar", "en"}
            else detect_script_language(user_text)
        )
        detections = perception.detections if perception else []
        if not detections:
            return (
                "لم أتمكن من رصد أجسام واضحة في الصورة الحالية، والوضع التجريبي يعمل بدون مفتاح Gemini لتحليل المشهد الكامل."
                if lang == "ar"
                else "No clear objects were detected by YOLO, and Gemini VLM is unavailable without an API key."
            )

        zone_ar = {"left": "على اليسار", "center": "في المنتصف", "right": "على اليمين"}
        top = detections[:4]
        if lang == "ar":
            parts = [
                f"{d.label} {zone_ar.get(d.horizontal_zone, '')} على بُعد تقريبي {d.approx_distance_m:.1f} متر"
                for d in top
            ]
            return "يبدو أن أمامك: " + "، و".join(parts) + ". (تقديرات بصرية تقريبية)."
        parts = [
            f"a {d.label} on the {d.horizontal_zone} at roughly {d.approx_distance_m:.1f} meters"
            for d in top
        ]
        return "It looks like there is " + ", and ".join(parts) + ". These are rough visual estimates."


def _heuristic_route(
    user_text: str,
    perception: Optional[PerceptionResult],
) -> tuple[IntentType, bool]:
    """Lightweight keyword router used as fallback or pre-check."""
    text = (user_text or "").lower().strip()
    if not text:
        return "unclear", False

    det_count = len(perception.detections) if perception else 0
    vlm_keywords = [
        "describe", "around", "room", "color", "read", "sign", "text", "label", "what is this",
        "اوصف", "وصف", "لون", "اقرا", "اقرأ", "مكتوب", "لافتة", "الغرفة", "حواليا", "ايه ده", "ما هذا",
    ]
    if any(k in text for k in ["read", "sign", "text", "label", "اقرا", "اقرأ", "مكتوب", "لافتة"]):
        return "text_reading", True
    if any(k in text for k in ["describe", "around", "room", "اوصف", "وصف", "الغرفة", "حواليا"]):
        return "scene_description", True
    if any(k in text for k in ["where", "left", "right", "distance", "far", "فين", "شمال", "يمين", "يسار", "مسافة", "قدام"]):
        return "spatial_query", det_count == 0 or any(k in text for k in vlm_keywords)
    if det_count == 0 or any(k in text for k in vlm_keywords):
        return "object_lookup", True
    return "object_lookup", False
