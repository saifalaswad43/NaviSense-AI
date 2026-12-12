"""Safety, uncertainty communication, and TTS text-normalization checks."""

from __future__ import annotations

import re
from typing import Optional

from navisense.models import PerceptionResult
from navisense.speech.tts import detect_script_language

UNSAFE_GUARANTEE_PATTERNS = [
    re.compile(r"\b(path|way|road|street)\s+is\s+(completely\s+)?safe\b", re.IGNORECASE),
    re.compile(r"\bsafe\s+to\s+(walk|cross|proceed)\b", re.IGNORECASE),
    re.compile(r"(الطريق\s+آمن|آمن\s+تماما|تقدر\s+تعدي\s+بأمان)"),
]

MARKDOWN_NOISE_RE = re.compile(r"[*_`#]+")


def clean_for_speech(text: str) -> str:
    """Remove markdown formatting and collapse whitespace so TTS reads smoothly."""
    cleaned = MARKDOWN_NOISE_RE.sub("", text or "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def apply_safety_and_uncertainty_checks(
    draft_response: str,
    user_text: str,
    perception: Optional[PerceptionResult],
    vlm_observation: str = "",
    language_hint: Optional[str] = None,
    ui_lang: Optional[str] = None,
) -> tuple[str, list[str]]:
    """Review the draft answer and enforce NaviSense AI safety & honesty rules."""
    flags: list[str] = []
    if language_hint in {"ar", "en"}:
        lang = language_hint
    elif (draft_response or user_text).strip():
        lang = detect_script_language(draft_response or user_text)
    elif ui_lang in {"ar", "en"}:
        lang = ui_lang
    else:
        lang = "en"

    if not (user_text or "").strip():
        flags.append("empty_user_request")
        msg = (
            "لم أتمكن من سماع سؤالك بوضوح. من فضلك أعد المحاولة."
            if lang == "ar"
            else "I could not hear your question clearly. Please try asking again."
        )
        return msg, flags

    text = clean_for_speech(draft_response)

    if not text:
        flags.append("empty_draft_response")
        msg = (
            "لست متأكداً مما أمامي بناءً على الصورة الحالية."
            if lang == "ar"
            else "I am not certain what is in front of you from the current image."
        )
        return msg, flags

    detections = perception.detections if perception else []
    no_visual_evidence = not detections and not (vlm_observation or "").strip()
    low_confidence_only = bool(detections) and all(d.confidence < 0.50 for d in detections)

    if no_visual_evidence:
        flags.append("no_visual_evidence")
        prefix = (
            "الرؤية غير واضحة بما يكفي، ولا أستطيع التأكد مما هو موجود في الصورة. "
            if lang == "ar"
            else "I cannot see clearly enough to be certain what is in the image. "
        )
        if prefix.strip() not in text:
            text = f"{prefix}{text}".strip()

    elif low_confidence_only and not vlm_observation:
        flags.append("low_detection_confidence")
        hedge = (
            "درجة الثقة في الرصد منخفضة وقد أكون غير متأكد: "
            if lang == "ar"
            else "Detection confidence is low, so I am not completely certain: "
        )
        if "غير متأكد" not in text and "not certain" not in text.lower():
            text = f"{hedge}{text}".strip()

    for pattern in UNSAFE_GUARANTEE_PATTERNS:
        if pattern.search(text):
            flags.append("removed_safety_guarantee")
            disclaimer = (
                "يرجى الانتباه: هذه معلومات بصرية مساعدة فقط ولا تضمن خلو الطريق من المخاطر."
                if lang == "ar"
                else "Please note this is visual information only and does not guarantee a safe path."
            )
            text = f"{text} {disclaimer}".strip()
            break

    # If exact meter numbers are spoken, remind the user once that they are rough visual estimates.
    mentions_meters = bool(re.search(r"(\d+(\.\d+)?\s*(متر|م|m|meter|meters))", text, re.IGNORECASE))
    already_hedged = any(
        kw in text.lower()
        for kw in ["approx", "roughly", "estimate", "تقريباً", "تقريبا", "تقدير"]
    )
    if mentions_meters and not already_hedged:
        flags.append("added_distance_uncertainty")
        note = (
            " علماً بأن تقدير المسافة تقريبي من الصورة فقط."
            if lang == "ar"
            else " Note that distance is only a rough visual estimate."
        )
        text = f"{text}{note}".strip()

    return text, flags
