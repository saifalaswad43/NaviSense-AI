"""LangGraph state schema for the NaviSense AI orchestration pipeline."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, Optional, TypedDict

from navisense.models import PerceptionResult, TranscriptionResult

IntentType = Literal[
    "object_lookup",
    "spatial_query",
    "scene_description",
    "text_reading",
    "follow_up",
    "unclear",
]


class NaviSenseState(TypedDict, total=False):
    """Shared state passed between LangGraph nodes."""

    # Inputs
    image_bytes: Optional[bytes]
    image_path: Optional[str]
    audio_bytes: Optional[bytes]
    audio_path: Optional[str]
    audio_suffix: str
    user_text: str
    language_hint: Optional[str]
    ui_lang: Optional[str]
    enable_tts: bool
    use_vlm_when_needed: bool
    tts_rate: str

    # Conversation memory for follow-ups
    history: list[dict[str, str]]

    # Branch 1: Speech-to-Text output
    transcription: Optional[TranscriptionResult]

    # Branch 2: Visual Perception (YOLO) output
    perception: Optional[PerceptionResult]

    # Orchestration & Reasoning
    intent: IntentType
    needs_vlm: bool
    vlm_observation: str
    draft_response: str

    # Safety & Output
    safety_flags: list[str]
    final_response: str
    output_audio_bytes: Optional[bytes]

    # Non-fatal diagnostic errors accumulated across parallel branches
    errors: Annotated[list[str], operator.add]
    trace: Annotated[list[str], operator.add]
    metadata: dict[str, Any]
