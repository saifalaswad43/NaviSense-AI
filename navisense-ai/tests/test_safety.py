"""Tests for NaviSense AI safety and uncertainty checks."""

from navisense.agent.safety import apply_safety_and_uncertainty_checks, clean_for_speech
from navisense.models import PerceptionResult
from navisense.perception.spatial import build_detected_object


def test_clean_for_speech_removes_markdown():
    assert clean_for_speech("**Hello** `world` #1") == "Hello world 1"


def test_empty_user_request_prompts_retry_in_english_and_arabic():
    text_en, flags_en = apply_safety_and_uncertainty_checks(
        draft_response="Anything",
        user_text="",
        perception=None,
        language_hint="en",
    )
    assert "empty_user_request" in flags_en
    assert "try asking again" in text_en.lower()

    text_ar, flags_ar = apply_safety_and_uncertainty_checks(
        draft_response="أي حاجة",
        user_text="",
        perception=None,
        language_hint="ar",
    )
    assert "empty_user_request" in flags_ar
    assert "سماع" in text_ar


def test_safety_flags_unsafe_path_guarantee_and_adds_distance_uncertainty():
    det = build_detected_object("chair", 0.88, 100, 200, 250, 450, 640, 480)
    perception = PerceptionResult(image_width=640, image_height=480, detections=[det])

    final_text, flags = apply_safety_and_uncertainty_checks(
        draft_response="The path is completely safe. There is a chair 2.0 meters away.",
        user_text="Is it safe ahead?",
        perception=perception,
        language_hint="en",
    )
    assert "removed_safety_guarantee" in flags
    assert "added_distance_uncertainty" in flags
    assert "does not guarantee a safe path" in final_text.lower()
    assert "rough visual estimate" in final_text.lower()


def test_no_visual_evidence_adds_uncertainty_prefix():
    empty_perception = PerceptionResult(image_width=640, image_height=480, detections=[])
    final_text, flags = apply_safety_and_uncertainty_checks(
        draft_response="Maybe a table.",
        user_text="What is ahead?",
        perception=empty_perception,
        vlm_observation="",
        language_hint="en",
    )
    assert "no_visual_evidence" in flags
    assert "cannot see clearly" in final_text.lower()
