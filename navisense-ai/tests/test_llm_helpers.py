"""Tests for LLM response text extraction."""

from navisense.agent.llm import extract_message_text


def test_extract_message_text_handles_str_and_gemini_blocks():
    assert extract_message_text("  Hello world  ") == "Hello world"

    blocks = [
        {
            "type": "text",
            "text": "There is a bus ahead.",
            "extras": {"signature": "abc123"},
        },
        {"type": "thinking", "thinking": "internal"},
        {"type": "text", "text": "Roughly 4 meters away."},
    ]
    assert extract_message_text(blocks) == "There is a bus ahead.\nRoughly 4 meters away."
