"""Bidirectional live webcam + hands-free microphone component for Streamlit."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import streamlit.components.v1 as components

_COMPONENT_DIR = Path(__file__).resolve().parent
_live_cam_mic_func = components.declare_component("live_cam_mic", path=str(_COMPONENT_DIR))


def live_cam_mic(
    is_ar: bool = True,
    dark_mode: bool = True,
    auto_listen: bool = True,
    key: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Render continuous live camera + voice activity detector returning frame + audio."""
    return _live_cam_mic_func(
        is_ar=is_ar,
        dark_mode=dark_mode,
        auto_listen=auto_listen,
        key=key,
        default=None,
    )
