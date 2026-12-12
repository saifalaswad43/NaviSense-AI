"""Command-line interface for running a single NaviSense AI perception + voice turn."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from navisense.agent.graph import build_navisense_graph
from navisense.config import get_settings


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="navisense",
        description="NaviSense AI: YOLO + Faster-Whisper + LangGraph + Gemini + Edge-TTS",
    )
    parser.add_argument("--image", required=True, help="Path to the input camera/environment image.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--audio", help="Path to the spoken question audio file.")
    group.add_argument("--text", help="Direct text question (skips STT).")

    parser.add_argument("--lang", choices=["ar", "en"], default=None, help="Optional language hint.")
    parser.add_argument("--no-vlm", action="store_true", help="Disable Gemini VLM scene inspection.")
    parser.add_argument("--no-tts", action="store_true", help="Disable Edge-TTS audio synthesis.")
    parser.add_argument(
        "--out-audio",
        default="outputs/response.mp3",
        help="Path to save the generated MP3 audio response.",
    )
    parser.add_argument(
        "--out-image",
        default=None,
        help="Optional path to save the YOLO-annotated image.",
    )

    args = parser.parse_args(argv)
    image_path = Path(args.image)
    if not image_path.exists():
        parser.error(f"Image file not found: {image_path}")

    audio_suffix = ".wav"
    audio_bytes = None
    if args.audio:
        audio_path = Path(args.audio)
        if not audio_path.exists():
            parser.error(f"Audio file not found: {audio_path}")
        audio_bytes = audio_path.read_bytes()
        audio_suffix = audio_path.suffix or ".wav"

    settings = get_settings()
    graph = build_navisense_graph(settings=settings)

    result = graph.invoke(
        {
            "image_bytes": image_path.read_bytes(),
            "audio_bytes": audio_bytes,
            "audio_suffix": audio_suffix,
            "user_text": args.text or "",
            "language_hint": args.lang,
            "enable_tts": not args.no_tts,
            "use_vlm_when_needed": not args.no_vlm,
            "history": [],
        }
    )

    print("=== NaviSense AI Result ===")
    print(f"Question      : {result.get('user_text', '')}")
    print(f"Intent        : {result.get('intent', '')}")

    perception = result.get("perception")
    if perception:
        print("\n--- YOLO Detections ---")
        print(perception.to_prompt_summary())
        if args.out_image and perception.annotated_image_bytes:
            out_img = Path(args.out_image)
            out_img.parent.mkdir(parents=True, exist_ok=True)
            out_img.write_bytes(perception.annotated_image_bytes)
            print(f"Annotated image saved to: {out_img}")

    if result.get("vlm_observation"):
        print("\n--- VLM Scene Observation ---")
        print(result["vlm_observation"])

    print("\n--- Final Answer ---")
    print(result.get("final_response", ""))

    if result.get("safety_flags"):
        print(f"Safety flags  : {result['safety_flags']}")
    if result.get("errors"):
        print(f"Errors        : {result['errors']}")
    if result.get("trace"):
        print("Trace         : " + " -> ".join(result["trace"]))

    out_audio_bytes = result.get("output_audio_bytes")
    if out_audio_bytes:
        out_audio = Path(args.out_audio)
        out_audio.parent.mkdir(parents=True, exist_ok=True)
        out_audio.write_bytes(out_audio_bytes)
        print(f"Spoken audio saved to: {out_audio}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
