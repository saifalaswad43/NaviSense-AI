"""YOLO object detection wrapper for NaviSense AI perception."""

from __future__ import annotations

import io
from functools import lru_cache
from pathlib import Path
from typing import Union

from PIL import Image, ImageDraw, ImageFont

from navisense.models import DetectedObject, PerceptionResult
from navisense.perception.spatial import build_detected_object

ImageInput = Union[str, Path, bytes, Image.Image]


@lru_cache(maxsize=2)
def _load_yolo_model(model_path: str):
    """Load and cache the Ultralytics YOLO model."""
    from ultralytics import YOLO

    return YOLO(model_path)


def load_pil_image(image_input: ImageInput) -> Image.Image:
    """Normalize supported image inputs (path, bytes, or PIL.Image) to RGB PIL.Image."""
    if isinstance(image_input, Image.Image):
        return image_input.convert("RGB")
    if isinstance(image_input, (str, Path)):
        with Image.open(image_input) as img:
            return img.convert("RGB")
    if isinstance(image_input, (bytes, bytearray)):
        with Image.open(io.BytesIO(image_input)) as img:
            return img.convert("RGB")
    raise TypeError(f"Unsupported image input type: {type(image_input)!r}")


def annotate_detections(image: Image.Image, detections: list[DetectedObject]) -> bytes:
    """Draw bounding boxes and rough proximity labels onto a copy of the image."""
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    palette = {
        "very_close": "#FF4B4B",
        "near": "#FFA500",
        "medium": "#00B4D8",
        "far": "#80ED99",
    }

    for det in detections:
        color = palette.get(det.proximity_band, "#00B4D8")
        box = [det.bbox.x1, det.bbox.y1, det.bbox.x2, det.bbox.y2]
        draw.rectangle(box, outline=color, width=3)

        dist_text = f"~{det.approx_distance_m:.1f}m" if det.approx_distance_m else "?"
        caption = f"{det.label} {det.confidence:.0%} ({det.horizontal_zone}, {dist_text})"

        text_bbox = draw.textbbox((det.bbox.x1, max(0.0, det.bbox.y1 - 16)), caption, font=font)
        draw.rectangle(text_bbox, fill=color)
        draw.text((text_bbox[0], text_bbox[1]), caption, fill="#000000", font=font)

    out = io.BytesIO()
    canvas.save(out, format="PNG")
    return out.getvalue()


class YoloDetector:
    """Perception component that runs YOLO and enriches bounding boxes with spatial context."""

    def __init__(self, model_path: str = "yolov8n.pt", confidence_threshold: float = 0.35):
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold

    def detect(self, image_input: ImageInput) -> PerceptionResult:
        """Analyze an image and return structured bounding-box detections."""
        pil_image = load_pil_image(image_input)
        width, height = pil_image.size

        model = _load_yolo_model(self.model_path)
        results = model.predict(
            source=pil_image,
            conf=self.confidence_threshold,
            verbose=False,
        )

        detections: list[DetectedObject] = []
        if results:
            res = results[0]
            names = res.names or {}
            boxes = res.boxes
            if boxes is not None:
                for box in boxes:
                    cls_id = int(box.cls[0].item())
                    label = str(names.get(cls_id, f"class_{cls_id}"))
                    conf = float(box.conf[0].item())
                    x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                    detections.append(
                        build_detected_object(
                            label=label,
                            confidence=conf,
                            x1=x1,
                            y1=y1,
                            x2=x2,
                            y2=y2,
                            image_width=width,
                            image_height=height,
                        )
                    )

        # Sort closest / largest objects first so the LLM sees the most relevant items first.
        detections.sort(
            key=lambda d: (
                d.approx_distance_m if d.approx_distance_m is not None else 999.0,
                -d.area_ratio,
            )
        )

        annotated = annotate_detections(pil_image, detections)
        return PerceptionResult(
            image_width=width,
            image_height=height,
            detections=detections,
            annotated_image_bytes=annotated,
        )
