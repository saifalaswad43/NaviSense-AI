"""Data models shared across perception, speech, and LangGraph orchestration."""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


HorizontalZone = Literal["left", "center", "right"]
VerticalZone = Literal["upper", "middle", "lower"]
ProximityBand = Literal["very_close", "near", "medium", "far"]


class BoundingBox(BaseModel):
    """Pixel coordinates of a detected object in the image."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center_x(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def center_y(self) -> float:
        return (self.y1 + self.y2) / 2.0


class DetectedObject(BaseModel):
    """Structured perception output for a single detected object."""

    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BoundingBox
    horizontal_zone: HorizontalZone
    vertical_zone: VerticalZone
    area_ratio: float = Field(ge=0.0, le=1.0)
    approx_distance_m: Optional[float] = Field(
        default=None,
        description="Rough monocular distance estimate in meters (NOT sensor-grade).",
    )
    proximity_band: ProximityBand


class PerceptionResult(BaseModel):
    """Complete output of the visual object-detection layer."""

    image_width: int
    image_height: int
    detections: list[DetectedObject] = Field(default_factory=list)
    annotated_image_bytes: Optional[bytes] = None
    disclaimer: str = (
        "Distance values are rough monocular visual estimates from 2D bounding boxes, "
        "not calibrated depth or IMU sensor measurements."
    )

    def to_prompt_summary(self) -> str:
        """Render detections into structured text for LLM grounding."""
        if not self.detections:
            return "No objects were confidently detected by YOLO."

        lines = [
            f"Image size: {self.image_width}x{self.image_height}.",
            f"Note: {self.disclaimer}",
            "Detected objects (sorted by prominence/proximity):",
        ]
        for idx, det in enumerate(self.detections, start=1):
            dist_str = (
                f"~{det.approx_distance_m:.1f}m (rough estimate)"
                if det.approx_distance_m is not None
                else "unknown distance"
            )
            lines.append(
                f"{idx}. {det.label} | confidence={det.confidence:.2f} | "
                f"position={det.vertical_zone}-{det.horizontal_zone} | "
                f"proximity={det.proximity_band} ({dist_str}) | "
                f"bbox=[{int(det.bbox.x1)}, {int(det.bbox.y1)}, {int(det.bbox.x2)}, {int(det.bbox.y2)}]"
            )
        return "\n".join(lines)


class TranscriptionResult(BaseModel):
    """Output of the Speech-to-Text layer."""

    text: str
    language: str = "en"
    language_probability: float = 0.0
    duration_seconds: float = 0.0
