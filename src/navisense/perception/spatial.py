"""Spatial zone and rough monocular distance estimation from 2D bounding boxes.

Note: Monocular 2D bounding-box heuristics cannot match dedicated depth or IMU
sensors. All distance values produced here are approximate and intended only as
relative context for the agent.
"""

from __future__ import annotations

import math
from navisense.models import (
    BoundingBox,
    DetectedObject,
    HorizontalZone,
    ProximityBand,
    VerticalZone,
)

# Typical physical heights (in meters) for common COCO classes to support rough
# pinhole-camera distance estimation.
APPROX_CLASS_HEIGHTS_M: dict[str, float] = {
    "person": 1.68,
    "bicycle": 1.05,
    "car": 1.50,
    "motorcycle": 1.15,
    "bus": 3.00,
    "truck": 2.80,
    "traffic light": 0.80,
    "stop sign": 0.75,
    "bench": 0.85,
    "chair": 0.85,
    "couch": 0.85,
    "bed": 0.65,
    "dining table": 0.76,
    "toilet": 0.75,
    "tv": 0.65,
    "laptop": 0.25,
    "cell phone": 0.15,
    "bottle": 0.24,
    "cup": 0.12,
    "bowl": 0.10,
    "backpack": 0.45,
    "handbag": 0.35,
    "suitcase": 0.65,
    "dog": 0.55,
    "cat": 0.30,
    "potted plant": 0.60,
    "refrigerator": 1.75,
    "book": 0.24,
    "clock": 0.35,
}

DEFAULT_VERTICAL_FOV_DEG = 55.0


def compute_horizontal_zone(center_x: float, image_width: int) -> HorizontalZone:
    """Map normalized horizontal center coordinate to left / center / right."""
    if image_width <= 0:
        return "center"
    norm_x = center_x / image_width
    if norm_x < 0.35:
        return "left"
    if norm_x > 0.65:
        return "right"
    return "center"


def compute_vertical_zone(center_y: float, image_height: int) -> VerticalZone:
    """Map normalized vertical center coordinate to upper / middle / lower."""
    if image_height <= 0:
        return "middle"
    norm_y = center_y / image_height
    if norm_y < 0.33:
        return "upper"
    if norm_y > 0.67:
        return "lower"
    return "middle"


def estimate_monocular_distance_m(
    label: str,
    bbox: BoundingBox,
    image_width: int,
    image_height: int,
    vertical_fov_deg: float = DEFAULT_VERTICAL_FOV_DEG,
) -> float:
    """Estimate rough object distance in meters using a pinhole-camera heuristic."""
    if image_width <= 0 or image_height <= 0 or bbox.height <= 1.0:
        return 5.0

    ref_height = APPROX_CLASS_HEIGHTS_M.get(label.lower())
    if ref_height is not None:
        focal_px = image_height / (2.0 * math.tan(math.radians(vertical_fov_deg / 2.0)))
        raw_dist = (ref_height * focal_px) / bbox.height
    else:
        # Fallback for uncalibrated classes using area ratio.
        area_ratio = max(1e-4, bbox.area / (image_width * image_height))
        raw_dist = 1.1 / math.sqrt(area_ratio)

    return round(max(0.3, min(25.0, raw_dist)), 2)


def classify_proximity(approx_distance_m: float, area_ratio: float) -> ProximityBand:
    """Bucket rough distance and screen occupancy into a qualitative proximity band."""
    if approx_distance_m <= 1.2 or area_ratio >= 0.35:
        return "very_close"
    if approx_distance_m <= 2.8 or area_ratio >= 0.14:
        return "near"
    if approx_distance_m <= 6.0:
        return "medium"
    return "far"


def build_detected_object(
    label: str,
    confidence: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    image_width: int,
    image_height: int,
) -> DetectedObject:
    """Construct a DetectedObject with spatial zones and rough distance estimate."""
    bbox = BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)
    img_area = max(1, image_width * image_height)
    area_ratio = min(1.0, max(0.0, bbox.area / img_area))

    approx_distance = estimate_monocular_distance_m(
        label=label,
        bbox=bbox,
        image_width=image_width,
        image_height=image_height,
    )
    return DetectedObject(
        label=label,
        confidence=round(float(confidence), 3),
        bbox=bbox,
        horizontal_zone=compute_horizontal_zone(bbox.center_x, image_width),
        vertical_zone=compute_vertical_zone(bbox.center_y, image_height),
        area_ratio=round(area_ratio, 4),
        approx_distance_m=approx_distance,
        proximity_band=classify_proximity(approx_distance, area_ratio),
    )
