"""Tests for spatial zones and rough monocular distance estimation."""

from navisense.models import PerceptionResult
from navisense.perception.spatial import (
    build_detected_object,
    compute_horizontal_zone,
    compute_vertical_zone,
)


def test_horizontal_and_vertical_zones():
    assert compute_horizontal_zone(100, 1000) == "left"
    assert compute_horizontal_zone(500, 1000) == "center"
    assert compute_horizontal_zone(850, 1000) == "right"

    assert compute_vertical_zone(100, 1000) == "upper"
    assert compute_vertical_zone(500, 1000) == "middle"
    assert compute_vertical_zone(850, 1000) == "lower"


def test_build_detected_object_estimates_distance_and_proximity():
    # Large person bounding box -> very_close or near
    close_person = build_detected_object(
        label="person",
        confidence=0.91,
        x1=200,
        y1=50,
        x2=500,
        y2=650,
        image_width=1000,
        image_height=700,
    )
    assert close_person.horizontal_zone == "center"
    assert close_person.approx_distance_m is not None
    assert close_person.approx_distance_m <= 2.5
    assert close_person.proximity_band in {"very_close", "near"}

    # Small distant chair -> further away
    far_chair = build_detected_object(
        label="chair",
        confidence=0.72,
        x1=800,
        y1=300,
        x2=850,
        y2=360,
        image_width=1000,
        image_height=700,
    )
    assert far_chair.horizontal_zone == "right"
    assert far_chair.approx_distance_m > close_person.approx_distance_m


def test_perception_prompt_summary_includes_disclaimer():
    det = build_detected_object("chair", 0.85, 50, 300, 200, 550, 640, 480)
    result = PerceptionResult(image_width=640, image_height=480, detections=[det])
    summary = result.to_prompt_summary()
    assert "chair" in summary
    assert "rough" in summary.lower()
    assert "not calibrated" in summary.lower()
