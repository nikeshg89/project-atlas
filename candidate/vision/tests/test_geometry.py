"""Unit tests for binary mask spatial geometry extraction."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np

_VISION_DIR = Path(__file__).resolve().parent.parent
if str(_VISION_DIR) not in sys.path:
    sys.path.insert(0, str(_VISION_DIR))

from geometry import angular_diff_deg, canonicalize_axis_deg, extract_mask_geometry


def _draw_rotated_rect_mask(
    width: int,
    height: int,
    center: tuple[float, float],
    size: tuple[float, float],
    angle_deg: float,
) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    rect = (center, size, angle_deg)
    box = np.int32(cv2.boxPoints(rect))
    cv2.fillPoly(mask, [box], 255)
    return mask


def test_rotated_rectangle_geometry() -> None:
    w, h = 640, 480
    true_cx, true_cy = 275.0, 195.0
    rect_w, rect_h = 150.0, 44.0
    true_angle = 33.5

    mask = _draw_rotated_rect_mask(w, h, (true_cx, true_cy), (rect_w, rect_h), true_angle)
    geom = extract_mask_geometry(
        mask,
        frame_shape=(h, w),
        timestamp_ms=100.0,
        prev_centroid_px=[265.0, 195.0],
        prev_timestamp_ms=50.0,
    )

    assert geom["area_px"] > 0
    expected_area = rect_w * rect_h
    assert abs(geom["area_px"] - expected_area) / expected_area < 0.03

    cx, cy = geom["centroid_px"]
    assert abs(cx - true_cx) <= 1.0
    assert abs(cy - true_cy) <= 1.0
    assert abs(geom["centroid_norm"][0] - true_cx / w) < 0.003
    assert abs(geom["centroid_norm"][1] - true_cy / h) < 0.003

    assert geom["bbox"] is not None
    assert geom["orientation_reliable"] is True
    assert geom["orientation_deg"] is not None
    assert angular_diff_deg(geom["orientation_deg"], true_angle) <= 1.5

    assert abs(geom["displacement_px"] - 10.0) <= 1.0
    assert abs(geom["velocity_px_per_sec"] - 200.0) <= 20.0


def test_orientation_wraparound_at_90_deg() -> None:
    w, h = 640, 480
    assert abs(angular_diff_deg(89.0, -89.0) - 2.0) < 1e-6
    assert abs(canonicalize_axis_deg(95.0) - (-85.0)) < 1e-6

    mask_pos = _draw_rotated_rect_mask(w, h, (320.0, 240.0), (140.0, 40.0), 88.0)
    mask_neg = _draw_rotated_rect_mask(w, h, (320.0, 240.0), (140.0, 40.0), -88.0)

    g_pos = extract_mask_geometry(mask_pos, (h, w), 0.0)
    g_neg = extract_mask_geometry(mask_neg, (h, w), 33.3)

    assert g_pos["orientation_deg"] is not None
    assert g_neg["orientation_deg"] is not None
    assert angular_diff_deg(g_pos["orientation_deg"], 88.0) <= 1.5
    assert angular_diff_deg(g_neg["orientation_deg"], -88.0) <= 1.5
    assert angular_diff_deg(g_pos["orientation_deg"], g_neg["orientation_deg"]) <= 5.0


def test_circular_object_marks_orientation_unreliable() -> None:
    mask = np.zeros((480, 640), dtype=np.uint8)
    cv2.circle(mask, (300, 220), 48, 255, -1)

    geom = extract_mask_geometry(mask, (480, 640), 10.0)
    assert geom["area_px"] > 6500
    assert geom["orientation_reliable"] is False
    assert geom["orientation_deg"] is None


def test_empty_mask_returns_null_geometry() -> None:
    empty = np.zeros((480, 640), dtype=np.uint8)
    geom = extract_mask_geometry(empty, (480, 640), 50.0)
    assert geom["area_px"] == 0
    assert geom["area_pct"] == 0.0
    assert geom["centroid_px"] is None
    assert geom["centroid_norm"] is None
    assert geom["bbox"] is None
    assert geom["orientation_deg"] is None
    assert geom["orientation_reliable"] is False


if __name__ == "__main__":
    test_rotated_rectangle_geometry()
    test_orientation_wraparound_at_90_deg()
    test_circular_object_marks_orientation_unreliable()
    test_empty_mask_returns_null_geometry()
    print("test_geometry.py: ALL PASSED")
