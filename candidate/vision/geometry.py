"""Spatial geometry extraction directly from cleaned binary segmentation masks.

Orientation Convention:
    Computed from second-order central image moments (PCA of foreground pixel
    coordinates in image space where +x is right and +y is down):

        theta_rad = 0.5 * atan2(2 * mu11, mu20 - mu02)

    This yields the principal-axis angle ``orientation_deg`` in ``(-90.0, 90.0]``
    degrees clockwise from the +x axis (modulo 180 degrees because a mask's
    principal axis is undirected).

    For near-circular / isotropic masks where the eigenvalue anisotropy
    ``(lambda_major - lambda_minor) / (lambda_major + lambda_minor) < 0.08``,
    the principal-axis angle is ill-conditioned; ``orientation_reliable`` is set
    to ``False`` and ``orientation_deg`` is returned as ``None``.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import cv2
import numpy as np

ANISOTROPY_MIN_THRESHOLD = 0.08


def _safe_float(val: Optional[float], digits: int = 4) -> Optional[float]:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), digits)


def angular_diff_deg(angle_a: float, angle_b: float) -> float:
    """Smallest unsigned difference in [0, 90] degrees between two undirected axes (mod 180)."""
    diff = (float(angle_a) - float(angle_b) + 90.0) % 180.0 - 90.0
    return abs(diff)


def canonicalize_axis_deg(angle_deg: float) -> float:
    """Map an undirected principal-axis angle into (-90.0, 90.0] degrees."""
    wrapped = ((float(angle_deg) + 90.0) % 180.0) - 90.0
    if wrapped <= -90.0:
        wrapped += 180.0
    if abs(wrapped + 90.0) < 1e-9:
        wrapped = 90.0
    return wrapped


def extract_mask_geometry(
    mask: Optional[np.ndarray],
    frame_shape: tuple[int, ...],
    timestamp_ms: float,
    prev_centroid_px: Optional[Sequence[float]] = None,
    prev_timestamp_ms: Optional[float] = None,
) -> dict[str, Any]:
    """Compute centroid, tight bbox, area, PCA orientation, and kinematics from a binary mask."""
    h, w = int(frame_shape[0]), int(frame_shape[1])
    total_pixels = max(1, h * w)

    empty_result: dict[str, Any] = {
        "centroid_px": None,
        "centroid_norm": None,
        "bbox": None,
        "orientation_deg": None,
        "orientation_reliable": False,
        "area_px": 0,
        "area_pct": 0.0,
        "displacement_px": None,
        "velocity_px_per_sec": None,
    }

    if mask is None or mask.size == 0 or w <= 0 or h <= 0:
        return empty_result

    binary = (mask > 0).astype(np.uint8)
    m = cv2.moments(binary, binaryImage=True)
    m00 = float(m["m00"])
    if m00 <= 0.0:
        return empty_result

    area_px = int(round(m00))
    area_pct = round(100.0 * area_px / float(total_pixels), 4)

    cx = float(m["m10"]) / m00
    cy = float(m["m01"]) / m00
    cx_norm = max(0.0, min(1.0, cx / float(w)))
    cy_norm = max(0.0, min(1.0, cy / float(h)))

    x, y, bw, bh = cv2.boundingRect(binary)
    bbox = [int(x), int(y), int(bw), int(bh)]

    # Second-order central moments normalized by area
    mu20 = float(m["mu20"]) / m00
    mu02 = float(m["mu02"]) / m00
    mu11 = float(m["mu11"]) / m00

    trace = mu20 + mu02
    diff = mu20 - mu02
    disc = math.sqrt(max(0.0, diff * diff + 4.0 * mu11 * mu11))
    lambda_major = 0.5 * (trace + disc)
    lambda_minor = 0.5 * (trace - disc)

    anisotropy = (lambda_major - lambda_minor) / (lambda_major + lambda_minor + 1e-12)
    if lambda_major > 1e-9 and anisotropy >= ANISOTROPY_MIN_THRESHOLD:
        theta_rad = 0.5 * math.atan2(2.0 * mu11, diff)
        orientation_deg = _safe_float(canonicalize_axis_deg(math.degrees(theta_rad)), 2)
        orientation_reliable = True
    else:
        orientation_deg = None
        orientation_reliable = False

    displacement_px: Optional[float] = None
    velocity_px_per_sec: Optional[float] = None
    if (
        prev_centroid_px is not None
        and len(prev_centroid_px) == 2
        and prev_timestamp_ms is not None
    ):
        dx = cx - float(prev_centroid_px[0])
        dy = cy - float(prev_centroid_px[1])
        disp = math.hypot(dx, dy)
        displacement_px = _safe_float(disp, 2)
        dt_sec = (float(timestamp_ms) - float(prev_timestamp_ms)) / 1000.0
        if dt_sec > 1e-6:
            velocity_px_per_sec = _safe_float(disp / dt_sec, 2)

    return {
        "centroid_px": [_safe_float(cx, 2), _safe_float(cy, 2)],
        "centroid_norm": [_safe_float(cx_norm, 6), _safe_float(cy_norm, 6)],
        "bbox": bbox,
        "orientation_deg": orientation_deg,
        "orientation_reliable": orientation_reliable,
        "area_px": area_px,
        "area_pct": area_pct,
        "displacement_px": displacement_px,
        "velocity_px_per_sec": velocity_px_per_sec,
    }
