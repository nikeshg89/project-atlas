"""Unit tests for temporal tracking, absence handling, teleport rejection, and async VLM grounding."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Optional
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import requests

_VISION_DIR = Path(__file__).resolve().parent.parent
_SAMPLES_DIR = _VISION_DIR / "samples"
for p in (str(_VISION_DIR), str(_SAMPLES_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from generate_samples import make_scene_frame
from grounder import GroundingResult, VisionGrounder
from segmenter_tracker import SegmenterTracker


def test_lost_reacquiring_tracking_transitions() -> None:
    grounder = VisionGrounder(offline=True)
    tracker = SegmenterTracker(
        grounder=grounder,
        ground_interval_ms=800.0,
        lost_reground_interval_ms=100.0,
        reacquiring_grace_frames=3,
    )
    prompt = "the red coffee mug near the left edge"
    statuses: list[str] = []
    areas: list[int] = []

    try:
        for i in range(55):
            # Present [0..17], absent [18..33], reappears [34..54]
            if 18 <= i <= 33:
                center = None
                # Also inject a sudden far-away red distractor on frame 19 to test teleport rejection
                if i == 19:
                    frame = make_scene_frame(red_center=(590.0, 420.0), distractor_center=(500.0, 110.0))
                else:
                    frame = make_scene_frame(red_center=None, distractor_center=(500.0, 110.0))
            else:
                center = (120.0 + i * 5.0, 240.0)
                frame = make_scene_frame(red_center=center, red_angle_deg=25.0)

            res = tracker.process_frame(frame, timestamp=i * 33.33, description=prompt)
            statuses.append(res["status"])
            areas.append(res["area_px"])

            # Give background offline grounder a moment on initial frame or reacquire trigger
            if i in (0, 34):
                time.sleep(0.025)
    finally:
        tracker.close()

    # Must achieve TRACKING before absence
    assert "TRACKING" in statuses[:18], f"Never reached TRACKING early: {statuses[:18]}"
    # During absence [18..33]: must transition to LOST with area_px == 0 (no stale hallucination)
    assert "LOST" in statuses[18:34], f"Never transitioned to LOST during absence: {statuses[18:34]}"
    for idx in range(18, 34):
        if idx != 19:
            assert areas[idx] == 0, f"Stale mask hallucinated during absence at frame {idx}: {areas[idx]}"
        else:
            # Frame 19 teleport jump (> 350 px) must be rejected while TRACKING
            assert areas[idx] == 0, f"Teleport jump was NOT rejected at frame 19: area={areas[idx]}"

    # After reappearance [34..54]: must show REACQUIRING -> TRACKING transition
    post_lost = statuses[34:]
    assert "REACQUIRING" in post_lost, f"Missing REACQUIRING on reappearance: {post_lost}"
    assert "TRACKING" in post_lost, f"Failed to recover TRACKING after reappearance: {post_lost}"
    first_reacq = post_lost.index("REACQUIRING")
    first_track_after = post_lost.index("TRACKING")
    assert first_reacq < first_track_after, f"Expected REACQUIRING before TRACKING: {post_lost}"


def test_async_grounder_never_blocks_frame_loop() -> None:
    calls = {"count": 0}

    def slow_mock_grounder(frame: np.ndarray, timestamp_ms: float, desc: str) -> GroundingResult:
        calls["count"] += 1
        time.sleep(0.35)  # Simulate slow 350 ms VLM network response
        return GroundingResult(
            found=True,
            confidence=0.95,
            bbox_norm=[0.20, 0.40, 0.38, 0.58],
            bbox_px=[128, 192, 115, 86],
            center_norm=[0.29, 0.49],
            description=desc,
            timestamp_ms=timestamp_ms,
            received_wall_ms=time.perf_counter() * 1000.0,
            latency_ms=350.0,
            provider="custom",
        )

    grounder = VisionGrounder(custom_grounder_fn=slow_mock_grounder)
    tracker = SegmenterTracker(grounder=grounder, ground_interval_ms=5000.0)
    frame = make_scene_frame(red_center=(185.0, 235.0), red_angle_deg=15.0)

    latencies_ms: list[float] = []
    try:
        for i in range(14):
            t0 = time.perf_counter()
            res = tracker.process_frame(frame, timestamp=i * 33.33, description="the red coffee mug")
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            time.sleep(0.035)
    finally:
        tracker.close()

    # Even with a 350 ms VLM worker, every process_frame call must finish far faster (< 120 ms max, < 20 ms median)
    assert calls["count"] >= 1
    assert max(latencies_ms) < 120.0, f"Frame loop blocked waiting for VLM: max={max(latencies_ms):.2f}ms"
    assert float(np.median(latencies_ms)) < 20.0, f"Median latency too high: {np.median(latencies_ms):.2f}ms"
    assert res["status"] == "TRACKING"
    assert res["area_px"] > 0
    assert res["vlm_sync_age_ms"] is not None


def _make_person_with_id_card_frame(
    card_center: tuple[float, float] | None = (340.0, 290.0),
    card_angle_deg: float = 10.0,
) -> tuple[np.ndarray, Optional[list[int]], Optional[float]]:
    """Render a 640x480 webcam-like scene with wall/shelf background, person face+shirt, and ID card."""
    w, h = 640, 480
    y_grid, x_grid = np.mgrid[0:h, 0:w]
    frame = np.empty((h, w, 3), dtype=np.uint8)
    # Light cream/beige room wall background
    frame[:, :, 0] = np.clip(188 + (x_grid // 40), 0, 255).astype(np.uint8)
    frame[:, :, 1] = np.clip(198 + (y_grid // 40), 0, 255).astype(np.uint8)
    frame[:, :, 2] = np.clip(208 + ((x_grid + y_grid) // 80), 0, 255).astype(np.uint8)

    # Dark shelf/doorway on the left side
    cv2.rectangle(frame, (0, 20), (125, 460), (75, 82, 95), -1)

    # Person torso / shirt (large navy-slate shirt region)
    cv2.ellipse(frame, (315, 395), (145, 130), 0, 0, 360, (130, 88, 65), -1)
    # Person neck + face/head (skin tone + hair)
    cv2.ellipse(frame, (315, 165), (52, 66), 0, 0, 360, (148, 175, 222), -1)
    cv2.ellipse(frame, (315, 118), (54, 34), 0, 180, 360, (42, 46, 56), -1)
    cv2.circle(frame, (295, 160), 5, (35, 35, 40), -1)
    cv2.circle(frame, (335, 160), 5, (35, 35, 40), -1)

    if card_center is None:
        return frame, None, None

    # Hand holding bottom corner of the ID card
    cx, cy = float(card_center[0]), float(card_center[1])
    cv2.ellipse(frame, (int(round(cx + 38)), int(round(cy + 34))), (24, 18), -15, 0, 360, (142, 170, 218), -1)

    # Crisp white/light-gray rectangular ID card (104 x 66 px) with subtle printed details
    card_w, card_h = 104.0, 66.0
    rect = ((cx, cy), (card_w, card_h), float(card_angle_deg))
    box = np.int32(cv2.boxPoints(rect))
    cv2.fillPoly(frame, [box], (244, 245, 248))
    # Printed header strip & text lines inside the card (realistic non-uniform card interior)
    cv2.line(frame, (int(round(cx - 28)), int(round(cy - 14))), (int(round(cx + 28)), int(round(cy - 10))), (185, 105, 45), 4)
    cv2.line(frame, (int(round(cx - 10)), int(round(cy + 4))), (int(round(cx + 32)), int(round(cy + 7))), (90, 95, 105), 3)
    cv2.line(frame, (int(round(cx - 10)), int(round(cy + 14))), (int(round(cx + 25)), int(round(cy + 17))), (90, 95, 105), 3)

    x0, y0, bw, bh = cv2.boundingRect(box)
    return frame, [x0, y0, bw, bh], card_w * card_h


def _bbox_iou(a: list[int], b: list[int]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[0] + a[2], b[0] + b[2])
    iy1 = min(a[1] + a[3], b[1] + b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / float(union) if union > 0 else 0.0


def test_id_card_isolation_amid_person_and_background() -> None:
    grounder = VisionGrounder(offline=True)
    tracker = SegmenterTracker(
        grounder=grounder,
        ground_interval_ms=900.0,
        lost_reground_interval_ms=100.0,
        reacquiring_grace_frames=3,
    )
    prompt = "my ID card"
    tracked_results = []
    absent_results = []

    try:
        # Frames 0..17: ID card held in front of shirt & person
        for i in range(18):
            cx = 325.0 + i * 2.5
            cy = 295.0 - i * 1.0
            frame, gt_bbox, gt_area = _make_person_with_id_card_frame(
                card_center=(cx, cy), card_angle_deg=8.0 + i * 0.5
            )
            res = tracker.process_frame(frame, timestamp=i * 33.33, description=prompt)
            if i == 0:
                deadline = time.perf_counter() + 0.35
                while grounder.is_busy and time.perf_counter() < deadline:
                    time.sleep(0.01)
            if res["status"] == "TRACKING":
                tracked_results.append((res, (cx, cy), gt_bbox, gt_area))

        # Frames 18..32: ID card removed while face, shirt, and room background remain!
        for i in range(18, 33):
            frame, _, _ = _make_person_with_id_card_frame(card_center=None)
            res = tracker.process_frame(frame, timestamp=i * 33.33, description=prompt)
            if i == 22:
                deadline = time.perf_counter() + 0.35
                while grounder.is_busy and time.perf_counter() < deadline:
                    time.sleep(0.01)
            absent_results.append(res)
    finally:
        tracker.close()

    assert len(tracked_results) >= 12, f"Expected >=12 TRACKING frames on ID card, got {len(tracked_results)}"
    for res, (gt_cx, gt_cy), gt_bbox, gt_area in tracked_results:
        cx, cy = res["centroid_px"]
        dist = ((cx - gt_cx) ** 2 + (cy - gt_cy) ** 2) ** 0.5
        iou = _bbox_iou(res["bbox"], gt_bbox)
        assert dist <= 8.0, f"ID card centroid drifted onto face/shirt/bg: dist={dist:.2f}px, c={res['centroid_px']}"
        assert iou >= 0.72, f"ID card bbox leaked or mismatched: iou={iou:.3f}, pred={res['bbox']}, gt={gt_bbox}"
        assert 0.72 * gt_area <= res["area_px"] <= 1.25 * gt_area, (
            f"Mask area leaked outside ID card: area={res['area_px']}, gt={gt_area}"
        )

    # When ID card is removed, tracker must NOT report TRACKING on face/shirt/background
    late_absent = absent_results[5:]
    assert all(r["status"] != "TRACKING" for r in late_absent), (
        f"Tracker falsely reported TRACKING on face/shirt/bg when ID card was absent: {[r['status'] for r in late_absent]}"
    )
    assert all(r["area_px"] == 0 for r in late_absent), (
        f"Non-zero mask leaked onto person/bg when ID card absent: {[r['area_px'] for r in late_absent]}"
    )


def _make_hand_holding_pen_frame(
    pen_center: Optional[tuple[float, float]] = (320.0, 250.0),
    pen_angle_deg: float = 0.0,
) -> tuple[np.ndarray, Optional[list[int]], Optional[float]]:
    """Render a 640x480 webcam-like scene with wall, shirt, skin-toned hand, and horizontal pen."""
    w, h = 640, 480
    y_grid, x_grid = np.mgrid[0:h, 0:w]
    frame = np.empty((h, w, 3), dtype=np.uint8)
    # Neutral indoor wall background
    frame[:, :, 0] = np.clip(182 + (x_grid // 40), 0, 255).astype(np.uint8)
    frame[:, :, 1] = np.clip(190 + (y_grid // 40), 0, 255).astype(np.uint8)
    frame[:, :, 2] = np.clip(198 + ((x_grid + y_grid) // 80), 0, 255).astype(np.uint8)

    # Shirt / torso area in lower-left background
    cv2.ellipse(frame, (170, 430), (160, 110), 0, 0, 360, (125, 96, 75), -1)

    # Skin-toned forearm + palm + fingers (large non-elongated blob, should NOT be selected as pen!)
    hand_x = int(round((pen_center[0] if pen_center else 320.0) + 95.0))
    hand_y = int(round((pen_center[1] if pen_center else 250.0) + 18.0))
    cv2.ellipse(frame, (hand_x + 45, hand_y + 55), (52, 68), -20, 0, 360, (144, 172, 220), -1)
    cv2.ellipse(frame, (hand_x, hand_y), (46, 38), 10, 0, 360, (148, 176, 224), -1)

    if pen_center is None:
        return frame, None, None

    # Thin horizontal dark-blue/metallic pen (180 x 16 px) held in front of the hand & camera
    cx, cy = float(pen_center[0]), float(pen_center[1])
    pen_len, pen_thick = 180.0, 16.0
    rect = ((cx, cy), (pen_len, pen_thick), float(pen_angle_deg))
    box = np.int32(cv2.boxPoints(rect))
    cv2.fillPoly(frame, [box], (125, 45, 25))
    # Metallic silver clip/tip accent along the shaft
    cv2.line(
        frame,
        (int(round(cx - 75)), int(round(cy))),
        (int(round(cx - 35)), int(round(cy))),
        (210, 210, 215),
        3,
    )

    # Fingers wrapping lightly near the right end of the pen (realistic occlusion of grip)
    cv2.ellipse(frame, (int(round(cx + 62)), int(round(cy + 2))), (16, 12), 0, 0, 360, (148, 176, 224), -1)

    x0, y0, bw, bh = cv2.boundingRect(box)
    return frame, [x0, y0, bw, bh], pen_len * pen_thick


def test_horizontal_pen_isolation_from_hand() -> None:
    grounder = VisionGrounder(offline=True)
    tracker = SegmenterTracker(
        grounder=grounder,
        ground_interval_ms=900.0,
        lost_reground_interval_ms=100.0,
        reacquiring_grace_frames=3,
    )
    prompt = "the pen held in front of the camera"
    tracked_results = []
    absent_results = []

    try:
        # Frames 0..16: Horizontal pen moving gently in front of the hand
        for i in range(17):
            cx = 265.0 + i * 2.5
            cy = 240.0 + (i % 4 - 1.5) * 1.0
            frame, gt_bbox, gt_area = _make_hand_holding_pen_frame(
                pen_center=(cx, cy), pen_angle_deg=2.0
            )
            res = tracker.process_frame(frame, timestamp=i * 33.33, description=prompt)
            if i == 0:
                deadline = time.perf_counter() + 0.35
                while grounder.is_busy and time.perf_counter() < deadline:
                    time.sleep(0.01)
            if res["status"] == "TRACKING":
                tracked_results.append((res, (cx, cy), gt_bbox, gt_area))

        # Frames 17..30: Pen removed while hand, arm, shirt, and wall remain visible
        for i in range(17, 31):
            frame, _, _ = _make_hand_holding_pen_frame(pen_center=None)
            res = tracker.process_frame(frame, timestamp=i * 33.33, description=prompt)
            if i == 21:
                deadline = time.perf_counter() + 0.35
                while grounder.is_busy and time.perf_counter() < deadline:
                    time.sleep(0.01)
            absent_results.append(res)
    finally:
        tracker.close()

    assert len(tracked_results) >= 10, f"Expected >=10 TRACKING frames on horizontal pen, got {len(tracked_results)}"
    for res, (gt_cx, gt_cy), gt_bbox, gt_area in tracked_results:
        cx, cy = res["centroid_px"]
        # Gripping hand covers ~45 px of the right end, so visible shaft centroid sits cleanly on the pen
        assert gt_bbox[0] <= cx <= gt_bbox[0] + gt_bbox[2], (
            f"Pen centroid X outside pen bounds: cx={cx}, gt_bbox={gt_bbox}"
        )
        assert abs(cy - gt_cy) <= 5.0, (
            f"Pen centroid Y drifted onto hand/background: cy={cy}, gt_cy={gt_cy}"
        )
        assert cx < gt_cx + 10.0, (
            f"Pen centroid pulled right toward gripping hand: cx={cx}, gt_cx={gt_cx}"
        )
        assert 0.45 * gt_area <= res["area_px"] <= 1.35 * gt_area, (
            f"Mask area leaked onto hand: area={res['area_px']}, gt={gt_area}"
        )
        assert res["orientation_deg"] is not None and abs(res["orientation_deg"]) <= 12.0, (
            f"Expected near-horizontal orientation (~0-2 deg), got {res['orientation_deg']}"
        )
        # Bbox height must match thin pen, not tall hand palm
        assert res["bbox"][3] <= 42, f"Bbox expanded vertically onto hand: {res['bbox']}"

    late_absent = absent_results[5:]
    assert all(r["status"] != "TRACKING" for r in late_absent), (
        f"Tracker falsely reported TRACKING on hand when pen was absent: {[r['status'] for r in late_absent]}"
    )
    assert all(r["area_px"] == 0 for r in late_absent), (
        f"Non-zero mask leaked onto hand when pen was absent: {[r['area_px'] for r in late_absent]}"
    )


def test_gemini_adapter_env_and_rate_limit_handling() -> None:
    env_patch = {
        "GEMINI_API_KEY": "test-fake-gemini-key",
        "GEMINI_MODEL": "gemini-2.5-flash",
        "VISION_PROVIDER": "auto",
        "VISION_API_URL": "",
        "VISION_API_KEY": "",
    }
    with patch.dict(os.environ, env_patch, clear=False):
        g = VisionGrounder()
        assert g.provider == "gemini"
        assert g.model == "gemini-2.5-flash"
        assert "gemini-2.5-flash:generateContent" in g.api_url

        frame = make_scene_frame(red_center=(200.0, 240.0))

        # 1. Valid Gemini JSON response with box_2d [ymin, xmin, ymax, xmax]
        ok_resp = MagicMock()
        ok_resp.raise_for_status.return_value = None
        ok_resp.json.return_value = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": '{"found": true, "confidence": 0.94, "bbox_norm": [0.22, 0.38, 0.40, 0.60], "label": "red coffee mug"}'
                            }
                        ]
                    }
                }
            ]
        }
        with patch("grounder.requests.post", return_value=ok_resp) as mock_post:
            res = g.ground_sync(frame, 100.0, "the red coffee mug")
            assert res.found is True
            assert res.provider == "gemini"
            assert res.label == "red coffee mug"
            assert res.bbox_px is not None
            _, kwargs = mock_post.call_args
            assert kwargs["headers"]["x-goog-api-key"] == "test-fake-gemini-key"

        # 2. HTTP 429 rate-limit triggers non-crashing error count + backoff
        rate_resp = MagicMock()
        rate_resp.status_code = 429
        rate_resp.headers = {"Retry-After": "2"}
        http_err = requests.HTTPError("429 Too Many Requests", response=rate_resp)
        rate_resp.raise_for_status.side_effect = http_err
        with patch("grounder.requests.post", return_value=rate_resp):
            submitted = g.request_grounding_async(frame, 200.0, "the red coffee mug")
            assert submitted is True
            time.sleep(0.05)
            assert g.stats["errors"] >= 1
            assert "429" in (g.stats["last_error"] or "")
            # Backoff should suppress immediate spam request
            assert g.request_grounding_async(frame, 233.0, "the red coffee mug") is False

        g.shutdown(wait=False)


if __name__ == "__main__":
    test_lost_reacquiring_tracking_transitions()
    test_async_grounder_never_blocks_frame_loop()
    test_id_card_isolation_amid_person_and_background()
    test_horizontal_pen_isolation_from_hand()
    test_gemini_adapter_env_and_rate_limit_handling()
    print("test_tracking.py: ALL PASSED")
