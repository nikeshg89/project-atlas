"""End-to-end tests for process_frame API, video runner, frame-directory runner, and JSONL outputs."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import cv2

_VISION_DIR = Path(__file__).resolve().parent.parent
_SAMPLES_DIR = _VISION_DIR / "samples"
for p in (str(_VISION_DIR), str(_SAMPLES_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from generate_samples import generate_samples, make_scene_frame
from grounder import VisionGrounder
from runner import TRACK_JSONL_FIELDS, run_pipeline
from segmenter_tracker import SegmenterTracker, process_frame, reset_default_pipeline


def _validate_outputs(tracks_path: Path, video_path: Path, expected_frames: int) -> list[dict]:
    assert tracks_path.exists(), f"Missing tracks.jsonl at {tracks_path}"
    assert video_path.exists(), f"Missing annotated.mp4 at {video_path}"

    lines = [ln for ln in tracks_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == expected_frames, f"Expected {expected_frames} JSONL lines, got {len(lines)}"

    records = []
    for ln in lines:
        assert "NaN" not in ln and "Infinity" not in ln, f"Invalid JSON numeric token in: {ln}"
        rec = json.loads(ln)
        for field in TRACK_JSONL_FIELDS:
            assert field in rec, f"Missing required field '{field}' in {rec}"
        assert rec["status"] in ("TRACKING", "REACQUIRING", "LOST")
        records.append(rec)

    cap = cv2.VideoCapture(str(video_path))
    assert cap.isOpened(), f"Failed to open output video {video_path}"
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert frame_count == expected_frames, f"Expected {expected_frames} video frames, got {frame_count}"
    return records


def test_common_process_frame_api() -> None:
    pipeline = SegmenterTracker(grounder=VisionGrounder(offline=True))
    reset_default_pipeline(pipeline)
    try:
        frame = make_scene_frame(red_center=(190.0, 240.0), red_angle_deg=18.0)
        r0 = process_frame(frame, 0.0, "the red coffee mug near the left edge")
        assert r0["frame_idx"] == 0
        # Wait up to 250 ms for the background grounding worker to finish once
        deadline = time.perf_counter() + 0.25
        while pipeline.grounder.is_busy and time.perf_counter() < deadline:
            time.sleep(0.01)
        r1 = process_frame(frame, 33.3, "the red coffee mug near the left edge")
        assert r1["status"] == "TRACKING"
        assert r1["area_px"] > 1000
        assert r1["bbox"] is not None
        assert r1["centroid_px"] is not None
    finally:
        reset_default_pipeline(None)


def test_video_and_directory_modes_offline() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        video_in, frames_dir = generate_samples(num_frames=45, base_dir=tmp_path / "inputs")
        out_vid = tmp_path / "out_video"
        summary_vid = run_pipeline(
            prompt="the red coffee mug near the left edge",
            video=str(video_in),
            offline=True,
            output_dir=out_vid,
        )
        assert summary_vid["frames_processed"] == 45
        assert summary_vid["provider"] == "offline"
        recs_vid = _validate_outputs(
            out_vid / "tracks.jsonl", out_vid / "annotated.mp4", expected_frames=45
        )
        assert any(r["status"] == "TRACKING" for r in recs_vid)
        assert any(r["status"] == "LOST" for r in recs_vid)

        out_dir = tmp_path / "out_dir"
        summary_dir = run_pipeline(
            prompt="the red coffee mug near the left edge",
            live=str(frames_dir),
            offline=True,
            output_dir=out_dir,
        )
        assert summary_dir["frames_processed"] == 45
        assert summary_dir["provider"] == "offline"
        recs_dir = _validate_outputs(
            out_dir / "tracks.jsonl", out_dir / "annotated.mp4", expected_frames=45
        )
        assert any(r["status"] == "TRACKING" for r in recs_dir)
        assert any(r["status"] == "LOST" for r in recs_dir)


if __name__ == "__main__":
    test_common_process_frame_api()
    test_video_and_directory_modes_offline()
    print("test_pipeline.py: ALL PASSED")
