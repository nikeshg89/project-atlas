"""Unified CLI & frame-processing runner for ATLAS-6R Level 3.

Supports:
  - Complete video file (`--video samples/test.mp4`)
  - Live webcam stream (`--live 0`)
  - Sequential frame directory (`--live samples/frames`)

All input modes invoke the exact same `process_frame(frame, timestamp, description)` API.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Iterator, Optional

import cv2
import numpy as np

# Ensure sibling imports work whether invoked from repo root or candidate/vision/
_VISION_DIR = Path(__file__).resolve().parent
if str(_VISION_DIR) not in sys.path:
    sys.path.insert(0, str(_VISION_DIR))

from grounder import VisionGrounder
from segmenter_tracker import (
    SegmenterTracker,
    process_frame,
    render_overlay,
    reset_default_pipeline,
)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}

TRACK_JSONL_FIELDS = (
    "frame_idx",
    "timestamp_ms",
    "status",
    "verification_confidence",
    "centroid_px",
    "centroid_norm",
    "bbox",
    "orientation_deg",
    "area_px",
    "area_pct",
    "fps_instant",
    "vlm_sync_age_ms",
    "displacement_px",
    "velocity_px_per_sec",
)


def _sanitize_json_value(val: Any) -> Any:
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, list):
        return [_sanitize_json_value(v) for v in val]
    if isinstance(val, dict):
        return {k: _sanitize_json_value(v) for k, v in val.items()}
    return val


def format_track_record(result: dict[str, Any]) -> dict[str, Any]:
    return {field: _sanitize_json_value(result.get(field)) for field in TRACK_JSONL_FIELDS}


def iter_video_frames(
    video_path: Path, sample_every: int = 1, max_frames: Optional[int] = None
) -> Iterator[tuple[np.ndarray, float, float]]:
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video file: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if not math.isfinite(fps) or fps <= 0.0:
        fps = 30.0

    raw_idx = 0
    yielded = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if raw_idx % max(1, sample_every) == 0:
                pos_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                if pos_ms <= 0.0 and raw_idx > 0:
                    pos_ms = (raw_idx / fps) * 1000.0
                yield frame, pos_ms, fps / max(1, sample_every)
                yielded += 1
                if max_frames is not None and yielded >= max_frames:
                    break
            raw_idx += 1
    finally:
        cap.release()


def iter_directory_frames(
    dir_path: Path,
    sample_every: int = 1,
    max_frames: Optional[int] = None,
    assumed_fps: float = 30.0,
) -> Iterator[tuple[np.ndarray, float, float]]:
    if not dir_path.exists() or not dir_path.is_dir():
        raise FileNotFoundError(f"Frame directory not found: {dir_path}")

    files = sorted(
        [p for p in dir_path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS],
        key=lambda p: p.name,
    )
    if not files:
        raise RuntimeError(f"No image frames found in directory: {dir_path}")

    dt_ms = 1000.0 / max(1.0, assumed_fps)
    yielded = 0
    for idx, fpath in enumerate(files):
        if idx % max(1, sample_every) != 0:
            continue
        frame = cv2.imread(str(fpath), cv2.IMREAD_COLOR)
        if frame is None or frame.size == 0:
            continue
        yield frame, idx * dt_ms, assumed_fps / max(1, sample_every)
        yielded += 1
        if max_frames is not None and yielded >= max_frames:
            break


def iter_webcam_frames(
    camera_idx: int, sample_every: int = 1, max_frames: Optional[int] = None
) -> Iterator[tuple[np.ndarray, float, float]]:
    cap = cv2.VideoCapture(camera_idx)
    if not cap.isOpened() and hasattr(cv2, "CAP_DSHOW"):
        cap.release()
        cap = cv2.VideoCapture(camera_idx, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open webcam index {camera_idx}.")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if not math.isfinite(fps) or fps <= 0.0:
        fps = 30.0

    t0 = time.perf_counter()
    raw_idx = 0
    yielded = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if raw_idx % max(1, sample_every) == 0:
                ts_ms = (time.perf_counter() - t0) * 1000.0
                yield frame, ts_ms, fps / max(1, sample_every)
                yielded += 1
                if max_frames is not None and yielded >= max_frames:
                    break
            raw_idx += 1
    finally:
        cap.release()


def run_pipeline(
    prompt: str,
    video: Optional[str] = None,
    live: Optional[str] = None,
    offline: bool = False,
    provider: Optional[str] = None,
    output_dir: str | Path = _VISION_DIR / "out",
    scale: float = 1.0,
    sample_every: int = 1,
    max_frames: Optional[int] = None,
    display: bool = False,
    ground_interval_ms: float = 1500.0,
) -> dict[str, Any]:
    """Execute the full vision pipeline on video, webcam, or frame directory."""
    if not prompt or not prompt.strip():
        raise ValueError("A non-empty --prompt description is required.")
    if bool(video) == bool(live is not None):
        raise ValueError("Specify exactly one of --video <path> or --live <cam_idx|frame_dir>.")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    tracks_path = out_path / "tracks.jsonl"
    video_out_path = out_path / "annotated.mp4"

    grounder = VisionGrounder(offline=True if offline else None, provider=provider)
    pipeline = SegmenterTracker(
        grounder=grounder,
        ground_interval_ms=ground_interval_ms,
        scale=scale,
    )
    reset_default_pipeline(pipeline)

    if video:
        frame_iter = iter_video_frames(
            Path(video), sample_every=sample_every, max_frames=max_frames
        )
        source_desc = f"video:{video}"
    else:
        assert live is not None
        if live.isdigit():
            frame_iter = iter_webcam_frames(
                int(live), sample_every=sample_every, max_frames=max_frames
            )
            source_desc = f"webcam:{live}"
        else:
            frame_iter = iter_directory_frames(
                Path(live), sample_every=sample_every, max_frames=max_frames
            )
            source_desc = f"dir:{live}"

    writer: Optional[cv2.VideoWriter] = None
    processed = 0
    latencies: list[float] = []
    status_counts: dict[str, int] = {"TRACKING": 0, "REACQUIRING": 0, "LOST": 0}
    wall_t0 = time.perf_counter()

    try:
        with tracks_path.open("w", encoding="utf-8") as jf:
            for frame, ts_ms, out_fps in frame_iter:
                result = process_frame(frame, ts_ms, prompt)
                record = format_track_record(result)
                jf.write(json.dumps(record, allow_nan=False) + "\n")

                vis = render_overlay(result["work_frame"], result, description=prompt)
                if writer is None:
                    vh, vw = vis.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(
                        str(video_out_path), fourcc, max(5.0, min(60.0, out_fps)), (vw, vh)
                    )
                writer.write(vis)

                st = record["status"]
                status_counts[st] = status_counts.get(st, 0) + 1
                latencies.append(float(result["latency_ms"]))
                processed += 1

                if display:
                    cv2.imshow("ATLAS-6R Level 3 Vision", vis)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
    except KeyboardInterrupt:
        pass
    finally:
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()
        pipeline.close()

    total_wall_s = max(1e-6, time.perf_counter() - wall_t0)
    avg_lat = float(np.mean(latencies)) if latencies else 0.0
    p95_lat = float(np.percentile(latencies, 95)) if latencies else 0.0
    avg_fps = (1000.0 / avg_lat) if avg_lat > 0 else 0.0

    return {
        "source": source_desc,
        "prompt": prompt,
        "provider": grounder.provider,
        "model": grounder.model,
        "frames_processed": processed,
        "wall_time_sec": round(total_wall_s, 3),
        "avg_latency_ms": round(avg_lat, 3),
        "p95_latency_ms": round(p95_lat, 3),
        "processing_fps": round(avg_fps, 2),
        "status_counts": status_counts,
        "tracks_path": str(tracks_path),
        "annotated_video_path": str(video_out_path),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="ATLAS-6R Level 3 — Live Prompt-Driven Object Segmentation & Localization"
    )
    p.add_argument("--prompt", required=True, help="Plain-English target object description.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", help="Path to input video file (e.g. samples/test.mp4).")
    src.add_argument(
        "--live",
        help="Webcam index (e.g. 0) or sequential frame directory (e.g. samples/frames).",
    )
    p.add_argument(
        "--offline",
        action="store_true",
        help="Force zero-credential offline semantic grounding mode.",
    )
    p.add_argument(
        "--provider",
        default=None,
        choices=["auto", "gemini", "openai", "offline"],
        help="Override grounding provider (default: auto from .env).",
    )
    p.add_argument(
        "--output",
        default=str(_VISION_DIR / "out"),
        help="Output directory for tracks.jsonl and annotated.mp4.",
    )
    p.add_argument("--scale", type=float, default=1.0, help="Working resolution scale factor.")
    p.add_argument("--sample-every", type=int, default=1, help="Process every Nth input frame.")
    p.add_argument("--max-frames", type=int, default=None, help="Maximum number of frames to process.")
    p.add_argument("--display", action="store_true", help="Show live preview window.")
    p.add_argument(
        "--ground-interval-ms",
        type=float,
        default=1500.0,
        help="Periodic async VLM keyframe grounding interval in ms.",
    )
    return p


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    summary = run_pipeline(
        prompt=args.prompt,
        video=args.video,
        live=args.live,
        offline=args.offline,
        provider=args.provider,
        output_dir=args.output,
        scale=args.scale,
        sample_every=args.sample_every,
        max_frames=args.max_frames,
        display=args.display,
        ground_interval_ms=args.ground_interval_ms,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
