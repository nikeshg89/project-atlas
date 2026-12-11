"""CPU-only sustained sampling-rate benchmark for ATLAS-6R Level 3 local segmentation & tracking.

Measures per-frame processing latency (average, p95, min, max) and sustained FPS
independently of slow external VLM/LLM API network calls.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

_VISION_DIR = Path(__file__).resolve().parent.parent
_SAMPLES_DIR = _VISION_DIR / "samples"
for p in (str(_VISION_DIR), str(_SAMPLES_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from generate_samples import make_scene_frame
from grounder import GroundingResult, VisionGrounder
from segmenter_tracker import SegmenterTracker


def run_cpu_benchmark(
    num_frames: int = 240,
    width: int = 640,
    height: int = 480,
    scale: float = 1.0,
) -> dict:
    # Pre-render frames in memory so disk/video decoding I/O doesn't distort CV processing FPS
    frames = []
    centers = []
    for i in range(num_frames):
        # Smooth continuous ping-pong motion across the frame (no synthetic teleport wraparound)
        phase = (i % 160) / 80.0
        t = phase if phase <= 1.0 else (2.0 - phase)
        cx = 120.0 + t * max(80.0, width - 240.0)
        cy = height * 0.5 + 55.0 * math.sin(i * 0.10)
        centers.append((cx, cy))
        frames.append(
            make_scene_frame(
                width=width,
                height=height,
                red_center=(cx, cy),
                red_angle_deg=(i * 3.0) % 180.0 - 90.0,
                distractor_center=(width - 110.0, 95.0),
            )
        )

    # Periodic non-blocking mock grounder returning a realistic box around the visible target
    def instant_grounder(frame: np.ndarray, ts_ms: float, desc: str) -> GroundingResult:
        h, w = frame.shape[:2]
        idx = min(len(centers) - 1, max(0, int(round(ts_ms / 33.33))))
        cx, cy = centers[idx]
        x1 = max(0, int(cx - 58))
        y1 = max(0, int(cy - 58))
        x2 = min(w, int(cx + 58))
        y2 = min(h, int(cy + 58))
        return GroundingResult(
            found=True,
            confidence=0.95,
            bbox_norm=[x1 / w, y1 / h, x2 / w, y2 / h],
            bbox_px=[x1, y1, x2 - x1, y2 - y1],
            center_norm=[cx / w, cy / h],
            description=desc,
            timestamp_ms=ts_ms,
            received_wall_ms=time.perf_counter() * 1000.0,
            latency_ms=0.5,
            provider="benchmark-offline",
        )

    grounder = VisionGrounder(custom_grounder_fn=instant_grounder)
    tracker = SegmenterTracker(
        grounder=grounder,
        ground_interval_ms=2000.0,
        scale=scale,
    )

    latencies_ms: list[float] = []
    tracked_frames = 0
    prompt = "the red coffee mug near the left edge"

    try:
        # Warm-up frame + wait briefly for initial async grounding lock
        tracker.process_frame(frames[0], 0.0, prompt)
        time.sleep(0.02)

        for i, frame in enumerate(frames):
            t0 = time.perf_counter()
            res = tracker.process_frame(frame, (i + 1) * 33.33, prompt)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt_ms)
            if res["status"] == "TRACKING":
                tracked_frames += 1
    finally:
        tracker.close()

    arr = np.array(latencies_ms, dtype=np.float64)
    avg_ms = float(np.mean(arr))
    p95_ms = float(np.percentile(arr, 95))
    min_ms = float(np.min(arr))
    max_ms = float(np.max(arr))
    avg_fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0

    return {
        "frames": num_frames,
        "input_resolution": f"{width}x{height}",
        "scale": scale,
        "working_resolution": f"{int(round(width * scale))}x{int(round(height * scale))}",
        "tracked_frames": tracked_frames,
        "avg_latency_ms": round(avg_ms, 3),
        "p95_latency_ms": round(p95_ms, 3),
        "min_latency_ms": round(min_ms, 3),
        "max_latency_ms": round(max_ms, 3),
        "avg_fps": round(avg_fps, 2),
        "meets_15fps_target": avg_fps >= 15.0,
        "note": "Local CPU segmentation/tracking FPS only; external VLM API requests run asynchronously on a background thread.",
    }


def main() -> int:
    p = argparse.ArgumentParser(description="ATLAS-6R Level 3 CPU FPS Benchmark")
    p.add_argument("--frames", type=int, default=240)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--scale", type=float, default=1.0)
    args = p.parse_args()

    result = run_cpu_benchmark(
        num_frames=args.frames, width=args.width, height=args.height, scale=args.scale
    )
    print(json.dumps(result, indent=2))
    return 0 if result["meets_15fps_target"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
