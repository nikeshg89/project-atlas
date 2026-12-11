"""Generate deterministic synthetic test video and frame directory in candidate/vision/samples/."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

SAMPLES_DIR = Path(__file__).resolve().parent


def make_scene_frame(
    width: int = 640,
    height: int = 480,
    red_center: tuple[float, float] | None = (180.0, 240.0),
    red_angle_deg: float = 20.0,
    distractor_center: tuple[float, float] = (500.0, 140.0),
) -> np.ndarray:
    """Render a 640x480 tabletop scene with a rotated red mug/block, distractor, and subtle texture."""
    # Neutral light-gray tabletop background with gentle deterministic gradient
    y_grid, x_grid = np.mgrid[0:height, 0:width]
    bg = np.empty((height, width, 3), dtype=np.uint8)
    bg[:, :, 0] = np.clip(175 + (x_grid // 32), 0, 255).astype(np.uint8)
    bg[:, :, 1] = np.clip(178 + (y_grid // 32), 0, 255).astype(np.uint8)
    bg[:, :, 2] = np.clip(180 + ((x_grid + y_grid) // 64), 0, 255).astype(np.uint8)

    # Blue distractor block (should NOT be selected for "the red coffee mug")
    dx, dy = int(round(distractor_center[0])), int(round(distractor_center[1]))
    cv2.rectangle(bg, (dx - 32, dy - 32), (dx + 32, dy + 32), (210, 90, 40), -1)

    # Target: rotated red coffee mug silhouette (body + handle)
    if red_center is not None:
        cx, cy = float(red_center[0]), float(red_center[1])
        rect = ((cx, cy), (88.0, 56.0), float(red_angle_deg))
        box = np.int32(cv2.boxPoints(rect))
        cv2.fillPoly(bg, [box], (35, 35, 225))
        # Subtle handle protrusion along principal axis
        rad = math.radians(red_angle_deg)
        hx = int(round(cx + 48.0 * math.cos(rad)))
        hy = int(round(cy + 48.0 * math.sin(rad)))
        cv2.circle(bg, (hx, hy), 14, (35, 35, 225), 5)

    return bg


def generate_samples(num_frames: int = 60, base_dir: Path | None = None) -> tuple[Path, Path]:
    """Create test.mp4 and frames/*.png including an absence segment."""
    root = Path(base_dir) if base_dir is not None else SAMPLES_DIR
    frames_dir = root / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for old_png in frames_dir.glob("frame_*.png"):
        old_png.unlink()
    video_path = root / "test.mp4"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, 30.0, (640, 480))

    for i in range(num_frames):
        # Frames 24..37: object leaves/is occluded -> verifies TRACKING -> REACQUIRING -> LOST -> REACQUIRING -> TRACKING
        if 24 <= i <= 37:
            center = None
        else:
            cx = 110.0 + i * 6.8
            cy = 240.0 + 45.0 * math.sin(i * 0.14)
            center = (cx, cy)

        angle = (i * 2.5) % 180.0 - 90.0
        dist_cx = 520.0 - i * 3.0
        frame = make_scene_frame(
            red_center=center,
            red_angle_deg=angle,
            distractor_center=(dist_cx, 110.0),
        )
        writer.write(frame)
        cv2.imwrite(str(frames_dir / f"frame_{i:04d}.png"), frame)

    writer.release()
    return video_path, frames_dir


if __name__ == "__main__":
    vp, fd = generate_samples()
    print(f"Generated sample video: {vp}")
    print(f"Generated sample frames dir: {fd}")
