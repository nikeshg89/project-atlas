# ATLAS-6R Level 3 — Live Prompt-Driven Object Segmentation & Localization

Modular, CPU-friendly Python computer vision pipeline that accepts any plain-English object description (e.g., `"the red coffee mug near the left edge"`, `"the person holding a backpack"`, `"the silver wrench"`) and locates, segments, and tracks the target across video files, live webcams, and sequential frame directories through one unified API:

```python
process_frame(frame, timestamp, description) -> result
```

---

## 1. Architecture & Data Flow

```text
  Video / Webcam / Frame Dir
              │
              ▼
   process_frame(frame, timestamp_ms, description)
      ├──► [Async Background Worker] grounder.py (VisionGrounder)
      │       • OpenAI-compatible Chat Completions Vision API
      │       • Google Gemini REST (generateContent) API
      │       • Zero-credential offline color/saliency/spatial grounder
      │       (Never blocks the frame loop; updates latest GroundingResult)
      │
      └──► [Fast Local Loop @ ~78–114 FPS CPU] segmenter_tracker.py
              1. Poll latest completed GroundingResult (non-blocking)
              2. Predict ROI via Lucas-Kanade optical flow + damped velocity
              3. Segment target in Lab/HSV space (contrastive core vs bg ring)
              4. Clean binary mask: MORPH_OPEN → MORPH_CLOSE → 8-CC selection
              5. Temporal validation: anti-teleport, anti-spike, zero stale mask
              6. geometry.py: moments/PCA centroid, tight bbox, orientation_deg
              7. Emit out/tracks.jsonl + out/annotated.mp4 overlay
```

### Module Map (`candidate/vision/`)
- `grounder.py` — `VisionGrounder` async adapter (`VISION_API_URL`, `VISION_API_KEY`, `VISION_MODEL`, `VISION_PROVIDER`, `VISION_TIMEOUT_SEC`) + offline cue-based grounder.
- `segmenter_tracker.py` — `SegmenterTracker`, `process_frame`, and `render_overlay`.
- `geometry.py` — Central-moment / PCA spatial geometry extraction (`extract_mask_geometry`, `angular_diff_deg`, `canonicalize_axis_deg`).
- `runner.py` — Unified CLI for `--video`, `--live <cam_idx|frame_dir>`, `--offline`, and visual/JSONL outputs.
- `samples/generate_samples.py` — Deterministic synthetic 640×480 test generator (`samples/test.mp4`, `samples/frames/`).
- `tests/` — `test_geometry.py`, `test_tracking.py`, `test_pipeline.py`, and `benchmark.py`.
- `out/` — Default output directory containing `tracks.jsonl` and `annotated.mp4`.

---

## 2. Installation (Windows PowerShell)

**Requirements:** Python **3.10+** (verified on Python **3.11.9**; on systems where `python` points to Python 2.7, invoke `py -3`).

```powershell
cd candidate\vision
py -3 -m pip install -r requirements.txt
```

*(If `python` on your PATH is already Python 3.10+, replace `py -3` with `python`.)*

---

## 3. Environment & Gemini API Configuration (Windows PowerShell)

1. Copy `.env.example` to `.env` inside `candidate/vision/` (never commit `.env` or real keys):
   ```powershell
   cd candidate\vision
   Copy-Item .env.example .env
   ```
2. Configure your **Google Gemini API key** in `candidate\vision\.env` (or set it in your PowerShell session):
   ```env
   GEMINI_API_KEY=your-gemini-api-key-here
   GEMINI_MODEL=gemini-2.5-flash
   VISION_PROVIDER=auto
   VISION_TIMEOUT_SEC=12.0
   ```
   Or via PowerShell environment variables (no file edits needed):
   ```powershell
   $env:GEMINI_API_KEY="your-gemini-api-key-here"
   $env:GEMINI_MODEL="gemini-2.5-flash"
   ```
   - **OpenAI-compatible override (optional):** Set `VISION_PROVIDER=openai`, `VISION_API_URL`, `VISION_API_KEY`, and `VISION_MODEL` in `.env`.
3. **Offline / Zero-Credential Mode:** Leave `GEMINI_API_KEY` and `VISION_API_KEY` empty or pass `--offline` on the CLI to use the local cue-based grounder without external API credentials.

---

## 4. Running the Pipeline

### Live Webcam Detection with Gemini API (Recommended)
```powershell
cd candidate\vision
py -3 runner.py --prompt "Detect the pen held in front of the camera." --live 0 --display --ground-interval-ms 1200
```
Other natural-language webcam examples:
```powershell
py -3 runner.py --prompt "Find my power adapter." --live 0 --display
py -3 runner.py --prompt "Detect the mobile phone in my hand." --live 0 --display
py -3 runner.py --prompt "Find the ID card." --live 0 --display
py -3 runner.py --prompt "Track the red bottle." --live 0 --display
```
*(Press `q` or `ESC` to stop live capture cleanly.)*

### Video File (Offline Mode)
```powershell
py -3 runner.py --prompt "the red coffee mug near the left edge" --video samples/test.mp4 --offline
```

### Video File (Live Gemini API via `.env`)
```powershell
py -3 runner.py --prompt "the silver wrench" --video path\to\clip.mp4
```

### Sequential Frame Directory
```powershell
py -3 runner.py --prompt "the red coffee mug near the left edge" --live samples/frames --offline
```

### Optional CLI Flags
- `--offline` — Force offline semantic grounding.
- `--provider <auto|gemini|openai|offline>` — Override provider selection from `.env`.
- `--output <dir>` — Custom output directory (default: `candidate/vision/out`).
- `--scale <float>` — Working resolution scale factor (default: `1.0`).
- `--sample-every <int>` — Process every Nth input frame (default: `1`).
- `--max-frames <int>` — Stop after N processed frames.
- `--ground-interval-ms <float>` — Async keyframe re-grounding interval in ms (default: `1500.0`).
- `--display` — Display live annotated preview window (target name, mask, yellow contour, green bbox, centroid, orientation arrow, status, FPS, Gemini response age).

---

## 5. Tests & CPU-Only FPS Benchmark

Run all automated tests (zero API credentials required):
```powershell
py -3 -m pytest tests -v
```
Or run individual test modules:
```powershell
py -3 tests/test_geometry.py
py -3 tests/test_tracking.py
py -3 tests/test_pipeline.py
```

Run the sustained CPU-only FPS benchmark at `640×480` (measures local segmentation & tracking loop independently of slow external VLM HTTP calls):
```powershell
py -3 tests/benchmark.py
```

**Measured Local Results (Python 3.11.9, CPU-only, 640×480, `scale=1.0`):**
- `pytest tests -v`: **11/11 passed** (geometry, occlusion recovery, async non-blocking VLM, ID-card isolation, horizontal pen-in-hand isolation, and Gemini adapter/rate-limit tests)
- `tests/benchmark.py` (240 frames): **`85.75 FPS`** (`avg_latency_ms = 11.662 ms`, `p95_latency_ms = 15.036 ms`, `tracked_frames = 240/240`)
- `runner.py --video samples/test.mp4 --offline` (60 frames): **`109.07 FPS`** (`avg_latency_ms = 9.169 ms`, `p95_latency_ms = 14.202 ms`)

---

## 6. Output Files

1. **`candidate/vision/out/tracks.jsonl`** — One valid JSON object per processed frame (`NaN`/`Infinity` forbidden; missing values serialized as `null`):
   - `frame_idx`, `timestamp_ms`, `status` (`TRACKING` | `REACQUIRING` | `LOST`)
   - `centroid_px` (`[cx, cy]`), `centroid_norm` (`[cx_norm, cy_norm]` in `[0, 1]`)
   - `bbox` (`[x, y, w, h]`), `orientation_deg` (PCA axis in `(-90°, +90°]` or `null` when near-circular)
   - `area_px`, `area_pct`, `fps_instant`, `vlm_sync_age_ms`, `displacement_px`, `velocity_px_per_sec`
2. **`candidate/vision/out/annotated.mp4`** — Annotated video displaying the semi-transparent segmentation mask, cleaned contour, tight bounding box, centroid crosshair, principal-axis orientation arrow, status badge, instantaneous FPS, and VLM sync age.

---

## 7. Orientation Convention, Limitations & Troubleshooting

- **Orientation Convention (`geometry.py`):** Principal-axis angle is computed from central image moments `0.5 * atan2(2 * mu11, mu20 - mu02)` in `(-90°, +90°]` clockwise from `+x` (image `+y` down), modulo `180°`. Near-circular masks (`anisotropy < 0.08`) set `orientation_reliable = false` and `orientation_deg = null`.
- **Limitations:**
  - **Offline mode has limited semantic understanding:** Offline grounding relies on deterministic HSV color, Lab local contrast, morphological top-hat/black-hat elongation (`_propose_elongated_candidates`), edge-bounded rectangularity (`_propose_rectangular_candidates`), skin suppression, and spatial cues—it does **not** perform open-vocabulary semantic recognition. In cluttered scenes with multiple similarly shaped objects (e.g., a pen next to a ruler/cable, or an ID card next to a book), use the **Gemini API** (`GEMINI_API_KEY` in `.env`) for true semantic grounding.
  - Under extreme full-frame lighting shifts, local Lab tracking waits for the next periodic async Gemini/VLM refresh (`--ground-interval-ms`) to recalibrate its appearance model.
- **Troubleshooting:**
  - If `python` fails with `ImportError: No module named cv2` on Windows, verify `python --version` (Python 2.7 may be first on PATH) and run with `py -3`.
  - If webcam `--live 0` fails in a headless container or without hardware attached, test with `--live samples/frames` or `--video samples/test.mp4`.
