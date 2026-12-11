"""Asynchronous semantic grounding adapter for plain-English object descriptions.

Supports:
  - OpenAI-compatible Chat Completions Vision APIs
  - Google Gemini REST (`generateContent`) Vision APIs
  - Zero-credential local/offline deterministic cue-based grounding

All VLM/LLM calls run asynchronously on a background worker thread so the local
high-FPS segmentation/tracking loop never blocks waiting on network latency.
"""

from __future__ import annotations

import base64
import json
import os
import re
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np
import requests
from dotenv import load_dotenv

_MODULE_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _MODULE_DIR.parent.parent

# Load candidate/vision/.env first, then repo root .env without overriding real env vars
load_dotenv(_MODULE_DIR / ".env", override=False)
load_dotenv(_REPO_ROOT / ".env", override=False)


SYSTEM_GROUNDING_PROMPT = (
    "You are a precision universal robotic vision grounding module. Given an image frame "
    "and any plain-English object description, locate ONLY the requested target object itself. "
    "Do NOT include the user's hand, fingers, arm, face, shirt, or background in the bounding box "
    "unless the prompt explicitly asks for a person or body part. "
    "Respond ONLY with valid JSON matching this schema:\n"
    "{\n"
    '  "found": true or false,\n'
    '  "confidence": float in [0.0, 1.0],\n'
    '  "bbox_norm": [x_min, y_min, x_max, y_max] in [0.0, 1.0] or null,\n'
    '  "center_norm": [cx, cy] in [0.0, 1.0] or null,\n'
    '  "reference_points_norm": [[x1, y1], ...] interior points strictly on the object or [],\n'
    '  "color_hint": short color string or null,\n'
    '  "spatial_hint": short location phrase or null,\n'
    '  "occluded_by": brief occluder name (e.g. "hand") or null,\n'
    '  "label": short target object name,\n'
    '  "reason": brief justification\n'
    "}\n"
    "Coordinates use normalized image fractions in [0.0, 1.0] with origin at top-left "
    "(x=left->right, y=top->bottom). If the described object is NOT clearly visible, "
    "set found=false, confidence=0.0, bbox_norm=null, center_norm=null, reference_points_norm=[]."
)


@dataclass
class GroundingResult:
    found: bool
    confidence: float
    bbox_norm: Optional[list[float]]
    bbox_px: Optional[list[int]]
    center_norm: Optional[list[float]]
    description: str
    timestamp_ms: float
    received_wall_ms: float
    latency_ms: float
    provider: str
    reference_points_norm: Optional[list[list[float]]] = None
    reference_points_px: Optional[list[list[int]]] = None
    color_hint: Optional[str] = None
    spatial_hint: Optional[str] = None
    occluded_by: Optional[str] = None
    label: Optional[str] = None
    reason: Optional[str] = None
    raw: dict[str, Any] = field(default_factory=dict)


# HSV cue table: (hue_ranges [(lo, hi)], min_sat, max_sat, min_val, max_val)
# OpenCV Hue is [0, 179], Sat [0, 255], Val [0, 255]
_COLOR_CUES: dict[str, tuple[list[tuple[int, int]], int, int, int, int]] = {
    "red": ([(0, 12), (166, 179)], 70, 255, 50, 255),
    "crimson": ([(0, 10), (168, 179)], 80, 255, 40, 255),
    "orange": ([(10, 25)], 90, 255, 70, 255),
    "yellow": ([(22, 36)], 80, 255, 80, 255),
    "gold": ([(18, 34)], 70, 255, 70, 255),
    "green": ([(36, 86)], 55, 255, 45, 255),
    "lime": ([(36, 65)], 75, 255, 75, 255),
    "cyan": ([(82, 104)], 60, 255, 55, 255),
    "teal": ([(80, 102)], 55, 255, 40, 230),
    "blue": ([(98, 132)], 60, 255, 45, 255),
    "navy": ([(100, 132)], 65, 255, 25, 160),
    "purple": ([(130, 158)], 50, 255, 40, 255),
    "magenta": ([(148, 170)], 65, 255, 55, 255),
    "pink": ([(150, 175)], 35, 220, 110, 255),
    "silver": ([(0, 179)], 0, 55, 125, 235),
    "gray": ([(0, 179)], 0, 50, 65, 200),
    "grey": ([(0, 179)], 0, 50, 65, 200),
    "white": ([(0, 179)], 0, 45, 200, 255),
    "black": ([(0, 179)], 0, 255, 0, 55),
    "brown": ([(8, 24)], 60, 220, 30, 145),
}


def parse_prompt_cues(description: str) -> dict[str, Any]:
    """Extract general color, spatial, and person-exclusion cues without object-specific hardcoding."""
    text = (description or "").lower()
    tokens = set(re.findall(r"[a-z0-9_]+", text))

    colors = [c for c in _COLOR_CUES if c in tokens]

    spatial: list[str] = []
    if "left" in tokens:
        spatial.append("left")
    if "right" in tokens:
        spatial.append("right")
    if "top" in tokens or "upper" in tokens:
        spatial.append("top")
    if "bottom" in tokens or "lower" in tokens:
        spatial.append("bottom")
    if "center" in tokens or "middle" in tokens:
        spatial.append("center")

    # Suppress human skin unless the user explicitly asks for a person/body part or skin-toned color.
    person_targets = {"person", "human", "face", "hand", "palm", "finger", "fingers", "arm", "man", "woman", "boy", "girl", "pedestrian"}
    skin_colors = {"brown", "orange", "pink", "peach", "tan"}
    is_person_query = bool(tokens & person_targets)
    suppress_skin = (not is_person_query) and (not bool(set(colors) & skin_colors))

    return {
        "colors": colors,
        "spatial": spatial,
        "is_person_query": is_person_query,
        "suppress_skin": suppress_skin,
    }


def _extract_json_payload(raw_text: str) -> dict[str, Any]:
    """Parse JSON from a model response, stripping markdown code fences if present."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("Grounding JSON root must be an object.")
    return data


def _validate_and_norm_bbox(
    bbox_norm: Optional[list[Any]], width: int, height: int
) -> tuple[Optional[list[int]], Optional[list[float]]]:
    """Validate normalized grounding coordinates ([0,1] or [0,1000]) and reject invalid/degenerate boxes."""
    if not isinstance(bbox_norm, (list, tuple)) or len(bbox_norm) != 4:
        return None, None
    try:
        vals = [float(v) for v in bbox_norm]
    except (TypeError, ValueError):
        return None, None
    if not all(np.isfinite(v) for v in vals):
        return None, None

    x1, y1, x2, y2 = vals
    # Handle [0, 1000] normalized coordinates occasionally emitted by VLMs / Gemini box_2d
    if max(abs(x1), abs(y1), abs(x2), abs(y2)) > 1.5:
        x1, y1, x2, y2 = x1 / 1000.0, y1 / 1000.0, x2 / 1000.0, y2 / 1000.0

    # Reject completely out-of-frame or inverted coordinates before clamping
    if x2 <= x1 or y2 <= y1:
        return None, None
    if x2 <= 0.0 or y2 <= 0.0 or x1 >= 1.0 or y1 >= 1.0:
        return None, None

    x1 = max(0.0, min(1.0, x1))
    y1 = max(0.0, min(1.0, y1))
    x2 = max(0.0, min(1.0, x2))
    y2 = max(0.0, min(1.0, y2))
    if x2 <= x1 or y2 <= y1:
        return None, None

    px1 = int(round(x1 * width))
    py1 = int(round(y1 * height))
    px2 = int(round(x2 * width))
    py2 = int(round(y2 * height))
    bw = px2 - px1
    bh = py2 - py1
    # Reject sub-pixel slivers or degenerate whole-frame dummy boxes (>= 96% of frame)
    if bw < 4 or bh < 4:
        return None, None
    if (bw * bh) >= 0.96 * float(max(1, width * height)):
        return None, None

    norm_clean = [
        round(px1 / float(width), 5),
        round(py1 / float(height), 5),
        round((px1 + bw) / float(width), 5),
        round((py1 + bh) / float(height), 5),
    ]
    return [px1, py1, bw, bh], norm_clean


def _validate_reference_points(
    raw_points: Any,
    bbox_px: list[int],
    width: int,
    height: int,
) -> tuple[Optional[list[list[float]]], Optional[list[list[int]]]]:
    """Validate optional interior visual reference points from VLM grounding."""
    if not isinstance(raw_points, list) or not raw_points:
        return None, None
    bx, by, bw, bh = bbox_px
    pts_norm: list[list[float]] = []
    pts_px: list[list[int]] = []
    for pt in raw_points[:8]:
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            continue
        try:
            px_val, py_val = float(pt[0]), float(pt[1])
        except (TypeError, ValueError):
            continue
        if not (np.isfinite(px_val) and np.isfinite(py_val)):
            continue
        if max(abs(px_val), abs(py_val)) > 1.5:
            px_val, py_val = px_val / 1000.0, py_val / 1000.0
        if not (0.0 <= px_val <= 1.0 and 0.0 <= py_val <= 1.0):
            continue
        ix = int(round(px_val * width))
        iy = int(round(py_val * height))
        # Keep points near/inside grounded bbox
        if (bx - 4) <= ix <= (bx + bw + 4) and (by - 4) <= iy <= (by + bh + 4):
            pts_norm.append([round(px_val, 5), round(py_val, 5)])
            pts_px.append([max(0, min(width - 1, ix)), max(0, min(height - 1, iy))])
    if not pts_norm:
        return None, None
    return pts_norm, pts_px


class VisionGrounder:
    """Non-blocking plain-English semantic grounder with live VLM and offline adapters."""

    def __init__(
        self,
        offline: Optional[bool] = None,
        api_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        provider: Optional[str] = None,
        timeout_sec: Optional[float] = None,
        custom_grounder_fn: Optional[
            Callable[[np.ndarray, float, str], GroundingResult]
        ] = None,
    ) -> None:
        raw_provider = (
            provider if provider is not None else os.getenv("VISION_PROVIDER", "auto")
        ).strip().lower()
        gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        gemini_model = os.getenv("GEMINI_MODEL", "").strip()
        vision_key = os.getenv("VISION_API_KEY", "").strip()
        vision_url = os.getenv("VISION_API_URL", "").strip()
        vision_model = os.getenv("VISION_MODEL", "").strip()

        self._custom_grounder_fn = custom_grounder_fn
        self.timeout_sec = float(
            timeout_sec
            if timeout_sec is not None
            else (os.getenv("VISION_TIMEOUT_SEC", "12.0") or "12.0")
        )

        # Determine active provider and credentials cleanly
        if offline is True or raw_provider == "offline":
            self.provider = "offline"
            self.api_key = ""
            self.api_url = ""
            self.model = "local-cue-grounder"
        elif custom_grounder_fn is not None:
            self.provider = "custom"
            self.api_key = ""
            self.api_url = ""
            self.model = model or "custom-grounder"
        else:
            chosen_key = (api_key if api_key is not None else (gemini_key or vision_key)).strip()
            chosen_url = (api_url if api_url is not None else vision_url).strip()

            if not chosen_key:
                self.provider = "offline"
                self.api_key = ""
                self.api_url = ""
                self.model = "local-cue-grounder"
            elif raw_provider == "gemini" or (
                raw_provider == "auto"
                and (
                    bool(gemini_key and api_key is None)
                    or "generativelanguage.googleapis.com" in chosen_url.lower()
                    or "gemini" in (model or gemini_model or vision_model).lower()
                )
            ):
                self.provider = "gemini"
                self.api_key = (api_key if api_key is not None else (gemini_key or vision_key)).strip()
                self.model = (model or gemini_model or vision_model or "gemini-2.5-flash").strip()
                self.api_url = chosen_url or (
                    f"https://generativelanguage.googleapis.com/v1beta/models/"
                    f"{self.model}:generateContent"
                )
            elif chosen_url:
                self.provider = "openai"
                self.api_key = chosen_key
                self.api_url = chosen_url
                self.model = (model or vision_model or "gpt-4o-mini").strip()
            else:
                self.provider = "offline"
                self.api_key = ""
                self.api_url = ""
                self.model = "local-cue-grounder"

        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="atlas-vlm")
        self._lock = threading.Lock()
        self._in_flight: Optional[Future] = None
        self._latest_result: Optional[GroundingResult] = None
        self._latest_consumed_seq: int = 0
        self._result_seq: int = 0
        self._request_count: int = 0
        self._error_count: int = 0
        self._consecutive_errors: int = 0
        self._backoff_until_wall_ms: float = 0.0
        self._last_error: Optional[str] = None
        self._last_request_ts_ms: Optional[float] = None

    @property
    def is_offline(self) -> bool:
        return self.provider == "offline"

    @property
    def is_busy(self) -> bool:
        with self._lock:
            return self._in_flight is not None and not self._in_flight.done()

    @property
    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "provider": self.provider,
                "model": self.model if self.provider != "offline" else "local-cue-grounder",
                "requests": self._request_count,
                "errors": self._error_count,
                "last_error": self._last_error,
                "in_flight": self._in_flight is not None and not self._in_flight.done(),
            }

    def request_grounding_async(
        self, frame: np.ndarray, timestamp_ms: float, description: str
    ) -> bool:
        """Submit an asynchronous grounding request if none is currently in flight."""
        if frame is None or frame.size == 0:
            return False

        with self._lock:
            if self._in_flight is not None and not self._in_flight.done():
                return False
            now_wall_ms = time.perf_counter() * 1000.0
            if now_wall_ms < self._backoff_until_wall_ms:
                return False
            self._request_count += 1
            self._last_request_ts_ms = float(timestamp_ms)
            # Copy frame so main tracking loop never shares mutable buffer with worker
            frame_copy = frame.copy()
            fut = self._executor.submit(
                self._worker_run, frame_copy, float(timestamp_ms), str(description)
            )
            self._in_flight = fut
            return True

    def poll_latest(self, only_unread: bool = False) -> Optional[GroundingResult]:
        """Non-blocking check for the most recent completed grounding result."""
        with self._lock:
            if self._latest_result is None:
                return None
            if only_unread and self._latest_consumed_seq == self._result_seq:
                return None
            self._latest_consumed_seq = self._result_seq
            return self._latest_result

    def ground_sync(
        self, frame: np.ndarray, timestamp_ms: float, description: str
    ) -> GroundingResult:
        """Synchronous helper (useful for unit tests and initial startup warm-up)."""
        return self._execute_grounding(frame, float(timestamp_ms), str(description))

    def shutdown(self, wait: bool = False) -> None:
        self._executor.shutdown(wait=wait, cancel_futures=True)

    def _worker_run(
        self, frame: np.ndarray, timestamp_ms: float, description: str
    ) -> None:
        try:
            res = self._execute_grounding(frame, timestamp_ms, description)
            with self._lock:
                self._latest_result = res
                self._result_seq += 1
                self._consecutive_errors = 0
                self._backoff_until_wall_ms = 0.0
        except requests.HTTPError as exc:
            status_code = exc.response.status_code if exc.response is not None else 0
            retry_after_s = 0.0
            if exc.response is not None and "Retry-After" in exc.response.headers:
                try:
                    retry_after_s = float(exc.response.headers["Retry-After"])
                except ValueError:
                    retry_after_s = 0.0
            with self._lock:
                self._error_count += 1
                self._consecutive_errors += 1
                if status_code in (429, 500, 502, 503, 504):
                    wait_s = max(retry_after_s, min(15.0, 2.0 * (2 ** min(3, self._consecutive_errors - 1))))
                    self._backoff_until_wall_ms = time.perf_counter() * 1000.0 + wait_s * 1000.0
                self._last_error = f"HTTPError({status_code}): {exc}"
        except Exception as exc:  # noqa: BLE001 - never crash background worker silently
            with self._lock:
                self._error_count += 1
                self._consecutive_errors += 1
                wait_s = min(10.0, 1.5 * self._consecutive_errors)
                self._backoff_until_wall_ms = time.perf_counter() * 1000.0 + wait_s * 1000.0
                self._last_error = f"{type(exc).__name__}: {exc}"

    def _execute_grounding(
        self, frame: np.ndarray, timestamp_ms: float, description: str
    ) -> GroundingResult:
        t0 = time.perf_counter()
        if self._custom_grounder_fn is not None:
            res = self._custom_grounder_fn(frame, timestamp_ms, description)
            return res

        if self.provider == "offline":
            res = self._ground_offline(frame, timestamp_ms, description)
        elif self.provider == "gemini":
            res = self._ground_gemini(frame, timestamp_ms, description)
        else:
            res = self._ground_openai(frame, timestamp_ms, description)

        res.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        res.received_wall_ms = time.perf_counter() * 1000.0
        return res

    @staticmethod
    def _encode_frame_jpeg_b64(frame: np.ndarray, max_dim: int = 640) -> tuple[str, int, int]:
        h, w = frame.shape[:2]
        send_frame = frame
        if max(h, w) > max_dim:
            scale = max_dim / float(max(h, w))
            send_frame = cv2.resize(
                frame,
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        ok, buf = cv2.imencode(".jpg", send_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            raise RuntimeError("Failed to encode frame as JPEG for VLM request.")
        return base64.b64encode(buf.tobytes()).decode("ascii"), w, h

    def _build_result_from_json(
        self,
        data: dict[str, Any],
        width: int,
        height: int,
        timestamp_ms: float,
        description: str,
        provider: str,
    ) -> GroundingResult:
        found = bool(data.get("found", False))
        try:
            confidence = float(data.get("confidence", 0.0) or 0.0)
        except (TypeError, ValueError):
            confidence = 0.0
        if not np.isfinite(confidence):
            confidence = 0.0
        confidence = max(0.0, min(1.0, confidence))

        bbox_norm = data.get("bbox_norm")
        # Support Gemini native box_2d [y_min, x_min, y_max, x_max] fallback if bbox_norm omitted
        if bbox_norm is None and isinstance(data.get("box_2d"), (list, tuple)) and len(data["box_2d"]) == 4:
            ymin, xmin, ymax, xmax = data["box_2d"]
            bbox_norm = [xmin, ymin, xmax, ymax]

        bbox_px, bbox_norm_clean = (
            _validate_and_norm_bbox(bbox_norm, width, height)
            if (found and confidence >= 0.35)
            else (None, None)
        )
        if bbox_px is None or bbox_norm_clean is None:
            found = False
            confidence = 0.0
            center_norm_clean = None
            ref_norm = None
            ref_px = None
        else:
            bx, by, bw, bh = bbox_px
            ref_norm, ref_px = _validate_reference_points(
                data.get("reference_points_norm"), bbox_px, width, height
            )
            cn = data.get("center_norm")
            center_norm_clean = None
            if isinstance(cn, (list, tuple)) and len(cn) == 2:
                try:
                    cx_n, cy_n = float(cn[0]), float(cn[1])
                    if np.isfinite(cx_n) and np.isfinite(cy_n):
                        if max(abs(cx_n), abs(cy_n)) > 1.5:
                            cx_n, cy_n = cx_n / 1000.0, cy_n / 1000.0
                        x1n, y1n, x2n, y2n = bbox_norm_clean
                        # Validate that center_norm actually lies near/within the validated bbox
                        if (x1n - 0.05) <= cx_n <= (x2n + 0.05) and (y1n - 0.05) <= cy_n <= (y2n + 0.05):
                            center_norm_clean = [
                                round(max(0.0, min(1.0, cx_n)), 5),
                                round(max(0.0, min(1.0, cy_n)), 5),
                            ]
                except (TypeError, ValueError):
                    center_norm_clean = None
            if center_norm_clean is None:
                center_norm_clean = [
                    round((bx + bw * 0.5) / width, 5),
                    round((by + bh * 0.5) / height, 5),
                ]

        return GroundingResult(
            found=found,
            confidence=confidence,
            bbox_norm=bbox_norm_clean,
            bbox_px=bbox_px,
            center_norm=center_norm_clean,
            description=description,
            timestamp_ms=timestamp_ms,
            received_wall_ms=time.perf_counter() * 1000.0,
            latency_ms=0.0,
            provider=provider,
            reference_points_norm=ref_norm,
            reference_points_px=ref_px,
            color_hint=data.get("color_hint"),
            spatial_hint=data.get("spatial_hint"),
            occluded_by=data.get("occluded_by"),
            label=data.get("label"),
            reason=data.get("reason"),
            raw=data,
        )

    def _ground_openai(
        self, frame: np.ndarray, timestamp_ms: float, description: str
    ) -> GroundingResult:
        b64_img, w, h = self._encode_frame_jpeg_b64(frame)
        endpoint = self.api_url
        if not endpoint.endswith("/chat/completions"):
            endpoint = endpoint.rstrip("/") + "/chat/completions"

        payload = {
            "model": self.model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": SYSTEM_GROUNDING_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": f'Find the object matching: "{description}"',
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
                        },
                    ],
                },
            ],
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        resp = requests.post(
            endpoint, headers=headers, json=payload, timeout=self.timeout_sec
        )
        resp.raise_for_status()
        body = resp.json()
        text = body["choices"][0]["message"]["content"]
        parsed = _extract_json_payload(text)
        return self._build_result_from_json(
            parsed, w, h, timestamp_ms, description, "openai"
        )

    def _ground_gemini(
        self, frame: np.ndarray, timestamp_ms: float, description: str
    ) -> GroundingResult:
        b64_img, w, h = self._encode_frame_jpeg_b64(frame)
        endpoint = self.api_url
        if ":generateContent" not in endpoint:
            model_name = self.model or "gemini-2.5-flash"
            endpoint = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model_name}:generateContent"
            )

        payload = {
            "systemInstruction": {"parts": [{"text": SYSTEM_GROUNDING_PROMPT}]},
            "contents": [
                {
                    "parts": [
                        {"text": f'Find the object matching: "{description}"'},
                        {"inlineData": {"mimeType": "image/jpeg", "data": b64_img}},
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
            },
        }
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }
        resp = requests.post(
            endpoint, headers=headers, json=payload, timeout=self.timeout_sec
        )
        resp.raise_for_status()
        body = resp.json()
        candidates = body.get("candidates") or []
        if not candidates:
            prompt_fb = body.get("promptFeedback", {})
            raise ValueError(f"Gemini returned no candidates (feedback={prompt_fb}).")
        parts = (candidates[0].get("content") or {}).get("parts") or []
        text = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict)).strip()
        if not text:
            finish_reason = candidates[0].get("finishReason")
            raise ValueError(f"Gemini returned empty content parts (finishReason={finish_reason}).")
        parsed = _extract_json_payload(text)
        return self._build_result_from_json(
            parsed, w, h, timestamp_ms, description, "gemini"
        )

    @staticmethod
    def _score_spatial_cues(cx_n: float, cy_n: float, cues: dict[str, Any]) -> float:
        score = 0.0
        if "left" in cues["spatial"]:
            score += 0.35 * (1.0 - cx_n)
        if "right" in cues["spatial"]:
            score += 0.35 * cx_n
        if "top" in cues["spatial"]:
            score += 0.35 * (1.0 - cy_n)
        if "bottom" in cues["spatial"]:
            score += 0.35 * cy_n
        if "center" in cues["spatial"]:
            dist_c = float(np.hypot(cx_n - 0.5, cy_n - 0.5))
            score += 0.35 * max(0.0, 1.0 - 2.0 * dist_c)
        return score

    @staticmethod
    def compute_skin_mask(frame_bgr: np.ndarray, hsv: Optional[np.ndarray] = None) -> np.ndarray:
        """Estimate human skin pixels (YCrCb + HSV) to avoid confusing hands/faces with held objects."""
        ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
        skin_ycrcb = cv2.inRange(
            ycrcb,
            np.array([45, 133, 77], dtype=np.uint8),
            np.array([255, 173, 127], dtype=np.uint8),
        )
        if hsv is None:
            hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        sat_ok = cv2.inRange(hsv, np.array([0, 22, 45], dtype=np.uint8), np.array([179, 175, 255], dtype=np.uint8))
        return cv2.bitwise_and(skin_ycrcb, sat_ok)

    def _propose_universal_candidates(
        self,
        frame: np.ndarray,
        lab: np.ndarray,
        hsv: np.ndarray,
        cues: dict[str, Any],
    ) -> tuple[float, Optional[list[int]], Optional[tuple[float, float]], Optional[list[list[int]]]]:
        """Object-agnostic offline foreground proposal & scoring engine.

        Combines multi-channel edge contours, local contrast regions, high-pass ridge
        structures, and optional color/spatial cues under one uniform scoring model—with
        zero object-specific heuristics or hardcoded category branches.
        """
        h, w = frame.shape[:2]
        frame_area = float(h * w)
        min_area = max(96, int(0.0005 * frame_area))
        max_area = int((0.55 if cues["is_person_query"] else 0.42) * frame_area)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)

        # 1. Multi-channel boundary edges (Gray + Lab chroma)
        edges_g = cv2.Canny(blur, 38, 115)
        edges_a = cv2.Canny(lab[:, :, 1].astype(np.uint8), 32, 100)
        edges_b = cv2.Canny(lab[:, :, 2].astype(np.uint8), 32, 100)
        edges = cv2.bitwise_or(edges_g, cv2.bitwise_or(edges_a, edges_b))

        k_dil_3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        k_close_5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        k_open_3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        edges_dil = cv2.dilate(edges, k_dil_3, iterations=1)
        edge_closed = cv2.morphologyEx(edges_dil, cv2.MORPH_CLOSE, k_close_5)

        # 2. Skin exclusion map (only active when target is non-human & non-skin-colored)
        skin_mask = self.compute_skin_mask(frame, hsv=hsv)
        skin_bool = skin_mask > 0
        suppress_skin = bool(cues["suppress_skin"])
        if suppress_skin:
            k_skin = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
            k_dil_5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            thick_skin = cv2.dilate(cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, k_skin), k_dil_5)
        else:
            thick_skin = np.zeros((h, w), dtype=np.uint8)

        # 3. Local Lab background deviation (border median + local mean contrast)
        border_pixels = np.concatenate(
            [lab[0, :, :], lab[-1, :, :], lab[:, 0, :], lab[:, -1, :]], axis=0
        )
        bg_lab = np.median(border_pixels, axis=0)
        lab_dist_border = np.linalg.norm(lab - bg_lab[None, None, :], axis=2)

        local_bg = cv2.GaussianBlur(lab, (55, 55), 0)
        local_diff = np.linalg.norm(lab - local_bg, axis=2)

        saliency_mask = ((lab_dist_border > 18.0) | (local_diff > 15.0)).astype(np.uint8) * 255

        # 4. High-pass contrast structures (captures slender/small objects too without object hardcoding)
        k_hp = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29))
        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k_hp)
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k_hp)
        ridge_mask = (np.maximum(tophat, blackhat) > 22).astype(np.uint8) * 255

        # 5. Optional explicit color cues from prompt
        color_mask: Optional[np.ndarray] = None
        if cues["colors"]:
            color_mask = np.zeros((h, w), dtype=np.uint8)
            for cname in cues["colors"]:
                hue_ranges, s_min, s_max, v_min, v_max = _COLOR_CUES[cname]
                for h_lo, h_hi in hue_ranges:
                    sub = cv2.inRange(
                        hsv,
                        np.array([h_lo, s_min, v_min], dtype=np.uint8),
                        np.array([h_hi, s_max, v_max], dtype=np.uint8),
                    )
                    color_mask = cv2.bitwise_or(color_mask, sub)

        proposal_maps: list[np.ndarray] = []
        if color_mask is not None:
            cm = cv2.bitwise_and(color_mask, cv2.bitwise_not(thick_skin)) if suppress_skin else color_mask
            if any(c in ("silver", "gray", "grey", "white", "black") for c in cues["colors"]):
                cm = cv2.bitwise_and(cm, saliency_mask)
            cm_clean = cv2.morphologyEx(cv2.morphologyEx(cm, cv2.MORPH_OPEN, k_open_3), cv2.MORPH_CLOSE, k_close_5)
            proposal_maps.append(cm_clean)

        if suppress_skin:
            sal_ns = cv2.bitwise_and(saliency_mask, cv2.bitwise_not(thick_skin))
            ridge_ns = cv2.bitwise_and(ridge_mask, cv2.bitwise_not(thick_skin))
            edge_ns = cv2.bitwise_and(edge_closed, cv2.bitwise_not(thick_skin))
        else:
            sal_ns = saliency_mask
            ridge_ns = ridge_mask
            edge_ns = edge_closed

        proposal_maps.append(
            cv2.morphologyEx(cv2.morphologyEx(sal_ns, cv2.MORPH_OPEN, k_open_3), cv2.MORPH_CLOSE, k_close_5)
        )
        proposal_maps.append(
            cv2.morphologyEx(cv2.morphologyEx(ridge_ns, cv2.MORPH_OPEN, k_open_3), cv2.MORPH_CLOSE, k_close_5)
        )
        proposal_maps.append(edge_ns)

        raw_contours: list[np.ndarray] = []
        for pmap in proposal_maps:
            cnts, _ = cv2.findContours(pmap, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            raw_contours.extend(cnts)

        best_score = -1.0
        best_bbox: Optional[list[int]] = None
        best_center: Optional[tuple[float, float]] = None
        best_refs: Optional[list[list[int]]] = None
        seen_boxes: list[tuple[int, int, int, int]] = []

        for cnt in raw_contours:
            area = float(cv2.contourArea(cnt))
            if area < min_area or area > max_area:
                continue

            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bw < 8 or bh < 8:
                continue

            # Deduplicate near-identical candidate boxes
            dup = False
            for sx, sy, sw, sh in seen_boxes:
                if abs(bx - sx) < 10 and abs(by - sy) < 10 and abs(bw - sw) < 14 and abs(bh - sh) < 14:
                    dup = True
                    break
            if dup:
                continue
            seen_boxes.append((bx, by, bw, bh))

            edge_touches = int(bx <= 2) + int(by <= 2) + int(bx + bw >= w - 2) + int(by + bh >= h - 2)
            # Reject sprawling background walls / cropped clothing unless explicitly querying a person/color
            if not cues["is_person_query"]:
                if edge_touches >= 3 and area > 0.08 * frame_area:
                    continue
                if edge_touches >= 2 and area > 0.14 * frame_area and color_mask is None:
                    continue

            hull_area = float(cv2.contourArea(cv2.convexHull(cnt)))
            solidity = area / max(1.0, hull_area)
            if solidity < 0.48:
                continue

            rect = cv2.minAreaRect(cnt)
            rw, rh = rect[1]
            extent = area / max(1.0, rw * rh)

            # Perimeter alignment with image edges
            perim_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(perim_mask, [cnt], -1, 255, 2)
            perim_px = int(cv2.countNonZero(perim_mask))
            edge_support = float(cv2.countNonZero(cv2.bitwise_and(perim_mask, edges_dil))) / max(1, perim_px)

            # Local contrast against 12 px outer ring
            pad = 12
            rx0, ry0 = max(0, bx - pad), max(0, by - pad)
            rx1, ry1 = min(w, bx + bw + pad), min(h, by + bh + pad)
            local_mask = np.zeros((ry1 - ry0, rx1 - rx0), dtype=np.uint8)
            shifted_cnt = cnt - np.array([[[rx0, ry0]]], dtype=cnt.dtype)
            cv2.drawContours(local_mask, [shifted_cnt], -1, 255, -1)
            fg_roi = local_mask > 0
            ring_roi = ~fg_roi
            fg_count = int(np.sum(fg_roi))
            ring_count = int(np.sum(ring_roi))
            if fg_count < 36 or ring_count < 25:
                continue

            if suppress_skin:
                skin_frac = float(np.mean(skin_bool[ry0:ry1, rx0:rx1][fg_roi]))
                if skin_frac > 0.40:
                    continue
            else:
                skin_frac = 0.0

            roi_lab = lab[ry0:ry1, rx0:rx1]
            fg_med = np.median(roi_lab[fg_roi], axis=0)
            ring_med = np.median(roi_lab[ring_roi], axis=0)
            local_contrast = float(np.linalg.norm(fg_med - ring_med))
            if local_contrast < 13.5:
                continue

            c_bonus = 0.0
            if color_mask is not None:
                c_frac = float(np.mean(color_mask[ry0:ry1, rx0:rx1][fg_roi] > 0))
                if c_frac < 0.22:
                    continue
                c_bonus = 0.30 * c_frac
            elif edge_support < 0.30:
                continue

            m = cv2.moments(cnt)
            if m["m00"] > 0:
                cx = float(m["m10"]) / float(m["m00"])
                cy = float(m["m01"]) / float(m["m00"])
            else:
                cx = bx + bw * 0.5
                cy = by + bh * 0.5

            # Border-detached foreground objects score higher than large cropped scene regions
            border_penalty = 0.0
            if not cues["is_person_query"] and color_mask is None:
                if edge_touches >= 1 and (area / frame_area) > 0.09:
                    border_penalty = 0.32
                elif edge_touches >= 2:
                    border_penalty = 0.22
            detachment_bonus = 0.10 if edge_touches == 0 else 0.0

            contrast_score = min(1.0, local_contrast / 45.0)
            edge_score = min(1.0, edge_support)
            coherence_score = 0.55 * solidity + 0.45 * min(1.0, extent / 0.80)
            area_frac = area / frame_area
            size_score = min(1.0, area_frac / 0.025) if area_frac <= 0.18 else max(0.3, 1.0 - (area_frac - 0.18) * 2.5)

            score = (
                0.28 * contrast_score
                + 0.25 * edge_score
                + 0.20 * coherence_score
                + 0.12 * size_score
                + 0.10 * (1.0 - skin_frac)
                + detachment_bonus
                + c_bonus
                + self._score_spatial_cues(cx / float(w), cy / float(h), cues)
                - border_penalty
            )
            if score > best_score:
                best_score = score
                best_bbox = [bx, by, bw, bh]
                best_center = (cx / float(w), cy / float(h))
                # Pick interior foreground reference point strictly inside mask
                ys_in, xs_in = np.where(fg_roi)
                if len(xs_in) > 0:
                    mid_i = len(xs_in) // 2
                    best_refs = [
                        [max(0, min(w - 1, int(round(cx)))), max(0, min(h - 1, int(round(cy))))],
                        [int(rx0 + xs_in[mid_i]), int(ry0 + ys_in[mid_i])],
                    ]
                else:
                    best_refs = [[int(round(cx)), int(round(cy))]]

        return best_score, best_bbox, best_center, best_refs

    def _ground_offline(
        self, frame: np.ndarray, timestamp_ms: float, description: str
    ) -> GroundingResult:
        """Deterministic object-agnostic local cue grounder requiring zero external API credentials."""
        t0 = time.perf_counter()
        h, w = frame.shape[:2]
        cues = parse_prompt_cues(description)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)

        best_score, best_bbox, best_center, best_refs = self._propose_universal_candidates(
            frame, lab, hsv, cues
        )
        min_accept_score = 0.44 if cues["colors"] else 0.50

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if best_bbox is None or best_center is None or best_score < min_accept_score:
            return GroundingResult(
                found=False,
                confidence=0.0,
                bbox_norm=None,
                bbox_px=None,
                center_norm=None,
                description=description,
                timestamp_ms=timestamp_ms,
                received_wall_ms=time.perf_counter() * 1000.0,
                latency_ms=latency_ms,
                provider="offline",
                reference_points_norm=None,
                reference_points_px=None,
                color_hint=cues["colors"][0] if cues["colors"] else None,
                spatial_hint=" ".join(cues["spatial"]) if cues["spatial"] else None,
                label=description,
                reason="No confident foreground candidate matched offline visual cues.",
            )

        bx, by, bw, bh = best_bbox
        conf = round(max(0.35, min(0.95, best_score)), 3)
        ref_norm = (
            [[round(rx / float(w), 5), round(ry / float(h), 5)] for rx, ry in best_refs]
            if best_refs
            else None
        )
        return GroundingResult(
            found=True,
            confidence=conf,
            bbox_norm=[
                round(bx / w, 5),
                round(by / h, 5),
                round((bx + bw) / w, 5),
                round((by + bh) / h, 5),
            ],
            bbox_px=best_bbox,
            center_norm=[round(best_center[0], 5), round(best_center[1], 5)],
            description=description,
            timestamp_ms=timestamp_ms,
            received_wall_ms=time.perf_counter() * 1000.0,
            latency_ms=latency_ms,
            provider="offline",
            reference_points_norm=ref_norm,
            reference_points_px=best_refs,
            color_hint=cues["colors"][0] if cues["colors"] else None,
            spatial_hint=" ".join(cues["spatial"]) if cues["spatial"] else None,
            label=description,
            reason="Matched universal local contrast, boundary edges, and prompt cues offline.",
        )
