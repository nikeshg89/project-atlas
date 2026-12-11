"""High-FPS local segmentation, mask cleaning, optical-flow tracking, and common process_frame API."""

from __future__ import annotations

import math
import time
from typing import Any, Optional

import cv2
import numpy as np

from geometry import extract_mask_geometry
from grounder import _COLOR_CUES, GroundingResult, VisionGrounder, parse_prompt_cues


class SegmenterTracker:
    """Fast local segmentation and temporal mask tracker paired with async VLM grounding."""

    def __init__(
        self,
        grounder: Optional[VisionGrounder] = None,
        ground_interval_ms: float = 1500.0,
        lost_reground_interval_ms: float = 350.0,
        reacquiring_grace_frames: int = 4,
        min_area_px: int = 36,
        scale: float = 1.0,
    ) -> None:
        self.grounder = grounder if grounder is not None else VisionGrounder()
        self.ground_interval_ms = float(ground_interval_ms)
        self.lost_reground_interval_ms = float(lost_reground_interval_ms)
        self.reacquiring_grace_frames = int(reacquiring_grace_frames)
        self.min_area_px = int(min_area_px)
        self.scale = float(scale)

        # Morphology kernels for mandatory mask denoising
        self._k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

        # Tracking & appearance state
        self.status: str = "REACQUIRING"
        self._initialized: bool = False
        self._miss_streak: int = 0
        self._reacquire_confirm_count: int = 0
        self._frame_idx: int = 0
        self._last_description: Optional[str] = None
        self._prompt_cues: dict[str, Any] = {
            "colors": [],
            "spatial": [],
            "shape": None,
            "suppress_skin": False,
        }

        # Appearance model (multi-prototype Lab + optional HSV hue-sat)
        self._target_lab: Optional[np.ndarray] = None
        self._fg_lab_modes: Optional[np.ndarray] = None
        self._target_lab_tol: float = 24.0
        self._bg_lab: Optional[np.ndarray] = None
        self._bg_lab_modes: Optional[np.ndarray] = None
        self._hsv_hist: Optional[np.ndarray] = None
        self._target_is_chromatic: bool = True
        self._expected_area_px: Optional[float] = None
        self._expected_extent: Optional[float] = None
        self._expected_thickness: Optional[float] = None
        self._last_bbox: Optional[list[int]] = None
        self._last_centroid_px: Optional[list[float]] = None
        self._last_valid_ts_ms: Optional[float] = None
        self._last_velocity_px_s: tuple[float, float] = (0.0, 0.0)
        self._last_verification_conf: float = 0.0

        # Optical flow state
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_flow_pts: Optional[np.ndarray] = None

        # Grounding synchronization state
        self._last_grounding: Optional[GroundingResult] = None
        self._last_ground_req_ts_ms: Optional[float] = None
        self._last_wall_time: Optional[float] = None

    def reset(self) -> None:
        self.status = "REACQUIRING"
        self._initialized = False
        self._miss_streak = 0
        self._reacquire_confirm_count = 0
        self._frame_idx = 0
        self._target_lab = None
        self._fg_lab_modes = None
        self._bg_lab = None
        self._bg_lab_modes = None
        self._hsv_hist = None
        self._target_is_chromatic = True
        self._expected_area_px = None
        self._expected_extent = None
        self._expected_thickness = None
        self._last_bbox = None
        self._last_centroid_px = None
        self._last_valid_ts_ms = None
        self._last_velocity_px_s = (0.0, 0.0)
        self._last_verification_conf = 0.0
        self._prev_gray = None
        self._prev_flow_pts = None
        self._last_grounding = None
        self._last_ground_req_ts_ms = None
        self._last_wall_time = None

    def close(self) -> None:
        self.grounder.shutdown(wait=False)

    def _prepare_frame(self, frame: np.ndarray) -> np.ndarray:
        if self.scale != 1.0 and self.scale > 0.0:
            h, w = frame.shape[:2]
            nw = max(32, int(round(w * self.scale)))
            nh = max(32, int(round(h * self.scale)))
            return cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
        return frame

    def _should_request_grounding(self, timestamp_ms: float) -> bool:
        if self.grounder.is_busy:
            return False
        if self._last_ground_req_ts_ms is None:
            return True
        elapsed = timestamp_ms - self._last_ground_req_ts_ms
        if self.status in ("LOST", "REACQUIRING"):
            return elapsed >= self.lost_reground_interval_ms
        return elapsed >= self.ground_interval_ms

    @staticmethod
    def _quantize_lab_modes(pixels_lab: np.ndarray, max_k: int = 3) -> np.ndarray:
        """Extract up to max_k dominant Lab color prototypes quickly via strided k-means."""
        pts = pixels_lab.reshape(-1, 3).astype(np.float32)
        n = pts.shape[0]
        if n == 0:
            return np.zeros((1, 3), dtype=np.float32)
        if n > 360:
            step = max(1, n // 360)
            pts = pts[::step][:360]
            n = pts.shape[0]
        k = min(max_k, max(1, n // 12))
        if k <= 1 or float(np.std(pts)) < 1.5:
            return np.median(pts, axis=0, keepdims=True).astype(np.float32)
        try:
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 8, 1.0)
            _, _, centers = cv2.kmeans(pts, k, None, criteria, 1, cv2.KMEANS_PP_CENTERS)
            return centers.astype(np.float32)
        except cv2.error:
            return np.median(pts, axis=0, keepdims=True).astype(np.float32)

    @staticmethod
    def _fill_small_holes(mask_u8: np.ndarray, forbid_mask: Optional[np.ndarray] = None, max_hole_ratio: float = 0.14) -> np.ndarray:
        """Fill small enclosed interior gaps (text/logo/glare) without crossing exterior boundary."""
        h, w = mask_u8.shape[:2]
        if h < 4 or w < 4:
            return mask_u8
        contours, hierarchy = cv2.findContours(mask_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None or not contours:
            return mask_u8
        out = mask_u8.copy()
        hier = hierarchy[0]
        total_fg = float(max(1, int(cv2.countNonZero(mask_u8))))
        for idx, h_row in enumerate(hier):
            # Child contour (hole) has parent != -1
            if h_row[3] != -1:
                hole_area = float(cv2.contourArea(contours[idx]))
                if 1.0 <= hole_area <= max_hole_ratio * total_fg:
                    if forbid_mask is not None:
                        hx, hy, hw, hh = cv2.boundingRect(contours[idx])
                        sub_forbid = forbid_mask[hy : hy + hh, hx : hx + hw]
                        if sub_forbid.size > 0 and float(np.mean(sub_forbid)) > 0.35:
                            continue
                    cv2.drawContours(out, [contours[idx]], -1, 255, -1)
        return out

    def _learn_appearance_from_bbox(
        self,
        frame_bgr: np.ndarray,
        bbox_px: list[int],
        reference_points_px: Optional[list[list[int]]] = None,
    ) -> Optional[tuple[np.ndarray, dict[str, Any]]]:
        """Extract genuine multi-modal foreground mask inside grounded bbox while rejecting tiny patches."""
        h, w = frame_bgr.shape[:2]
        bx, by, bw, bh = bbox_px
        bx = max(0, min(w - 1, bx))
        by = max(0, min(h - 1, by))
        bw = max(2, min(w - bx, bw))
        bh = max(2, min(h - by, bh))
        bbox_area = float(bw * bh)

        # Expanded search ROI around grounded bbox
        pad_x = max(18, int(round(bw * 0.35)))
        pad_y = max(18, int(round(bh * 0.35)))
        rx0 = max(0, bx - pad_x)
        ry0 = max(0, by - pad_y)
        rx1 = min(w, bx + bw + pad_x)
        ry1 = min(h, by + bh + pad_y)
        rw, rh = rx1 - rx0, ry1 - ry0

        roi_bgr = frame_bgr[ry0:ry1, rx0:rx1]
        roi_lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)

        # Multi-mode background estimation from outer ring outside grounded bbox
        bx0_l = bx - rx0
        by0_l = by - ry0
        bg_mask = np.ones((rh, rw), dtype=np.uint8)
        bg_mask[by0_l : by0_l + bh, bx0_l : bx0_l + bw] = 0
        if np.any(bg_mask):
            bg_pixels = roi_lab[bg_mask > 0]
        else:
            bg_pixels = np.concatenate(
                [roi_lab[0, :], roi_lab[-1, :], roi_lab[:, 0], roi_lab[:, -1]], axis=0
            )
        bg_lab = np.median(bg_pixels, axis=0).astype(np.float32)
        bg_modes = self._quantize_lab_modes(bg_pixels, max_k=4)

        bg_min_dist = np.min(
            np.linalg.norm(roi_lab[:, :, None, :] - bg_modes[None, None, :, :], axis=3),
            axis=2,
        )

        suppress_skin = bool(self._prompt_cues.get("suppress_skin", True))
        roi_skin = VisionGrounder.compute_skin_mask(roi_bgr, hsv=roi_hsv) if suppress_skin else None
        if roi_skin is not None:
            k_sk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            k_d3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            roi_skin_sup = cv2.dilate(cv2.morphologyEx(roi_skin, cv2.MORPH_OPEN, k_sk), k_d3) > 0
            box_skin = roi_skin_sup[by0_l : by0_l + bh, bx0_l : bx0_l + bw]
        else:
            roi_skin_sup = None
            box_skin = None

        box_bg_dist = bg_min_dist[by0_l : by0_l + bh, bx0_l : bx0_l + bw]
        box_hsv = roi_hsv[by0_l : by0_l + bh, bx0_l : bx0_l + bw]
        box_lab = roi_lab[by0_l : by0_l + bh, bx0_l : bx0_l + bw]

        # Build foreground seed evidence (color cues + reference points + local contrast + edges)
        seed_mask = np.zeros((bh, bw), dtype=bool)
        if reference_points_px:
            rad = max(4, min(12, int(round(0.08 * min(bw, bh)))))
            ref_u8 = np.zeros((bh, bw), dtype=np.uint8)
            for rpt in reference_points_px:
                rpx = int(round(rpt[0] - bx))
                rpy = int(round(rpt[1] - by))
                if 0 <= rpx < bw and 0 <= rpy < bh:
                    cv2.circle(ref_u8, (rpx, rpy), rad, 255, -1)
            ref_bool = ref_u8 > 0
            if box_skin is not None:
                ref_bool = ref_bool & (~box_skin)
            seed_mask |= ref_bool

        if self._prompt_cues.get("colors"):
            cue_m = np.zeros((bh, bw), dtype=np.uint8)
            for cname in self._prompt_cues["colors"]:
                if cname not in _COLOR_CUES:
                    continue
                hue_ranges, s_min, s_max, v_min, v_max = _COLOR_CUES[cname]
                for h_lo, h_hi in hue_ranges:
                    sub = cv2.inRange(
                        box_hsv,
                        np.array([h_lo, s_min, v_min], dtype=np.uint8),
                        np.array([h_hi, s_max, v_max], dtype=np.uint8),
                    )
                    cue_m = cv2.bitwise_or(cue_m, sub)
            if box_skin is not None:
                cue_m[box_skin] = 0
            if int(cv2.countNonZero(cue_m)) >= max(12, int(0.03 * bbox_area)):
                seed_mask |= cue_m > 0

        thresh = max(14.0, float(np.percentile(box_bg_dist, 55)))
        salient = box_bg_dist >= thresh
        if box_skin is not None:
            non_skin_salient = salient & (~box_skin)
            if int(np.sum(non_skin_salient)) >= max(12, int(0.03 * bbox_area)):
                salient = non_skin_salient
        seed_mask |= salient

        if int(np.sum(seed_mask)) < max(12, int(0.04 * bbox_area)):
            core_w = max(2, int(round(bw * 0.50)))
            core_h = max(2, int(round(bh * 0.50)))
            cx0 = (bw - core_w) // 2
            cy0 = (bh - core_h) // 2
            seed_mask[cy0 : cy0 + core_h, cx0 : cx0 + core_w] = True
            if box_skin is not None and int(np.sum(seed_mask & (~box_skin))) >= 12:
                seed_mask = seed_mask & (~box_skin)

        fg_pixels_seed = box_lab[seed_mask]
        fg_modes = self._quantize_lab_modes(fg_pixels_seed, max_k=3)
        target_lab = np.median(fg_pixels_seed, axis=0).astype(np.float32)

        fg_dists_all = np.min(
            np.linalg.norm(roi_lab[:, :, None, :] - fg_modes[None, None, :, :], axis=3),
            axis=2,
        )
        fg_dists_seed = fg_dists_all[by0_l : by0_l + bh, bx0_l : bx0_l + bw][seed_mask]
        mad = float(np.median(fg_dists_seed)) if fg_dists_seed.size else 9.0
        contrast_sep = float(
            np.median(
                np.min(
                    np.linalg.norm(fg_modes[:, None, :] - bg_modes[None, :, :], axis=2),
                    axis=1,
                )
            )
        )
        tol = max(16.0, min(36.0, mad * 2.2 + 12.0))
        if contrast_sep > 20.0:
            tol = min(tol, contrast_sep * 0.62)

        # Restrict extraction to slightly padded grounded bbox
        in_ground = np.zeros((rh, rw), dtype=bool)
        gx0 = max(0, bx0_l - 4)
        gy0 = max(0, by0_l - 4)
        gx1 = min(rw, bx0_l + bw + 4)
        gy1 = min(rh, by0_l + bh + 4)
        in_ground[gy0:gy1, gx0:gx1] = True

        # Candidate mask 1: multi-mode Lab + HSV backprojection
        med_sat = float(np.median(box_hsv[seed_mask][:, 1])) if int(np.sum(seed_mask)) > 0 else float(np.median(box_hsv[:, :, 1]))
        is_chromatic = med_sat >= 42.0
        hist = None
        fg_prob = None
        if is_chromatic:
            hist = cv2.calcHist([box_hsv], [0, 1], seed_mask.astype(np.uint8) * 255, [18, 16], [0, 180, 0, 256])
            cv2.normalize(hist, hist, 0, 255, cv2.NORM_MINMAX)
            fg_prob = cv2.calcBackProject([roi_hsv], [0, 1], hist, [0, 180, 0, 256], 1)

        if contrast_sep > 14.0:
            if fg_prob is not None:
                lab_fg = ((fg_dists_all <= tol) | ((fg_prob >= 70) & (bg_min_dist > 16.0))) & (
                    fg_dists_all <= bg_min_dist * 0.98 + 3.0
                )
            else:
                lab_fg = (fg_dists_all <= tol) & (fg_dists_all <= bg_min_dist * 0.98 + 3.0)
        else:
            lab_fg = (fg_dists_all <= tol) | (fg_prob >= 80 if fg_prob is not None else False)
        lab_fg = lab_fg & in_ground
        if roi_skin_sup is not None:
            lab_fg_ns = lab_fg & (~roi_skin_sup)
            if int(np.sum(lab_fg_ns)) >= self.min_area_px:
                lab_fg = lab_fg_ns

        mask_candidates: list[np.ndarray] = [
            self._fill_small_holes(self._clean_roi_mask(lab_fg.astype(np.uint8) * 255), roi_skin_sup)
        ]

        # Candidate mask 2: Fast downscaled GrabCut when bbox is moderately large (handles textured multi-color objects
        # such as college ID cards, phones, laptops without fragmenting into a 60 px patch!)
        lab_fill_frac = float(cv2.countNonZero(mask_candidates[0])) / max(1.0, bbox_area)
        if bbox_area >= 400.0 and (lab_fill_frac < 0.35 or bw >= 48 or bh >= 48):
            try:
                max_side = max(rw, rh)
                g_scale = min(1.0, 128.0 / float(max_side))
                gw = max(24, int(round(rw * g_scale)))
                gh = max(24, int(round(rh * g_scale)))
                small_bgr = cv2.resize(roi_bgr, (gw, gh), interpolation=cv2.INTER_AREA)

                gc_init = np.full((gh, gw), cv2.GC_BGD, dtype=np.uint8)
                sbx0 = max(0, int(round(bx0_l * g_scale)))
                sby0 = max(0, int(round(by0_l * g_scale)))
                sbx1 = min(gw, max(sbx0 + 2, int(round((bx0_l + bw) * g_scale))))
                sby1 = min(gh, max(sby0 + 2, int(round((by0_l + bh) * g_scale))))

                # Outer inset slightly probable bg, interior probable fg, strong contrastive seeds definite fg
                gc_init[max(0, sby0 - 2) : min(gh, sby1 + 2), max(0, sbx0 - 2) : min(gw, sbx1 + 2)] = cv2.GC_PR_BGD
                gc_init[sby0:sby1, sbx0:sbx1] = cv2.GC_PR_FGD

                seed_full = np.zeros((rh, rw), dtype=np.uint8)
                seed_full[by0_l : by0_l + bh, bx0_l : bx0_l + bw][seed_mask] = 255
                seed_small = cv2.resize(seed_full, (gw, gh), interpolation=cv2.INTER_NEAREST) > 0
                gc_init[seed_small] = cv2.GC_FGD

                if roi_skin_sup is not None:
                    skin_small = cv2.resize(roi_skin_sup.astype(np.uint8) * 255, (gw, gh), interpolation=cv2.INTER_NEAREST) > 0
                    gc_init[skin_small] = cv2.GC_BGD

                has_bg = np.any((gc_init == cv2.GC_BGD) | (gc_init == cv2.GC_PR_BGD))
                has_fg = np.any((gc_init == cv2.GC_FGD) | (gc_init == cv2.GC_PR_FGD))
                if has_bg and has_fg:
                    bgd_model = np.zeros((1, 65), dtype=np.float64)
                    fgd_model = np.zeros((1, 65), dtype=np.float64)
                    cv2.grabCut(small_bgr, gc_init, None, bgd_model, fgd_model, 2, cv2.GC_INIT_WITH_MASK)
                    gc_bin_small = np.where(
                        (gc_init == cv2.GC_FGD) | (gc_init == cv2.GC_PR_FGD),
                        np.uint8(255),
                        np.uint8(0),
                    )
                    gc_bin = cv2.resize(gc_bin_small, (rw, rh), interpolation=cv2.INTER_NEAREST)
                    gc_bool = (gc_bin > 0) & in_ground
                    if roi_skin_sup is not None:
                        gc_bool_ns = gc_bool & (~roi_skin_sup)
                        if int(np.sum(gc_bool_ns)) >= self.min_area_px:
                            gc_bool = gc_bool_ns
                    gc_clean = self._fill_small_holes(
                        self._clean_roi_mask(gc_bool.astype(np.uint8) * 255),
                        roi_skin_sup,
                    )
                    mask_candidates.append(gc_clean)
            except cv2.error:
                pass

        # Evaluate candidate masks and pick the highest-quality component agreeing with grounded box
        pred_center_local = (bx0_l + bw * 0.5, by0_l + bh * 0.5)
        best_roi_mask: Optional[np.ndarray] = None
        best_info: Optional[dict[str, Any]] = None
        best_init_rank = -1.0

        for cand_roi in mask_candidates:
            sel_mask, comp_info = self._select_best_component(
                cand_roi,
                pred_center_local,
                expected_area=bbox_area * 0.65,
                roi_lab=roi_lab,
                target_lab=target_lab,
                fg_lab_modes=fg_modes,
                bg_lab=bg_lab,
                bg_lab_modes=bg_modes,
                roi_skin=roi_skin,
                frame_area=float(h * w),
                is_grounding_init=True,
                grounded_bbox_local=[bx0_l, by0_l, bw, bh],
            )
            if sel_mask is None or comp_info is None:
                continue
            comp_area = float(comp_info["area"])
            if comp_area > 1.55 * bbox_area:
                continue
            # Scale-aware rejection of tiny fragments inside large grounded boxes (kills 60px ID card false positives!)
            span_ratio = comp_info.get("span_ratio", 0.0)
            fill_ratio = comp_area / max(1.0, bbox_area)
            if bbox_area >= 400.0 and (fill_ratio < 0.08 or span_ratio < 0.30):
                continue

            # Rank multi-candidate masks by bbox IoU agreement + local contrast separation
            iou_local = comp_info.get("ground_iou", 0.0)
            contrast_n = min(1.0, comp_info.get("local_contrast", 0.0) / 35.0)
            rank = 0.50 * iou_local + 0.30 * contrast_n + 0.20 * comp_info.get("score", 0.0)
            if rank > best_init_rank:
                best_init_rank = rank
                best_roi_mask = sel_mask
                best_info = comp_info

        if best_roi_mask is None or best_info is None:
            return None

        # Refine multi-mode Lab & HSV stats strictly from the verified segmented object pixels
        fg_pixels_lab = roi_lab[best_roi_mask > 0]
        if fg_pixels_lab.shape[0] >= 12:
            fg_modes = self._quantize_lab_modes(fg_pixels_lab, max_k=3)
            target_lab = np.median(fg_pixels_lab, axis=0).astype(np.float32)
            fg_dists = np.min(
                np.linalg.norm(fg_pixels_lab[:, None, :] - fg_modes[None, :, :], axis=2),
                axis=1,
            )
            tol = max(16.0, min(38.0, float(np.percentile(fg_dists, 90)) + 10.0))
            contrast_sep = float(
                np.median(
                    np.min(
                        np.linalg.norm(fg_modes[:, None, :] - bg_modes[None, :, :], axis=2),
                        axis=1,
                    )
                )
            )
            if contrast_sep > 18.0:
                tol = min(tol, contrast_sep * 0.62)
            med_sat = float(np.median(roi_hsv[best_roi_mask > 0][:, 1]))
            is_chromatic = med_sat >= 42.0
            if is_chromatic:
                hist = cv2.calcHist(
                    [roi_hsv], [0, 1], best_roi_mask, [18, 16], [0, 180, 0, 256]
                )
                cv2.normalize(hist, hist, 0, 255, cv2.NORM_MINMAX)
            else:
                hist = None

        self._target_lab = target_lab
        self._fg_lab_modes = fg_modes
        self._target_lab_tol = tol
        self._bg_lab = bg_lab
        self._bg_lab_modes = bg_modes
        self._hsv_hist = hist
        self._target_is_chromatic = is_chromatic
        self._expected_extent = best_info.get("extent")
        self._expected_thickness = best_info.get("thickness")

        full_mask = np.zeros((h, w), dtype=np.uint8)
        full_mask[ry0:ry1, rx0:rx1] = best_roi_mask
        return full_mask, best_info

    def _clean_roi_mask(self, raw_mask: np.ndarray) -> np.ndarray:
        """Mandatory morphological cleaning: opening (noise removal) then closing (gap fill)."""
        opened = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, self._k_open)
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, self._k_close)
        return closed

    def _select_best_component(
        self,
        cleaned_mask: np.ndarray,
        pred_center_local: tuple[float, float],
        expected_area: Optional[float],
        roi_lab: np.ndarray,
        target_lab: np.ndarray,
        bg_lab: Optional[np.ndarray],
        fg_lab_modes: Optional[np.ndarray] = None,
        bg_lab_modes: Optional[np.ndarray] = None,
        roi_skin: Optional[np.ndarray] = None,
        frame_area: Optional[float] = None,
        is_grounding_init: bool = False,
        grounded_bbox_local: Optional[list[int]] = None,
    ) -> tuple[Optional[np.ndarray], Optional[dict[str, Any]]]:
        """Connected-component filtering using scale-aware size, position, appearance, local contrast, and skin purity."""
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            cleaned_mask, connectivity=8
        )
        if num_labels <= 1:
            return None, None

        rh, rw = cleaned_mask.shape[:2]
        roi_area = float(max(1, rh * rw))
        roi_diag = max(1.0, math.hypot(rw, rh))
        is_person = bool(self._prompt_cues.get("is_person_query", False))
        suppress_skin = bool(self._prompt_cues.get("suppress_skin", True))
        max_frame_area = (0.55 if is_person else 0.38) * frame_area if frame_area else float("inf")

        fg_modes = fg_lab_modes if fg_lab_modes is not None else target_lab.reshape(1, 3)
        bg_modes = (
            bg_lab_modes
            if bg_lab_modes is not None
            else (bg_lab.reshape(1, 3) if bg_lab is not None else None)
        )
        if bg_modes is not None:
            contrast_sep = float(
                np.median(
                    np.min(np.linalg.norm(fg_modes[:, None, :] - bg_modes[None, :, :], axis=2), axis=1)
                )
            )
        else:
            contrast_sep = 0.0

        min_area = self.min_area_px
        if expected_area and not is_grounding_init:
            min_area = max(self.min_area_px, int(0.22 * expected_area))
        elif grounded_bbox_local is not None:
            g_area_loc = float(grounded_bbox_local[2] * grounded_bbox_local[3])
            if g_area_loc >= 400.0:
                min_area = max(self.min_area_px, int(0.08 * g_area_loc))

        best_score = -1.0
        best_idx = -1
        best_info: Optional[dict[str, Any]] = None

        for idx in range(1, num_labels):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area < min_area or area > max_frame_area:
                continue
            if expected_area and not is_grounding_init:
                if area > 2.35 * expected_area or area < 0.25 * expected_area:
                    continue

            bx = int(stats[idx, cv2.CC_STAT_LEFT])
            by = int(stats[idx, cv2.CC_STAT_TOP])
            bw = int(stats[idx, cv2.CC_STAT_WIDTH])
            bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
            edge_touches = int(bx <= 1) + int(by <= 1) + int(bx + bw >= rw - 1) + int(by + bh >= rh - 1)
            if edge_touches >= 3 and area > 0.65 * roi_area and not is_person:
                continue

            cx, cy = float(centroids[idx][0]), float(centroids[idx][1])
            dist_pred = math.hypot(cx - pred_center_local[0], cy - pred_center_local[1])
            if not is_grounding_init and dist_pred > max(70.0, 0.58 * roi_diag):
                continue

            comp_bool = labels == idx
            skin_frac = 0.0
            if suppress_skin and roi_skin is not None:
                skin_frac = float(np.mean(roi_skin[comp_bool] > 0))
                if skin_frac > 0.42:
                    continue

            comp_lab = roi_lab[comp_bool]
            # Multi-mode foreground error: min distance to learned object color clusters
            if comp_lab.shape[0] > 400:
                sample_lab = comp_lab[:: max(1, comp_lab.shape[0] // 400)]
            else:
                sample_lab = comp_lab
            fg_dists = np.min(
                np.linalg.norm(sample_lab[:, None, :] - fg_modes[None, :, :], axis=2),
                axis=1,
            )
            target_err = float(np.median(fg_dists))
            if target_err > min(44.0, max(28.0, self._target_lab_tol * 1.45)):
                continue

            bg_err = 50.0
            if bg_modes is not None and contrast_sep > 14.0:
                bg_dists = np.min(
                    np.linalg.norm(sample_lab[:, None, :] - bg_modes[None, :, :], axis=2),
                    axis=1,
                )
                bg_err = float(np.median(bg_dists))
                if bg_err < 10.0 or target_err > bg_err * 1.05:
                    continue

            # Measure immediate outer ring contrast around component (10 px band inside ROI)
            pad = 10
            rx0, ry0 = max(0, bx - pad), max(0, by - pad)
            rx1, ry1 = min(rw, bx + bw + pad), min(rh, by + bh + pad)
            sub_fg = comp_bool[ry0:ry1, rx0:rx1]
            sub_ring = ~sub_fg
            if int(np.sum(sub_ring)) >= 16:
                fg_med_loc = np.median(roi_lab[ry0:ry1, rx0:rx1][sub_fg], axis=0)
                ring_med_loc = np.median(roi_lab[ry0:ry1, rx0:rx1][sub_ring], axis=0)
                local_contrast = float(np.linalg.norm(fg_med_loc - ring_med_loc))
            else:
                local_contrast = bg_err

            # Shape metrics (extent, solidity, aspect, thickness)
            comp_u8 = np.where(comp_bool, np.uint8(255), np.uint8(0))
            cnts, _ = cv2.findContours(comp_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            extent = 0.0
            solidity = 0.0
            aspect = 1.0
            thickness = float(min(bw, bh))
            if cnts:
                cnt = max(cnts, key=cv2.contourArea)
                rect_w, rect_h = cv2.minAreaRect(cnt)[1]
                rect_area = float(rect_w * rect_h)
                length = max(float(rect_w), float(rect_h))
                thickness = min(float(rect_w), float(rect_h))
                if thickness > 1.0:
                    aspect = length / thickness
                if rect_area > 1.0:
                    extent = float(area) / rect_area
                hull_area = float(cv2.contourArea(cv2.convexHull(cnt)))
                if hull_area > 1.0:
                    solidity = float(area) / hull_area

            # Scale-invariant thickness guard when tracking an originally slender target (prevents merging with holding hand)
            if not is_grounding_init and self._expected_thickness is not None and self._expected_thickness <= 36.0:
                if thickness > max(58.0, 2.2 * self._expected_thickness):
                    continue

            ground_iou = 0.0
            span_ratio = 1.0
            if grounded_bbox_local is not None:
                ground_iou = self._bbox_iou([bx, by, bw, bh], grounded_bbox_local)
                span_ratio = max(bw, bh) / float(max(1, max(grounded_bbox_local[2], grounded_bbox_local[3])))
                g_area_loc = float(max(1, grounded_bbox_local[2] * grounded_bbox_local[3]))
                if g_area_loc >= 400.0 and span_ratio < 0.30:
                    continue

            pos_score = max(0.0, 1.0 - dist_pred / (0.65 * roi_diag))
            app_score = max(0.0, 1.0 - target_err / 48.0)
            if expected_area and expected_area > 0:
                size_score = min(area, expected_area) / float(max(area, expected_area))
            else:
                size_score = min(1.0, area / 2000.0)
            contrast_score = min(1.0, local_contrast / 35.0)
            shape_score = 0.55 * solidity + 0.45 * min(1.0, extent / 0.85)

            score = (
                0.30 * pos_score
                + 0.25 * app_score
                + 0.20 * size_score
                + 0.15 * contrast_score
                + 0.10 * shape_score
                + 0.20 * ground_iou
                - 0.22 * skin_frac
            )
            if score > best_score:
                best_score = score
                best_idx = idx
                best_info = {
                    "area": area,
                    "cx_local": cx,
                    "cy_local": cy,
                    "dist_pred": dist_pred,
                    "target_err": target_err,
                    "bg_err": bg_err,
                    "local_contrast": local_contrast,
                    "extent": extent,
                    "solidity": solidity,
                    "aspect": aspect,
                    "thickness": thickness,
                    "skin_frac": skin_frac,
                    "ground_iou": ground_iou,
                    "span_ratio": span_ratio,
                    "score": score,
                }

        if best_idx < 1 or best_info is None:
            return None, None

        out_mask = np.where(labels == best_idx, np.uint8(255), np.uint8(0))
        return out_mask, best_info

    def _predict_centroid(
        self, curr_gray: np.ndarray, timestamp_ms: float
    ) -> tuple[float, float]:
        """Optical-flow-assisted centroid prediction with damped velocity fallback."""
        assert self._last_centroid_px is not None
        px, py = float(self._last_centroid_px[0]), float(self._last_centroid_px[1])

        if (
            self._prev_gray is not None
            and self._prev_flow_pts is not None
            and len(self._prev_flow_pts) >= 4
        ):
            next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                self._prev_gray,
                curr_gray,
                self._prev_flow_pts,
                None,
                winSize=(15, 15),
                maxLevel=2,
            )
            if next_pts is not None and status is not None:
                valid = status.reshape(-1) == 1
                if int(np.sum(valid)) >= 3:
                    deltas = next_pts[valid].reshape(-1, 2) - self._prev_flow_pts[valid].reshape(-1, 2)
                    med_dx = float(np.median(deltas[:, 0]))
                    med_dy = float(np.median(deltas[:, 1]))
                    if math.hypot(med_dx, med_dy) < 120.0:
                        return px + med_dx, py + med_dy

        if self._last_valid_ts_ms is not None and timestamp_ms > self._last_valid_ts_ms:
            dt = min(0.25, (timestamp_ms - self._last_valid_ts_ms) / 1000.0)
            return (
                px + 0.6 * self._last_velocity_px_s[0] * dt,
                py + 0.6 * self._last_velocity_px_s[1] * dt,
            )
        return px, py

    def _segment_local_roi(
        self,
        frame_bgr: np.ndarray,
        pred_cx: float,
        pred_cy: float,
        expanded: bool = False,
    ) -> Optional[tuple[np.ndarray, dict[str, Any]]]:
        """Fast ROI-based multi-mode appearance segmentation + morphology + connected component selection."""
        if self._target_lab is None or self._last_bbox is None:
            return None

        h, w = frame_bgr.shape[:2]
        _, _, bw, bh = self._last_bbox
        scale_mul = 3.0 if expanded else 2.1
        win_w = max(120, int(round(max(bw, 48) * scale_mul)))
        win_h = max(120, int(round(max(bh, 48) * scale_mul)))

        rx0 = max(0, int(round(pred_cx - win_w * 0.5)))
        ry0 = max(0, int(round(pred_cy - win_h * 0.5)))
        rx1 = min(w, rx0 + win_w)
        ry1 = min(h, ry0 + win_h)
        if rx1 - rx0 < 16 or ry1 - ry0 < 16:
            return None

        roi_bgr = frame_bgr[ry0:ry1, rx0:rx1]
        roi_lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

        fg_modes = (
            self._fg_lab_modes
            if self._fg_lab_modes is not None
            else self._target_lab.reshape(1, 3)
        )
        fg_dist = np.min(
            np.linalg.norm(roi_lab[:, :, None, :] - fg_modes[None, None, :, :], axis=3),
            axis=2,
        )
        bg_modes = (
            self._bg_lab_modes
            if self._bg_lab_modes is not None
            else (self._bg_lab.reshape(1, 3) if self._bg_lab is not None else None)
        )
        if bg_modes is not None:
            contrast_sep = float(
                np.median(
                    np.min(np.linalg.norm(fg_modes[:, None, :] - bg_modes[None, :, :], axis=2), axis=1)
                )
            )
        else:
            contrast_sep = 0.0

        if bg_modes is not None and contrast_sep > 14.0:
            bg_dist = np.min(
                np.linalg.norm(roi_lab[:, :, None, :] - bg_modes[None, None, :, :], axis=3),
                axis=2,
            )
            raw_fg = (fg_dist <= self._target_lab_tol) & (fg_dist <= bg_dist * 0.96 + 3.0)
        else:
            raw_fg = fg_dist <= self._target_lab_tol

        if self._target_is_chromatic and self._hsv_hist is not None and not np.any(raw_fg):
            roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
            fg_prob = cv2.calcBackProject([roi_hsv], [0, 1], self._hsv_hist, [0, 180, 0, 256], 1)
            raw_fg = (fg_prob >= 75) & (fg_dist <= self._target_lab_tol * 1.40)

        roi_skin = None
        skin_sup = None
        if self._prompt_cues.get("suppress_skin", True):
            roi_skin = VisionGrounder.compute_skin_mask(roi_bgr)
            k_sk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            k_d3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            skin_sup = cv2.dilate(cv2.morphologyEx(roi_skin, cv2.MORPH_OPEN, k_sk), k_d3) > 0
            raw_fg = raw_fg & (~skin_sup)

        cleaned_roi = self._fill_small_holes(
            self._clean_roi_mask(raw_fg.astype(np.uint8) * 255),
            forbid_mask=skin_sup,
        )
        pred_local = (pred_cx - rx0, pred_cy - ry0)
        best_roi, comp_info = self._select_best_component(
            cleaned_roi,
            pred_local,
            expected_area=self._expected_area_px,
            roi_lab=roi_lab,
            target_lab=self._target_lab,
            bg_lab=self._bg_lab,
            fg_lab_modes=fg_modes,
            bg_lab_modes=bg_modes,
            roi_skin=roi_skin,
            frame_area=float(h * w),
            is_grounding_init=False,
        )
        if best_roi is None or comp_info is None:
            return None

        full_mask = np.zeros((h, w), dtype=np.uint8)
        full_mask[ry0:ry1, rx0:rx1] = best_roi
        return full_mask, comp_info

    def _verify_detection(
        self,
        geom: dict[str, Any],
        comp_info: dict[str, Any],
        frame_shape: tuple[int, ...],
        timestamp_ms: float,
        used_grounding_init: bool,
        new_grounding: Optional[GroundingResult],
    ) -> tuple[bool, float, str, dict[str, Any]]:
        """Scale-aware multi-factor detection verifier.

        Evaluates:
          1. Agreement with grounding (bbox fill ratio, span, center consistency, and recency)
          2. Segmentation quality (local Lab contrast vs outer ring, target fit, skin purity, solidity)
          3. Temporal & size consistency (no impossible collapse, explosion, or teleport)
        """
        h, w = int(frame_shape[0]), int(frame_shape[1])
        frame_area = float(max(1, h * w))
        frame_diag = max(1.0, math.hypot(w, h))
        area_px = float(geom.get("area_px") or 0)
        bbox = geom.get("bbox")
        centroid = geom.get("centroid_px")

        if area_px < self.min_area_px or bbox is None or centroid is None:
            return False, 0.0, "empty_or_invalid_mask", {}

        mx, my, mw, mh = bbox
        cx, cy = float(centroid[0]), float(centroid[1])
        g = self._last_grounding

        # 1. Grounding agreement & scale-aware tiny-fragment rejection
        ground_score = 0.45
        fill_ratio = 1.0
        span_ratio = 1.0
        ground_iou = 0.0
        if g is not None and g.found and g.bbox_px is not None:
            gx, gy, gw, gh = g.bbox_px
            g_area = float(max(1, gw * gh))
            g_age_ms = max(0.0, timestamp_ms - g.timestamp_ms)
            recency = math.exp(-g_age_ms / 4500.0)
            fill_ratio = area_px / g_area
            span_ratio = max(mw, mh) / float(max(1, max(gw, gh)))
            ground_iou = self._bbox_iou(bbox, g.bbox_px)
            c_dist = math.hypot(cx - (gx + gw * 0.5), cy - (gy + gh * 0.5))
            inside_tol = max(16.0, 0.25 * max(gw, gh))
            inside_box = (gx - inside_tol <= cx <= gx + gw + inside_tol) and (
                gy - inside_tol <= cy <= gy + gh + inside_tol
            )

            # Strictly block tiny patch false positives inside a much larger grounded region
            if (used_grounding_init or g_age_ms <= 900.0) and g_area >= 400.0:
                if fill_ratio < 0.08 or span_ratio < 0.30 or area_px > 1.65 * g_area:
                    return False, 0.0, "scale_mismatch_tiny_or_oversized_vs_grounding", {
                        "fill_ratio": round(fill_ratio, 4),
                        "span_ratio": round(span_ratio, 4),
                    }
                if not inside_box and ground_iou <= 0.02:
                    return False, 0.0, "outside_grounded_region", {}

            dist_n = min(1.0, c_dist / max(24.0, math.hypot(gw, gh)))
            geom_agree = max(ground_iou, 0.72 * (1.0 - dist_n) if inside_box else 0.0)
            ground_score = recency * (0.45 * g.confidence + 0.55 * geom_agree) + (1.0 - recency) * 0.50
        else:
            # No positive grounding backing: guard against tiny ambient noise specks
            if area_px < max(self.min_area_px, int(0.0005 * frame_area)):
                return False, 0.0, "ungrounded_tiny_speck", {}

        # Fresh explicit negative grounding on uninitialized or poorly segmented region rejects false locks
        if new_grounding is not None and not new_grounding.found:
            ground_score *= 0.25

        # 2. Segmentation quality (local ring contrast, appearance error, solidity, non-skin purity)
        local_contrast = float(comp_info.get("local_contrast", 0.0))
        target_err = float(comp_info.get("target_err", 40.0))
        bg_err = float(comp_info.get("bg_err", local_contrast))
        solidity = float(comp_info.get("solidity", 0.0))
        skin_frac = float(comp_info.get("skin_frac", 0.0))

        if local_contrast < 10.0 and bg_err < 10.0:
            return False, 0.0, "low_foreground_background_contrast", {}
        if solidity < 0.38:
            return False, 0.0, "incoherent_fragmented_mask", {}
        if bool(self._prompt_cues.get("suppress_skin", True)) and skin_frac > 0.42:
            return False, 0.0, "skin_occluder_contamination", {}

        contrast_q = min(1.0, local_contrast / 32.0)
        fit_q = max(0.0, 1.0 - target_err / 45.0)
        seg_score = 0.40 * contrast_q + 0.30 * fit_q + 0.15 * min(1.0, solidity / 0.85) + 0.15 * (1.0 - skin_frac)

        # 3. Size & shape consistency
        if self._expected_area_px is not None and self._expected_area_px > 0 and not used_grounding_init:
            area_ratio = min(area_px, self._expected_area_px) / float(max(area_px, self._expected_area_px))
        elif g is not None and g.found and g.bbox_px is not None:
            area_ratio = min(1.0, fill_ratio / 0.45) if fill_ratio <= 1.0 else max(0.3, 1.0 - (fill_ratio - 1.0))
        else:
            area_ratio = min(1.0, area_px / max(1.0, 0.002 * frame_area))
        size_shape_score = 0.65 * area_ratio + 0.35 * min(1.0, solidity)

        # 4. Temporal continuity & jump/spike checks
        temp_score = 0.78 if used_grounding_init else 0.90
        if self._initialized and self.status in ("TRACKING", "REACQUIRING") and self._last_centroid_px is not None:
            dt_scale = 1.0
            if self._last_valid_ts_ms is not None and timestamp_ms > self._last_valid_ts_ms:
                dt_scale = max(1.0, (timestamp_ms - self._last_valid_ts_ms) / 33.33)
            max_dim = max(self._last_bbox[2], self._last_bbox[3]) if self._last_bbox else 60
            max_jump = max(90.0, 0.22 * frame_diag, 1.8 * max_dim) * min(4.0, dt_scale)
            jump = math.hypot(cx - self._last_centroid_px[0], cy - self._last_centroid_px[1])
            if jump > max_jump:
                return False, 0.0, "temporal_teleport_rejected", {"jump_px": round(jump, 2)}
            if (
                self._expected_area_px is not None
                and self._expected_area_px > 0
                and (area_px > 2.6 * self._expected_area_px or area_px < 0.25 * self._expected_area_px)
            ):
                return False, 0.0, "temporal_area_spike_or_collapse", {"area_px": area_px}
            temp_score = max(0.25, 1.0 - (jump / max(1.0, max_jump))) * (0.5 + 0.5 * area_ratio)

        ver_conf = round(
            max(
                0.0,
                min(
                    1.0,
                    0.32 * ground_score
                    + 0.34 * seg_score
                    + 0.20 * size_shape_score
                    + 0.14 * temp_score,
                ),
            ),
            3,
        )
        details = {
            "ground_score": round(ground_score, 3),
            "seg_score": round(seg_score, 3),
            "size_shape_score": round(size_shape_score, 3),
            "temp_score": round(temp_score, 3),
            "fill_ratio": round(fill_ratio, 3),
            "span_ratio": round(span_ratio, 3),
            "local_contrast": round(local_contrast, 2),
        }
        if ver_conf < 0.28:
            return False, ver_conf, "verification_confidence_too_low", details
        return True, ver_conf, "verified", details

    def _sample_flow_points(self, gray: np.ndarray, mask: np.ndarray) -> Optional[np.ndarray]:
        pts = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=24,
            qualityLevel=0.05,
            minDistance=7,
            mask=mask,
        )
        if pts is not None and len(pts) >= 4:
            return pts.astype(np.float32)

        # Deterministic interior grid fallback for textureless synthetic objects
        ys, xs = np.where(mask > 0)
        if len(xs) < 6:
            return None
        step = max(1, len(xs) // 16)
        sampled = np.stack([xs[::step][:16], ys[::step][:16]], axis=1).astype(np.float32)
        return sampled.reshape(-1, 1, 2)

    @staticmethod
    def _bbox_iou(box_a: list[int], box_b: list[int]) -> float:
        ax, ay, aw, ah = box_a
        bx, by, bw, bh = box_b
        ix0 = max(ax, bx)
        iy0 = max(ay, by)
        ix1 = min(ax + aw, bx + bw)
        iy1 = min(ay + ah, by + bh)
        iw = max(0, ix1 - ix0)
        ih = max(0, iy1 - iy0)
        inter = iw * ih
        union = aw * ah + bw * bh - inter
        return inter / float(union) if union > 0 else 0.0

    def process_frame(
        self, frame: np.ndarray, timestamp: float, description: str
    ) -> dict[str, Any]:
        """Process a single BGR frame and return mask, structured spatial metrics, and verification confidence."""
        t_start = time.perf_counter()
        timestamp_ms = float(timestamp)
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("process_frame received an empty or invalid frame.")

        if description != self._last_description:
            self._last_description = description
            self._prompt_cues = parse_prompt_cues(description)

        work_frame = self._prepare_frame(frame)
        h, w = work_frame.shape[:2]
        curr_gray = cv2.cvtColor(work_frame, cv2.COLOR_BGR2GRAY)

        # 1. Poll any newly completed asynchronous VLM/offline grounding result (non-blocking)
        new_grounding = self.grounder.poll_latest(only_unread=True)
        if new_grounding is not None:
            self._last_grounding = new_grounding

        # 2. Schedule asynchronous grounding when needed (never blocks this frame!)
        if self._should_request_grounding(timestamp_ms):
            if self.grounder.request_grounding_async(work_frame, timestamp_ms, description):
                self._last_ground_req_ts_ms = timestamp_ms

        # 3. Produce candidate binary mask from local tracker and/or newly arrived grounding
        candidate_mask: Optional[np.ndarray] = None
        comp_info: Optional[dict[str, Any]] = None
        used_grounding_init = False

        if new_grounding is not None and new_grounding.found and new_grounding.confidence >= 0.35:
            need_relock = (
                not self._initialized
                or self.status == "LOST"
                or (
                    self.status == "TRACKING"
                    and self._last_bbox is not None
                    and new_grounding.bbox_px is not None
                    and self._bbox_iou(self._last_bbox, new_grounding.bbox_px) < 0.05
                    and (timestamp_ms - new_grounding.timestamp_ms) < 120.0
                )
            )
            if need_relock and new_grounding.bbox_px is not None:
                learned = self._learn_appearance_from_bbox(
                    work_frame,
                    new_grounding.bbox_px,
                    reference_points_px=new_grounding.reference_points_px,
                )
                if learned is not None:
                    candidate_mask, comp_info = learned
                    used_grounding_init = True

        if candidate_mask is None and self._initialized and self._last_centroid_px is not None:
            pred_cx, pred_cy = self._predict_centroid(curr_gray, timestamp_ms)
            seg_out = self._segment_local_roi(
                work_frame,
                pred_cx,
                pred_cy,
                expanded=(self.status != "TRACKING"),
            )
            if seg_out is not None:
                candidate_mask, comp_info = seg_out

        # 4. Extract geometry & run genuine multi-factor verification
        prev_c = self._last_centroid_px if self.status == "TRACKING" else None
        prev_ts = self._last_valid_ts_ms if self.status == "TRACKING" else None
        geom = extract_mask_geometry(
            candidate_mask,
            work_frame.shape,
            timestamp_ms,
            prev_centroid_px=prev_c,
            prev_timestamp_ms=prev_ts,
        )

        verified = False
        ver_conf = 0.0
        ver_reason = "no_candidate"
        ver_details: dict[str, Any] = {}
        if candidate_mask is not None and comp_info is not None:
            verified, ver_conf, ver_reason, ver_details = self._verify_detection(
                geom,
                comp_info,
                work_frame.shape,
                timestamp_ms,
                used_grounding_init,
                new_grounding,
            )

        # Final oversized-background check using general query type (never object-specific)
        if verified and candidate_mask is not None:
            is_person = bool(self._prompt_cues.get("is_person_query", False))
            max_allowed = (0.55 if is_person else 0.38) * float(h * w)
            if geom["area_px"] > max_allowed:
                verified = False
                ver_conf = 0.0
                ver_reason = "oversized_region_rejected"

        if not verified:
            candidate_mask = None
            geom = extract_mask_geometry(None, work_frame.shape, timestamp_ms)

        # 5. State transitions (TRACKING | REACQUIRING | LOST) with zero fake/stale masks
        if candidate_mask is not None and verified and geom["area_px"] >= self.min_area_px:
            was_lost = self.status == "LOST"
            self._miss_streak = 0
            self._last_verification_conf = ver_conf

            if ver_conf < 0.45:
                # Uncertain / low-confidence detection stays in REACQUIRING instead of claiming TRACKING
                self._initialized = True
                self.status = "REACQUIRING"
                self._reacquire_confirm_count = 0
            elif not self._initialized:
                self._initialized = True
                self.status = "TRACKING"
                self._reacquire_confirm_count = 0
            elif was_lost:
                # Require 1 confirmation frame in REACQUIRING before entering TRACKING
                self.status = "REACQUIRING"
                self._reacquire_confirm_count = 1
            elif self.status == "REACQUIRING":
                self._reacquire_confirm_count += 1
                if self._reacquire_confirm_count >= 1:
                    self.status = "TRACKING"
                    self._reacquire_confirm_count = 0
            else:
                self.status = "TRACKING"

            # Update tracked kinematic & appearance state
            if (
                self._last_centroid_px is not None
                and self._last_valid_ts_ms is not None
                and timestamp_ms > self._last_valid_ts_ms
            ):
                dt_s = (timestamp_ms - self._last_valid_ts_ms) / 1000.0
                vx = (geom["centroid_px"][0] - self._last_centroid_px[0]) / dt_s
                vy = (geom["centroid_px"][1] - self._last_centroid_px[1]) / dt_s
                self._last_velocity_px_s = (vx, vy)

            self._last_centroid_px = geom["centroid_px"]
            self._last_bbox = geom["bbox"]
            self._last_valid_ts_ms = timestamp_ms
            if self._expected_area_px is None:
                self._expected_area_px = float(geom["area_px"])
            else:
                self._expected_area_px = 0.85 * self._expected_area_px + 0.15 * float(geom["area_px"])

            self._prev_flow_pts = self._sample_flow_points(curr_gray, candidate_mask)
            final_mask = candidate_mask
        else:
            # Target absent or rejected: NEVER hallucinate or retain a stale mask
            self._miss_streak += 1
            self._reacquire_confirm_count = 0
            self._last_verification_conf = ver_conf
            self._prev_flow_pts = None
            final_mask = np.zeros((h, w), dtype=np.uint8)
            geom = extract_mask_geometry(None, work_frame.shape, timestamp_ms)

            if not self._initialized or self._miss_streak > self.reacquiring_grace_frames:
                self.status = "LOST"
            else:
                self.status = "REACQUIRING"

            if (
                new_grounding is not None
                and not new_grounding.found
                and (not self._initialized or self._miss_streak >= 2)
            ):
                self.status = "LOST"

        self._prev_gray = curr_gray

        # Timing & VLM synchronization age
        now = time.perf_counter()
        proc_ms = (now - t_start) * 1000.0
        if self._last_wall_time is not None and now > self._last_wall_time:
            wall_fps = 1.0 / (now - self._last_wall_time)
            proc_fps = 1000.0 / max(0.01, proc_ms)
            fps_instant = round(min(proc_fps, wall_fps) if wall_fps > 1.0 else proc_fps, 2)
        else:
            fps_instant = round(1000.0 / max(0.01, proc_ms), 2)
        self._last_wall_time = now

        vlm_sync_age_ms: Optional[float] = None
        if self._last_grounding is not None:
            vlm_sync_age_ms = round(max(0.0, timestamp_ms - self._last_grounding.timestamp_ms), 2)

        record = {
            "frame_idx": self._frame_idx,
            "timestamp_ms": round(timestamp_ms, 2),
            "status": self.status,
            "verification_confidence": round(ver_conf, 3),
            "centroid_px": geom["centroid_px"],
            "centroid_norm": geom["centroid_norm"],
            "bbox": geom["bbox"],
            "orientation_deg": geom["orientation_deg"],
            "area_px": geom["area_px"],
            "area_pct": geom["area_pct"],
            "fps_instant": fps_instant,
            "vlm_sync_age_ms": vlm_sync_age_ms,
            "displacement_px": geom["displacement_px"],
            "velocity_px_per_sec": geom["velocity_px_per_sec"],
        }
        self._frame_idx += 1

        target_label = (
            self._last_grounding.label
            if self._last_grounding is not None and self._last_grounding.label
            else description
        )
        return {
            **record,
            "verification_reason": ver_reason,
            "verification_details": ver_details,
            "target_label": target_label,
            "grounder_provider": self.grounder.provider,
            "orientation_reliable": geom["orientation_reliable"],
            "latency_ms": round(proc_ms, 3),
            "mask": final_mask,
            "work_frame": work_frame,
            "grounder_stats": self.grounder.stats,
        }


def render_overlay(
    frame_bgr: np.ndarray,
    result: dict[str, Any],
    description: str = "",
) -> np.ndarray:
    """Draw semi-transparent mask, yellow contour, green bbox, centroid, orientation arrow, and HUD."""
    vis = frame_bgr.copy()
    mask = result.get("mask")
    status = result.get("status", "LOST")

    status_colors = {
        "TRACKING": (40, 210, 60),
        "REACQUIRING": (0, 185, 255),
        "LOST": (40, 40, 235),
    }
    badge_color = status_colors.get(status, (200, 200, 200))

    if mask is not None and np.any(mask > 0):
        # Semi-transparent binary mask overlay
        fg = mask > 0
        overlay_color = np.array([60, 220, 110], dtype=np.float32)
        vis[fg] = np.clip(
            vis[fg].astype(np.float32) * 0.60 + overlay_color * 0.40, 0, 255
        ).astype(np.uint8)

        # Yellow contour around cleaned object mask
        contours, _ = cv2.findContours(
            (mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(vis, contours, -1, (0, 255, 255), 2)

    # Green tight axis-aligned bounding box
    bbox = result.get("bbox")
    if bbox is not None:
        x, y, bw, bh = [int(v) for v in bbox]
        cv2.rectangle(vis, (x, y), (x + bw, y + bh), (40, 230, 60), 2)

    # Centroid crosshair & PCA principal-axis arrow
    centroid = result.get("centroid_px")
    if centroid is not None:
        cx, cy = int(round(centroid[0])), int(round(centroid[1]))
        cv2.drawMarker(vis, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 16, 2)
        cv2.circle(vis, (cx, cy), 4, (0, 0, 255), -1)

        orient = result.get("orientation_deg")
        if orient is not None:
            rad = math.radians(float(orient))
            arrow_len = 45
            if bbox is not None:
                arrow_len = max(28, min(75, int(round(0.45 * max(bbox[2], bbox[3])))))
            ax = int(round(cx + arrow_len * math.cos(rad)))
            ay = int(round(cy + arrow_len * math.sin(rad)))
            cv2.arrowedLine(vis, (cx, cy), (ax, ay), (0, 255, 255), 2, tipLength=0.25)

    # Top HUD bar
    h, w = vis.shape[:2]
    cv2.rectangle(vis, (0, 0), (w, 48), (20, 22, 26), -1)
    cv2.rectangle(vis, (8, 8), (144, 38), badge_color, -1)
    cv2.putText(
        vis, status, (15, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (15, 15, 15), 2, cv2.LINE_AA
    )

    fps_val = result.get("fps_instant", 0.0)
    age_val = result.get("vlm_sync_age_ms")
    age_txt = f"{age_val:.0f}ms" if age_val is not None else "pending"
    provider = result.get("grounder_provider", (result.get("grounder_stats") or {}).get("provider", "vlm"))
    age_label = "Gemini" if provider == "gemini" else "VLM"
    area_px = result.get("area_px", 0)
    conf_val = float(result.get("verification_confidence", 0.0) or 0.0)
    hud_info = f"FPS:{fps_val:4.1f} | {age_label}:{age_txt} | Conf:{conf_val:.2f} | Area:{area_px}px"
    cv2.putText(
        vis, hud_info, (152, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 240, 245), 1, cv2.LINE_AA
    )
    target_name = result.get("target_label") or description
    if target_name:
        label_short = str(target_name)[:48] + ("..." if len(str(target_name)) > 48 else "")
        cv2.putText(
            vis,
            f"Target: {label_short}",
            (10, h - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (225, 235, 245),
            1,
            cv2.LINE_AA,
        )
    return vis


# Module-level singleton pipeline for the standard process_frame(frame, timestamp, description) API
_DEFAULT_PIPELINE: Optional[SegmenterTracker] = None


def get_default_pipeline() -> SegmenterTracker:
    global _DEFAULT_PIPELINE
    if _DEFAULT_PIPELINE is None:
        _DEFAULT_PIPELINE = SegmenterTracker()
    return _DEFAULT_PIPELINE


def reset_default_pipeline(pipeline: Optional[SegmenterTracker] = None) -> None:
    global _DEFAULT_PIPELINE
    if _DEFAULT_PIPELINE is not None:
        _DEFAULT_PIPELINE.close()
    _DEFAULT_PIPELINE = pipeline


def process_frame(frame: np.ndarray, timestamp: float, description: str) -> dict[str, Any]:
    """Common frame-processing API shared across video, webcam, and frame-directory modes."""
    return get_default_pipeline().process_frame(frame, timestamp, description)
