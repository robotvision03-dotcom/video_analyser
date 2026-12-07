#!/usr/bin/env python3
"""Shadow/sun-resistant motion detection inside a normalized polygon zone.

Pi-friendly OpenCV detector. Tuned to catch night walkers (including phone light)
while still rejecting slow global sun/shadow washes.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

ZONES_PATH = Path("/opt/nvr/zones.json")

DEFAULT_ZONES = {
    "version": 2,
    "enabled": True,
    "mode": "motion",  # "motion" | "continuous"
    "points": [],  # normalized [[x,y], ...] in 0..1
    "persist_frames": 2,
    "stop_idle_seconds": 8,
    "min_area_ratio": 0.00035,  # more sensitive (night / distant person)
    "max_area_ratio": 0.55,
    "learning_rate": 0.005,
    "diff_threshold": 8,
    "global_luma_limit": 28.0,  # only treat large jumps as lighting candidates
    "night_boost": True,
}


def load_zones(path: Path = ZONES_PATH) -> dict:
    data = dict(DEFAULT_ZONES)
    if not path.exists():
        return data
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            data.update(loaded)
    except Exception:
        pass
    points = []
    for p in data.get("points") or []:
        if not isinstance(p, (list, tuple)) or len(p) < 2:
            continue
        x = float(p[0])
        y = float(p[1])
        points.append([max(0.0, min(1.0, x)), max(0.0, min(1.0, y))])
    data["points"] = points
    data["mode"] = "continuous" if data.get("mode") == "continuous" else "motion"
    data["enabled"] = bool(data.get("enabled", True))
    return data


def save_zones(data: dict, path: Path = ZONES_PATH) -> None:
    merged = dict(DEFAULT_ZONES)
    merged.update(data or {})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    tmp.replace(path)


def polygon_px(points_norm, width: int, height: int) -> Optional[np.ndarray]:
    if not points_norm or len(points_norm) < 3:
        return None
    return np.array(
        [[int(p[0] * width), int(p[1] * height)] for p in points_norm],
        dtype=np.int32,
    )


def build_mask(shape_hw, points_norm) -> Optional[np.ndarray]:
    h, w = shape_hw
    pts = polygon_px(points_norm, w, h)
    if pts is None:
        return None
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 255)
    return mask


class ZoneMotionDetector:
    """Detect object-like motion inside the configured polygon."""

    def __init__(self, zones: Optional[dict] = None):
        self.reload(zones or load_zones())
        self._bg = cv2.createBackgroundSubtractorMOG2(
            history=200,
            varThreshold=12,
            detectShadows=True,
        )
        self._prev_gray = None
        self._prev_mean = None
        self._hit_streak = 0
        self._last_reload = time.monotonic()
        self.last_score = 0.0
        self.last_blob_area = 0
        self.last_reason = "init"

    def reload(self, zones: Optional[dict] = None) -> None:
        self.zones = zones or load_zones()
        self.points = list(self.zones.get("points") or [])
        self.persist_frames = max(1, int(self.zones.get("persist_frames", 2)))
        self.min_area_ratio = float(self.zones.get("min_area_ratio", 0.00035))
        self.max_area_ratio = float(self.zones.get("max_area_ratio", 0.55))
        self.learning_rate = float(self.zones.get("learning_rate", 0.005))
        self.diff_threshold = int(self.zones.get("diff_threshold", 8))
        self.global_luma_limit = float(self.zones.get("global_luma_limit", 28.0))
        self.night_boost = bool(self.zones.get("night_boost", True))
        self._mask = None
        self._mask_shape = None

    def maybe_reload_file(self, path: Path = ZONES_PATH) -> None:
        now = time.monotonic()
        if now - self._last_reload < 2.0:
            return
        self._last_reload = now
        try:
            if path.exists():
                self.reload(load_zones(path))
        except Exception:
            pass

    def _ensure_mask(self, frame) -> Optional[np.ndarray]:
        h, w = frame.shape[:2]
        if self._mask is not None and self._mask_shape == (h, w):
            return self._mask
        self._mask = build_mask((h, w), self.points)
        self._mask_shape = (h, w)
        return self._mask

    def _best_blob(self, motion: np.ndarray, mask_s: np.ndarray, shape) -> int:
        zone_area = max(1, int(cv2.countNonZero(mask_s)))
        frame_area = float(shape[0] * shape[1])
        contours, _ = cv2.findContours(
            motion, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        best = 0
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            ratio = area / frame_area
            if ratio < self.min_area_ratio:
                continue
            if ratio > self.max_area_ratio:
                continue
            if area / zone_area > 0.92:
                # nearly whole zone changed → likely exposure/lighting wash
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw < 5 or bh < 5:
                continue
            aspect = bw / float(bh)
            if aspect > 10.0 or aspect < 0.06:
                continue
            best = max(best, int(area))
        return best

    def process(self, frame_bgr) -> bool:
        if frame_bgr is None or frame_bgr.size == 0:
            self.last_reason = "no_frame"
            return False
        if len(self.points) < 3:
            self.last_reason = "no_zone"
            return False

        mask = self._ensure_mask(frame_bgr)
        if mask is None:
            self.last_reason = "no_zone"
            return False

        h, w = frame_bgr.shape[:2]
        if w > 640:
            scale = 640.0 / w
            small = cv2.resize(frame_bgr, (int(w * scale), int(h * scale)))
            mask_s = cv2.resize(
                mask,
                (small.shape[1], small.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
        else:
            small = frame_bgr
            mask_s = mask

        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        mean_luma = float(cv2.mean(gray, mask=mask_s)[0])
        night = self.night_boost and mean_luma < 70

        # Adaptive thresholds for dark scenes
        diff_thr = max(5, self.diff_threshold - (3 if night else 0))
        min_ratio = self.min_area_ratio * (0.6 if night else 1.0)

        # Lighting wash candidate: large mean jump
        lighting_candidate = False
        if self._prev_mean is not None:
            if abs(mean_luma - self._prev_mean) >= self.global_luma_limit:
                lighting_candidate = True
                # Adapt background faster during lighting events
                self._bg.apply(gray, learningRate=0.15)
        self._prev_mean = mean_luma

        fg = self._bg.apply(gray, learningRate=self.learning_rate)
        motion = np.where(fg == 255, 255, 0).astype(np.uint8)

        if self._prev_gray is not None:
            diff = cv2.absdiff(gray, self._prev_gray)
            _, diff_bin = cv2.threshold(diff, diff_thr, 255, cv2.THRESH_BINARY)
            # At night keep either MOG foreground OR strong frame-diff
            if night:
                motion = cv2.bitwise_or(motion, diff_bin)
            else:
                motion = cv2.bitwise_and(motion, diff_bin)
        self._prev_gray = gray

        motion = cv2.bitwise_and(motion, mask_s)

        # Night phone-light helper: localized bright moving spots
        if night:
            bright = cv2.bitwise_and(
                cv2.threshold(gray, 140, 255, cv2.THRESH_BINARY)[1],
                mask_s,
            )
            if self._prev_gray is not None:
                # only bright areas that also changed recently
                recent = cv2.absdiff(gray, self._prev_gray)
                _, recent_bin = cv2.threshold(recent, 6, 255, cv2.THRESH_BINARY)
                bright = cv2.bitwise_and(bright, recent_bin)
            motion = cv2.bitwise_or(motion, bright)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        motion = cv2.morphologyEx(motion, cv2.MORPH_OPEN, kernel, iterations=1)
        motion = cv2.morphologyEx(motion, cv2.MORPH_CLOSE, kernel, iterations=2)

        # Temporarily use night-adjusted min ratio
        old_min = self.min_area_ratio
        self.min_area_ratio = min_ratio
        best = self._best_blob(motion, mask_s, small.shape)
        self.min_area_ratio = old_min

        frame_area = float(small.shape[0] * small.shape[1])
        self.last_blob_area = best
        self.last_score = best / frame_area if frame_area else 0.0

        # If lighting wash and NO localized blob → ignore
        if lighting_candidate and best <= 0:
            self._hit_streak = 0
            self.last_reason = "lighting_change"
            return False

        # If lighting wash but localized object blob exists (person + phone light)
        # → still accept
        if best > 0:
            self._hit_streak += 1
        else:
            self._hit_streak = 0
            self.last_reason = "idle"

        if self._hit_streak >= self.persist_frames:
            self.last_reason = "object_motion_night" if night else "object_motion"
            return True

        if self._hit_streak > 0:
            self.last_reason = f"candidate_{self._hit_streak}/{self.persist_frames}"
        return False
