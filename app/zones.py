"""Red-zone configuration, geometry helpers, and dwell tracking.

Zones are door / home-entry polygons drawn once for a fixed camera scene.
Person membership uses the foot point (bottom-center of the bbox), which is
more reliable for doorway standing than full-box intersection.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from app.config import APP_DIR


ZONES_DIR = APP_DIR / "config"
DEFAULT_ZONES_PATH = ZONES_DIR / "camera_zones.json"


@dataclass
class Zone:
    name: str
    points: list[list[int]]  # [[x,y], ...] in original video resolution
    color: list[int] = field(default_factory=lambda: [0, 0, 255])  # BGR red

    def as_np(self) -> np.ndarray:
        return np.array(self.points, dtype=np.int32)

    def contains_point(self, x: float, y: float) -> bool:
        if len(self.points) < 3:
            return False
        return cv2.pointPolygonTest(self.as_np(), (float(x), float(y)), False) >= 0


@dataclass
class ZoneConfig:
    """Saved zone layout for one fixed outdoor camera scene."""

    version: int = 1
    video_width: int = 0
    video_height: int = 0
    reference_image: str = ""  # relative path to painted reference frame
    source_video: str = ""
    dwell_seconds: float = 1.5
    zones: list[Zone] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "video_width": self.video_width,
            "video_height": self.video_height,
            "reference_image": self.reference_image,
            "source_video": self.source_video,
            "dwell_seconds": self.dwell_seconds,
            "zones": [
                {
                    "name": z.name,
                    "points": z.points,
                    "color": z.color,
                }
                for z in self.zones
            ],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ZoneConfig":
        zones = [
            Zone(
                name=item.get("name", f"Zone {i+1}"),
                points=[[int(p[0]), int(p[1])] for p in item.get("points", [])],
                color=list(item.get("color", [0, 0, 255])),
            )
            for i, item in enumerate(data.get("zones", []))
        ]
        return cls(
            version=int(data.get("version", 1)),
            video_width=int(data.get("video_width", 0)),
            video_height=int(data.get("video_height", 0)),
            reference_image=str(data.get("reference_image", "")),
            source_video=str(data.get("source_video", "")),
            dwell_seconds=float(data.get("dwell_seconds", 1.5)),
            zones=zones,
        )


def load_zone_config(path: Path | None = None) -> Optional[ZoneConfig]:
    path = Path(path) if path else DEFAULT_ZONES_PATH
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return ZoneConfig.from_dict(json.load(fh))


def save_zone_config(cfg: ZoneConfig, path: Path | None = None) -> Path:
    path = Path(path) if path else DEFAULT_ZONES_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cfg.to_dict(), fh, indent=2, ensure_ascii=False)
    return path


def foot_point(box) -> tuple[float, float]:
    """Bottom-center of bbox — approximates where the person is standing."""
    x1, y1, x2, y2 = [float(v) for v in box]
    return ((x1 + x2) / 2.0, y2)


def draw_zones_on_image(
    image: np.ndarray,
    zones: list[Zone],
    alpha: float = 0.35,
    draw_labels: bool = True,
) -> np.ndarray:
    """Return a copy of image with translucent red zone fills + outlines."""
    out = image.copy()
    overlay = image.copy()
    for zone in zones:
        if len(zone.points) < 3:
            continue
        pts = zone.as_np()
        color = tuple(int(c) for c in zone.color)
        cv2.fillPoly(overlay, [pts], color)
        cv2.polylines(out, [pts], True, color, 3)
        if draw_labels:
            cx = int(np.mean(pts[:, 0]))
            cy = int(np.mean(pts[:, 1]))
            cv2.putText(
                out,
                zone.name,
                (cx - 40, cy),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (255, 255, 255),
                2,
            )
    return cv2.addWeighted(overlay, alpha, out, 1 - alpha, 0)


class ZoneDwellTracker:
    """Track per-(person_track, zone) dwell time and emit enter/exit once.

    Better than a raw 2s timer alone:
    - Uses foot-point membership (doorway standing)
    - Requires continuous dwell before "entered" fires
    - Emits a single enter event per visit, then exit when leaving
    - Ignores tiny distant boxes (min_height_px)
    """

    def __init__(
        self,
        zones: list[Zone],
        dwell_seconds: float = 1.5,
        sample_fps: float = 2.0,
        min_height_px: int = 40,
    ):
        self.zones = zones
        self.dwell_seconds = max(0.3, float(dwell_seconds))
        self.sample_fps = max(0.1, float(sample_fps))
        self.min_height_px = min_height_px
        # key: (track_id, zone_name) -> seconds accumulated while inside
        self._dwell: dict[tuple[int, str], float] = {}
        self._inside: dict[tuple[int, str], bool] = {}
        self._entered: set[tuple[int, str]] = set()
        self.enter_events: list[dict] = []
        self.exit_events: list[dict] = []
        self.zone_stats: dict[str, dict] = {
            z.name: {"entries": 0, "exits": 0, "unique_tracks": set()}
            for z in zones
        }

    def update(
        self,
        track_id: Optional[int],
        box,
        video_seconds: float,
        wallclock: str = "",
    ) -> list[dict]:
        """Update dwell state for one person track. Returns new events."""
        if track_id is None or not self.zones:
            return []

        x1, y1, x2, y2 = [int(v) for v in box]
        height = max(0, y2 - y1)
        if height < self.min_height_px:
            return []

        fx, fy = foot_point(box)
        frame_dt = 1.0 / self.sample_fps
        new_events: list[dict] = []

        for zone in self.zones:
            key = (int(track_id), zone.name)
            is_in = zone.contains_point(fx, fy)
            was_in = self._inside.get(key, False)

            if is_in:
                self._dwell[key] = self._dwell.get(key, 0.0) + frame_dt
                self._inside[key] = True

                if (
                    key not in self._entered
                    and self._dwell[key] >= self.dwell_seconds
                ):
                    self._entered.add(key)
                    event = {
                        "type": "zone_enter",
                        "zone": zone.name,
                        "track_id": int(track_id),
                        "dwell_seconds": round(self._dwell[key], 2),
                        "video_time_seconds": round(float(video_seconds), 3),
                        "wallclock_source_time": wallclock,
                        "foot_point": [round(fx, 1), round(fy, 1)],
                    }
                    self.enter_events.append(event)
                    new_events.append(event)
                    stats = self.zone_stats[zone.name]
                    stats["entries"] += 1
                    stats["unique_tracks"].add(int(track_id))
            else:
                if was_in and key in self._entered:
                    event = {
                        "type": "zone_exit",
                        "zone": zone.name,
                        "track_id": int(track_id),
                        "dwell_seconds": round(self._dwell.get(key, 0.0), 2),
                        "video_time_seconds": round(float(video_seconds), 3),
                        "wallclock_source_time": wallclock,
                    }
                    self.exit_events.append(event)
                    new_events.append(event)
                    self.zone_stats[zone.name]["exits"] += 1

                # Reset visit so a later return can fire again
                self._inside[key] = False
                self._dwell[key] = 0.0
                self._entered.discard(key)

        return new_events

    def summary(self) -> dict:
        return {
            name: {
                "entries": data["entries"],
                "exits": data["exits"],
                "unique_people": len(data["unique_tracks"]),
            }
            for name, data in self.zone_stats.items()
        }
