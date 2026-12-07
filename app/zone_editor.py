"""Interactive red-zone polygon painter on a full-resolution reference frame."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap, QPainter, QPen, QColor, QFont
from PySide6.QtWidgets import QLabel, QSizePolicy

from app.zones import Zone


class ZoneCanvas(QLabel):
    """Click to add polygon vertices; right-click closes current polygon."""

    zones_changed = Signal()
    status_message = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(480, 270)
        self.setStyleSheet(
            "background:#1a2332; border:1px solid #d5dde5; border-radius:6px;"
        )
        self.setMouseTracking(True)
        self.setCursor(Qt.CrossCursor)

        self._bgr: Optional[np.ndarray] = None  # original resolution
        self._zones: list[Zone] = []
        self._current_points: list[list[int]] = []
        self._hover: Optional[tuple[int, int]] = None
        self._display_scale = 1.0
        self._offset_x = 0
        self._offset_y = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_frame(self, bgr: np.ndarray) -> None:
        self._bgr = bgr.copy()
        self._redraw()

    def frame(self) -> Optional[np.ndarray]:
        return None if self._bgr is None else self._bgr.copy()

    def set_zones(self, zones: list[Zone]) -> None:
        self._zones = [
            Zone(name=z.name, points=[list(p) for p in z.points], color=list(z.color))
            for z in zones
        ]
        self._current_points = []
        self._redraw()
        self.zones_changed.emit()

    def zones(self) -> list[Zone]:
        return [
            Zone(name=z.name, points=[list(p) for p in z.points], color=list(z.color))
            for z in self._zones
        ]

    def clear_zones(self) -> None:
        self._zones = []
        self._current_points = []
        self._redraw()
        self.zones_changed.emit()
        self.status_message.emit("All zones cleared.")

    def undo_point(self) -> None:
        if self._current_points:
            self._current_points.pop()
            self._redraw()
            self.status_message.emit("Removed last point.")
        elif self._zones:
            removed = self._zones.pop()
            self._redraw()
            self.zones_changed.emit()
            self.status_message.emit(f"Removed {removed.name}.")

    def finish_current_zone(self) -> None:
        if len(self._current_points) < 3:
            self.status_message.emit("Need at least 3 points to close a zone.")
            return
        name = f"Zone {len(self._zones) + 1}"
        self._zones.append(
            Zone(name=name, points=[list(p) for p in self._current_points])
        )
        self._current_points = []
        self._redraw()
        self.zones_changed.emit()
        self.status_message.emit(f"Saved {name}.")

    def rename_zone(self, index: int, name: str) -> None:
        if 0 <= index < len(self._zones) and name.strip():
            self._zones[index].name = name.strip()
            self._redraw()
            self.zones_changed.emit()

    def delete_zone(self, index: int) -> None:
        if 0 <= index < len(self._zones):
            removed = self._zones.pop(index)
            # Re-number default names if they still match Zone N pattern
            for i, zone in enumerate(self._zones):
                if zone.name.startswith("Zone "):
                    zone.name = f"Zone {i + 1}"
            self._redraw()
            self.zones_changed.emit()
            self.status_message.emit(f"Deleted {removed.name}.")

    def painted_frame(self) -> Optional[np.ndarray]:
        if self._bgr is None:
            return None
        from app.zones import draw_zones_on_image

        return draw_zones_on_image(self._bgr, self._zones, alpha=0.35)

    # ------------------------------------------------------------------
    # Coordinate mapping
    # ------------------------------------------------------------------

    def _widget_to_image(self, qx: int, qy: int) -> Optional[tuple[int, int]]:
        if self._bgr is None or self._display_scale <= 0:
            return None
        ix = int((qx - self._offset_x) / self._display_scale)
        iy = int((qy - self._offset_y) / self._display_scale)
        h, w = self._bgr.shape[:2]
        if ix < 0 or iy < 0 or ix >= w or iy >= h:
            return None
        return ix, iy

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------

    def _redraw(self) -> None:
        if self._bgr is None:
            self.setText("Load a video frame to paint red zones.")
            self.setPixmap(QPixmap())
            return

        vis = self._bgr.copy()
        # Existing zones
        for zone in self._zones:
            if len(zone.points) < 2:
                continue
            pts = np.array(zone.points, dtype=np.int32)
            overlay = vis.copy()
            if len(zone.points) >= 3:
                cv2.fillPoly(overlay, [pts], (0, 0, 220))
                vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)
            cv2.polylines(vis, [pts], True, (0, 0, 255), 3)
            for px, py in zone.points:
                cv2.circle(vis, (px, py), 6, (0, 255, 255), -1)
            cx = int(np.mean(pts[:, 0]))
            cy = int(np.mean(pts[:, 1]))
            cv2.putText(
                vis,
                zone.name,
                (cx - 40, cy),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (255, 255, 255),
                3,
            )

        # In-progress polygon
        if self._current_points:
            pts = np.array(self._current_points, dtype=np.int32)
            cv2.polylines(vis, [pts], False, (0, 165, 255), 2)
            for px, py in self._current_points:
                cv2.circle(vis, (px, py), 5, (0, 255, 255), -1)
            if self._hover is not None:
                lx, ly = self._current_points[-1]
                cv2.line(vis, (lx, ly), self._hover, (0, 200, 255), 1)

        self._set_display(vis)

    def _set_display(self, bgr: np.ndarray) -> None:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
        pix = QPixmap.fromImage(qimg)

        avail_w = max(1, self.width())
        avail_h = max(1, self.height())
        scaled = pix.scaled(avail_w, avail_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self._display_scale = scaled.width() / w
        self._offset_x = (avail_w - scaled.width()) // 2
        self._offset_y = (avail_h - scaled.height()) // 2
        self.setPixmap(scaled)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._bgr is not None:
            self._redraw()

    # ------------------------------------------------------------------
    # Mouse
    # ------------------------------------------------------------------

    def mousePressEvent(self, event) -> None:
        if self._bgr is None:
            return
        pos = self._widget_to_image(int(event.position().x()), int(event.position().y()))
        if pos is None:
            return

        if event.button() == Qt.LeftButton:
            self._current_points.append([pos[0], pos[1]])
            self._redraw()
            self.status_message.emit(
                f"Point {len(self._current_points)} added "
                f"({pos[0]}, {pos[1]}). Right-click or Finish to close zone."
            )
        elif event.button() == Qt.RightButton:
            self.finish_current_zone()

    def mouseMoveEvent(self, event) -> None:
        if self._bgr is None or not self._current_points:
            return
        pos = self._widget_to_image(int(event.position().x()), int(event.position().y()))
        self._hover = pos
        self._redraw()
