"""Settings tab: red-zone painter for fixed-camera door / home areas."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
    QInputDialog,
    QFileDialog,
)

from app.config import APP_DIR
from app.zone_editor import ZoneCanvas
from app.zones import (
    DEFAULT_ZONES_PATH,
    ZONES_DIR,
    Zone,
    ZoneConfig,
    draw_zones_on_image,
    load_zone_config,
    save_zone_config,
)


class SettingsTab(QWidget):
    """Paint and save named red zones on a full-resolution reference frame."""

    zones_saved = Signal(str)  # path to saved config

    def __init__(self, parent=None):
        super().__init__(parent)
        self.video_path: Path | None = None
        self._build_ui()
        self._load_existing()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 12, 8, 8)

        intro = QLabel(
            "Because this camera always sees the same scene, paint door / home "
            "red zones once on a reference frame. During analysis, a person whose "
            "feet stay inside a zone for the dwell time is recorded as entering that home."
        )
        intro.setWordWrap(True)
        intro.setObjectName("SubtitleLabel")
        layout.addWidget(intro)

        controls = QHBoxLayout()
        self.start_btn = QPushButton("Start zone editor")
        self.start_btn.setObjectName("PrimaryButton")
        self.start_btn.setToolTip(
            "Extract one full-resolution frame from the selected Analyze video "
            "and start painting zones."
        )
        self.start_btn.clicked.connect(self.start_editor)

        self.load_frame_btn = QPushButton("Load frame from image…")
        self.load_frame_btn.clicked.connect(self.load_image_frame)

        self.finish_btn = QPushButton("Finish current zone")
        self.finish_btn.clicked.connect(self._finish_zone)

        self.undo_btn = QPushButton("Undo")
        self.undo_btn.clicked.connect(lambda: self.canvas.undo_point())

        self.clear_btn = QPushButton("Clear all")
        self.clear_btn.clicked.connect(self._clear_all)

        self.save_btn = QPushButton("Save zones")
        self.save_btn.setObjectName("PrimaryButton")
        self.save_btn.clicked.connect(self.save_zones)

        for btn in (
            self.start_btn,
            self.load_frame_btn,
            self.finish_btn,
            self.undo_btn,
            self.clear_btn,
            self.save_btn,
        ):
            controls.addWidget(btn)
        layout.addLayout(controls)

        body = QHBoxLayout()

        self.canvas = ZoneCanvas()
        self.canvas.zones_changed.connect(self._refresh_zone_list)
        self.canvas.status_message.connect(self._set_status)
        body.addWidget(self.canvas, 4)

        side = QVBoxLayout()
        opts = QGroupBox("Zone options")
        form = QFormLayout(opts)
        self.dwell_spin = QDoubleSpinBox()
        self.dwell_spin.setRange(0.5, 10.0)
        self.dwell_spin.setSingleStep(0.5)
        self.dwell_spin.setValue(1.5)
        self.dwell_spin.setSuffix(" s")
        self.dwell_spin.setToolTip(
            "Continuous time a person's feet must stay inside a zone "
            "before an 'entered' event is recorded. 1.5s filters walk-bys "
            "better than a hard 2s cut while still catching door pauses."
        )
        form.addRow("Dwell to enter", self.dwell_spin)
        side.addWidget(opts)

        list_group = QGroupBox("Zones")
        lg = QVBoxLayout(list_group)
        self.zone_list = QListWidget()
        lg.addWidget(self.zone_list)
        rename_btn = QPushButton("Rename selected…")
        rename_btn.clicked.connect(self._rename_selected)
        delete_btn = QPushButton("Delete selected")
        delete_btn.clicked.connect(self._delete_selected)
        lg.addWidget(rename_btn)
        lg.addWidget(delete_btn)
        side.addWidget(list_group, 1)

        help_box = QLabel(
            "Left-click: add corner\n"
            "Right-click: close zone\n"
            "Zones are labeled Zone 1, Zone 2, …\n"
            "Coordinates are saved at original video resolution."
        )
        help_box.setWordWrap(True)
        help_box.setObjectName("SubtitleLabel")
        side.addWidget(help_box)

        side_wrap = QWidget()
        side_wrap.setLayout(side)
        side_wrap.setMaximumWidth(280)
        body.addWidget(side_wrap)
        layout.addLayout(body, 1)

        self.status = QLabel("Select a video on the Analyze tab, then start the zone editor.")
        layout.addWidget(self.status)

    # ------------------------------------------------------------------
    # Video / frame loading
    # ------------------------------------------------------------------

    def set_video_path(self, path: Path | None) -> None:
        self.video_path = Path(path) if path else None
        if self.video_path:
            self.status.setText(
                f"Video ready: {self.video_path.name}. Click “Start zone editor”."
            )

    def start_editor(self) -> None:
        if self.video_path is None or not self.video_path.exists():
            QMessageBox.warning(
                self,
                "No video",
                "Select a recording on the Analyze tab first, then open Settings.",
            )
            return
        try:
            frame, width, height = self._extract_reference_frame(self.video_path)
        except Exception as exc:
            QMessageBox.critical(self, "Frame extract failed", str(exc))
            return

        self.canvas.set_frame(frame)
        # Keep existing zones if resolution matches
        existing = load_zone_config()
        if (
            existing
            and existing.video_width == width
            and existing.video_height == height
            and existing.zones
        ):
            self.canvas.set_zones(existing.zones)
            self.dwell_spin.setValue(existing.dwell_seconds)
            self._set_status(
                f"Loaded existing zones on {width}x{height} frame. Paint more or save."
            )
        else:
            self.canvas.clear_zones()
            self._set_status(
                f"Reference frame {width}x{height} ready. Left-click corners, "
                "right-click to finish each door zone."
            )

    def load_image_frame(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load reference image",
            str(APP_DIR),
            "Images (*.jpg *.jpeg *.png *.bmp);;All files (*.*)",
        )
        if not path:
            return
        frame = cv2.imread(path)
        if frame is None:
            QMessageBox.warning(self, "Load failed", "Could not read that image.")
            return
        self.canvas.set_frame(frame)
        self._set_status(f"Loaded image {frame.shape[1]}x{frame.shape[0]}.")

    def _extract_reference_frame(self, video_path: Path):
        """Extract one full-resolution frame via FFmpeg (HEVC-safe)."""
        ffmpeg = self._which("ffmpeg")
        ffprobe = self._which("ffprobe")

        probe = subprocess.run(
            [
                ffprobe,
                "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=width,height,duration",
                "-of", "json",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        info = json.loads(probe.stdout)
        stream = info["streams"][0]
        width = int(stream["width"])
        height = int(stream["height"])
        duration = float(stream.get("duration") or 1.0)
        seek = min(1.0, max(0.0, duration * 0.1))

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "ref.jpg"
            cmd = [
                ffmpeg,
                "-hide_banner",
                "-loglevel", "error",
                "-ss", f"{seek:.3f}",
                "-i", str(video_path),
                "-frames:v", "1",
                "-q:v", "2",
                str(out_path),
            ]
            subprocess.run(cmd, check=True, capture_output=True)
            frame = cv2.imread(str(out_path))
            if frame is None:
                raise RuntimeError("FFmpeg produced an unreadable reference frame.")
            if frame.shape[1] != width or frame.shape[0] != height:
                # Trust decoded frame dimensions
                height, width = frame.shape[:2]
            return frame, width, height

    @staticmethod
    def _which(name: str) -> str:
        import shutil

        path = shutil.which(name)
        if not path:
            raise FileNotFoundError(f"{name} not found in PATH")
        return path

    # ------------------------------------------------------------------
    # Zone list / save
    # ------------------------------------------------------------------

    def _finish_zone(self) -> None:
        self.canvas.finish_current_zone()

    def _clear_all(self) -> None:
        if QMessageBox.question(self, "Clear zones", "Remove all zones?") == QMessageBox.Yes:
            self.canvas.clear_zones()

    def _refresh_zone_list(self) -> None:
        self.zone_list.clear()
        for zone in self.canvas.zones():
            self.zone_list.addItem(f"{zone.name}  ({len(zone.points)} pts)")

    def _rename_selected(self) -> None:
        row = self.zone_list.currentRow()
        zones = self.canvas.zones()
        if row < 0 or row >= len(zones):
            return
        name, ok = QInputDialog.getText(
            self, "Rename zone", "Zone name:", text=zones[row].name
        )
        if ok and name.strip():
            self.canvas.rename_zone(row, name.strip())

    def _delete_selected(self) -> None:
        row = self.zone_list.currentRow()
        if row >= 0:
            self.canvas.delete_zone(row)

    def _set_status(self, text: str) -> None:
        self.status.setText(text)

    def _load_existing(self) -> None:
        cfg = load_zone_config()
        if not cfg:
            return
        self.dwell_spin.setValue(cfg.dwell_seconds)
        ref = ZONES_DIR / cfg.reference_image if cfg.reference_image else None
        if ref and ref.exists():
            # Prefer clean original frame if available
            original = ZONES_DIR / "reference_frame.jpg"
            frame = cv2.imread(str(original if original.exists() else ref))
            if frame is not None:
                self.canvas.set_frame(frame)
                self.canvas.set_zones(cfg.zones)
                self._set_status(
                    f"Loaded saved zones ({len(cfg.zones)}) from {DEFAULT_ZONES_PATH.name}."
                )
                return
        if cfg.zones:
            # Zones without image — list only
            self.canvas.set_zones(cfg.zones)
            self._set_status(
                f"Loaded {len(cfg.zones)} zones. Start editor to attach a video frame."
            )

    def save_zones(self) -> None:
        frame = self.canvas.frame()
        zones = self.canvas.zones()
        if frame is None:
            QMessageBox.warning(
                self, "No frame", "Start the zone editor and load a frame first."
            )
            return
        if not zones:
            QMessageBox.warning(self, "No zones", "Paint at least one zone before saving.")
            return

        ZONES_DIR.mkdir(parents=True, exist_ok=True)
        h, w = frame.shape[:2]

        # Save original reference frame + painted overlay
        original_name = "reference_frame.jpg"
        painted_name = "zones_painted.jpg"
        cv2.imwrite(
            str(ZONES_DIR / original_name),
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, 95],
        )
        painted = draw_zones_on_image(frame, zones, alpha=0.35)
        cv2.imwrite(
            str(ZONES_DIR / painted_name),
            painted,
            [cv2.IMWRITE_JPEG_QUALITY, 95],
        )

        cfg = ZoneConfig(
            video_width=w,
            video_height=h,
            reference_image=painted_name,
            source_video=str(self.video_path) if self.video_path else "",
            dwell_seconds=float(self.dwell_spin.value()),
            zones=zones,
        )
        path = save_zone_config(cfg, DEFAULT_ZONES_PATH)
        self.zones_saved.emit(str(path))
        self._set_status(f"Saved {len(zones)} zones → {path}")
        QMessageBox.information(
            self,
            "Zones saved",
            f"Saved {len(zones)} zone(s) to:\n{path}\n\n"
            f"Painted image: {ZONES_DIR / painted_name}\n"
            f"Dwell threshold: {cfg.dwell_seconds}s",
        )

    def current_config(self) -> ZoneConfig | None:
        return load_zone_config()
