"""In-GUI results browser for crops, events, and reports."""

from __future__ import annotations

import json
import os
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.config import DATA_DIR


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class ResultsBrowser(QWidget):
    """Browse analysis result folders, images, and event summaries."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.current_dir: Path | None = None
        self._build_ui()
        self.refresh_runs()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)

        top = QHBoxLayout()
        self.run_combo = QComboBox()
        self.run_combo.setMinimumWidth(360)
        self.run_combo.currentIndexChanged.connect(self._on_run_selected)
        refresh_btn = QPushButton("Refresh")
        refresh_btn.clicked.connect(self.refresh_runs)
        open_btn = QPushButton("Open folder…")
        open_btn.clicked.connect(self._browse_folder)
        open_explorer = QPushButton("Show in Explorer")
        open_explorer.clicked.connect(self._open_in_explorer)
        top.addWidget(QLabel("Result run:"))
        top.addWidget(self.run_combo, 1)
        top.addWidget(refresh_btn)
        top.addWidget(open_btn)
        top.addWidget(open_explorer)
        layout.addLayout(top)

        splitter = QSplitter(Qt.Horizontal)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        cat_row = QHBoxLayout()
        self.category = QComboBox()
        self.category.addItems(
            [
                "Faces",
                "Vehicles",
                "License plates",
                "Zones",
                "Events",
                "Reports",
            ]
        )
        self.category.currentIndexChanged.connect(self._load_category)
        cat_row.addWidget(QLabel("Category:"))
        cat_row.addWidget(self.category, 1)
        left_layout.addLayout(cat_row)
        self.file_list = QListWidget()
        self.file_list.currentItemChanged.connect(self._on_file_selected)
        left_layout.addWidget(self.file_list, 1)
        splitter.addWidget(left)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)

        self.preview_label = QLabel("Select an item to preview")
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setMinimumHeight(280)
        self.preview_label.setStyleSheet(
            "background:#eef2f6; border:1px solid #d5dde5; border-radius:6px;"
        )
        right_layout.addWidget(self.preview_label, 2)

        self.meta_box = QTextEdit()
        self.meta_box.setReadOnly(True)
        self.meta_box.setMaximumHeight(160)
        right_layout.addWidget(self.meta_box)

        stats_group = QGroupBox("Run statistics")
        stats_layout = QVBoxLayout(stats_group)
        self.stats_table = QTableWidget(0, 2)
        self.stats_table.setHorizontalHeaderLabels(["Metric", "Value"])
        self.stats_table.horizontalHeader().setStretchLastSection(True)
        self.stats_table.verticalHeader().setVisible(False)
        stats_layout.addWidget(self.stats_table)
        right_layout.addWidget(stats_group, 1)

        splitter.addWidget(right)
        splitter.setSizes([320, 680])
        layout.addWidget(splitter, 1)

    def refresh_runs(self) -> None:
        self.run_combo.blockSignals(True)
        self.run_combo.clear()
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        runs = sorted(
            [p for p in DATA_DIR.iterdir() if p.is_dir()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for run in runs:
            self.run_combo.addItem(run.name, str(run))
        self.run_combo.blockSignals(False)
        if runs:
            self._on_run_selected(0)
        else:
            self.current_dir = None
            self.file_list.clear()
            self.preview_label.setText("No analysis results yet.")
            self.meta_box.clear()
            self.stats_table.setRowCount(0)

    def load_directory(self, path: str | Path) -> None:
        path = Path(path)
        if not path.exists():
            return
        self.refresh_runs()
        for i in range(self.run_combo.count()):
            if Path(self.run_combo.itemData(i)) == path:
                self.run_combo.setCurrentIndex(i)
                return
        # External folder not under data/
        self.run_combo.blockSignals(True)
        self.run_combo.insertItem(0, path.name, str(path))
        self.run_combo.setCurrentIndex(0)
        self.run_combo.blockSignals(False)
        self.current_dir = path
        self._load_category()
        self._load_statistics()

    def _browse_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(
            self, "Open results folder", str(DATA_DIR)
        )
        if path:
            self.load_directory(path)

    def _open_in_explorer(self) -> None:
        if self.current_dir and self.current_dir.exists():
            os.startfile(str(self.current_dir))
        else:
            QMessageBox.information(self, "No folder", "No results folder selected.")

    def _on_run_selected(self, index: int) -> None:
        if index < 0:
            return
        data = self.run_combo.itemData(index)
        if not data:
            return
        self.current_dir = Path(data)
        self._load_category()
        self._load_statistics()

    def _category_path(self) -> Path | None:
        if self.current_dir is None:
            return None
        mapping = {
            "Faces": self.current_dir / "faces",
            "Vehicles": self.current_dir / "vehicles",
            "License plates": self.current_dir / "license_plates",
            "Zones": self.current_dir / "zones",
            "Events": self.current_dir / "events",
            "Reports": self.current_dir,
        }
        return mapping.get(self.category.currentText())

    def _load_category(self) -> None:
        self.file_list.clear()
        self.preview_label.setText("Select an item to preview")
        self.preview_label.setPixmap(QPixmap())
        self.meta_box.clear()

        folder = self._category_path()
        if folder is None or not folder.exists():
            return

        category = self.category.currentText()
        if category == "Events":
            events_file = folder / "events.json"
            if events_file.exists():
                item = QListWidgetItem(events_file.name)
                item.setData(Qt.UserRole, str(events_file))
                self.file_list.addItem(item)
            return

        if category == "Zones":
            for path in sorted(folder.rglob("*")):
                if path.is_file() and path.suffix.lower() in (
                    IMAGE_EXTS | {".json", ".txt"}
                ):
                    item = QListWidgetItem(path.name)
                    item.setData(Qt.UserRole, str(path))
                    self.file_list.addItem(item)
            return

        if category == "Reports":
            for name in (
                "statistics.json",
                "report.json",
                "detections.csv",
                "analysis_config.json",
                "annotated_summary.mp4",
            ):
                path = folder / name
                if path.exists():
                    item = QListWidgetItem(name)
                    item.setData(Qt.UserRole, str(path))
                    self.file_list.addItem(item)
            return

        if category == "License plates":
            files = sorted(
                [
                    p
                    for p in folder.rglob("*")
                    if p.is_file()
                    and p.suffix.lower() in (IMAGE_EXTS | {".txt"})
                ],
                key=lambda p: p.name,
            )
            for path in files:
                item = QListWidgetItem(path.relative_to(folder).as_posix())
                item.setData(Qt.UserRole, str(path))
                self.file_list.addItem(item)
            return

        files = sorted(
            [
                p
                for p in folder.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS
            ],
            key=lambda p: p.name,
        )
        for path in files:
            item = QListWidgetItem(path.name)
            item.setData(Qt.UserRole, str(path))
            self.file_list.addItem(item)

    def _on_file_selected(self, current: QListWidgetItem, _previous) -> None:
        if current is None:
            return
        path = Path(current.data(Qt.UserRole))
        if not path.exists():
            return

        if path.suffix.lower() in IMAGE_EXTS:
            pixmap = QPixmap(str(path))
            if pixmap.isNull():
                self.preview_label.setText("Could not load image.")
                return
            scaled = pixmap.scaled(
                self.preview_label.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation,
            )
            self.preview_label.setPixmap(scaled)
            self.meta_box.setPlainText(
                f"File: {path.name}\nPath: {path}\nSize: {path.stat().st_size} bytes"
            )
            return

        if path.suffix.lower() in {".json", ".csv", ".txt", ".md"}:
            try:
                text = path.read_text(encoding="utf-8")
            except Exception as exc:
                text = f"Could not read file: {exc}"
            self.preview_label.setText(path.name)
            self.preview_label.setPixmap(QPixmap())
            if len(text) > 20000:
                text = text[:20000] + "\n\n… truncated …"
            self.meta_box.setPlainText(text)
            return

        self.preview_label.setText(f"File: {path.name}\nOpen via Explorer to view.")
        self.preview_label.setPixmap(QPixmap())
        self.meta_box.setPlainText(str(path))

    def _load_statistics(self) -> None:
        self.stats_table.setRowCount(0)
        if self.current_dir is None:
            return
        stats_path = self.current_dir / "statistics.json"
        if not stats_path.exists():
            return
        try:
            data = json.loads(stats_path.read_text(encoding="utf-8"))
        except Exception:
            return

        rows = [
            ("Status", data.get("status", "")),
            ("Source video", data.get("source_video", "")),
            ("Recording time", data.get("source_recording_time", "")),
            ("Device", data.get("device", "")),
            ("Duration (s)", data.get("video_duration_seconds", "")),
            ("Sample FPS", data.get("sample_fps", "")),
            ("Processed frames", data.get("processed_frames", "")),
            ("Unique people", data.get("unique_people_count", "")),
            ("Unique vehicles", data.get("unique_vehicle_count", "")),
            ("Faces", data.get("face_count", "")),
            ("Plates", data.get("plate_count", "")),
            ("Unique plates", len(data.get("unique_plates") or [])),
            ("Zone entries", data.get("zone_entries", "")),
            ("Events", data.get("event_count", "")),
            ("Started", data.get("started_at", "")),
            ("Completed", data.get("completed_at", "")),
        ]
        object_counts = data.get("object_counts") or {}
        for key, value in object_counts.items():
            rows.append((f"Detections: {key}", value))
        zone_stats = data.get("zone_stats") or {}
        for zone_name, zdata in zone_stats.items():
            rows.append(
                (
                    f"Zone {zone_name}",
                    f"entries={zdata.get('entries', 0)}, "
                    f"people={zdata.get('unique_people', 0)}",
                )
            )

        self.stats_table.setRowCount(len(rows))
        for i, (metric, value) in enumerate(rows):
            self.stats_table.setItem(i, 0, QTableWidgetItem(str(metric)))
            self.stats_table.setItem(i, 1, QTableWidgetItem(str(value)))
