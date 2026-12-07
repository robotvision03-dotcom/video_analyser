"""Main application window for the AI Outdoor Security Video Analyzer."""

from __future__ import annotations

import shutil
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
    QLineEdit,
)

from app.config import CONFIG_DIR, DATA_DIR, MODELS_DIR, AnalysisConfig
from app.dashboard_tab import DashboardTab
from app.results_browser import ResultsBrowser
from app.settings_tab import SettingsTab
from app.styles import APP_STYLESHEET
from app.worker import AnalysisWorker
from app.zones import DEFAULT_ZONES_PATH, load_zone_config


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AI Outdoor Security Video Analyzer")
        self.resize(1240, 860)
        self.setMinimumSize(980, 700)
        self.setStyleSheet(APP_STYLESHEET)

        self.worker: AnalysisWorker | None = None
        self.video_path: Path | None = None
        self.last_output: Path | None = None

        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(14, 14, 14, 14)
        outer.setSpacing(10)

        outer.addLayout(self._build_header())

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_analyze_tab(), "Analyze")
        self.settings_tab = SettingsTab()
        self.settings_tab.zones_saved.connect(self._on_zones_saved)
        self.tabs.addTab(self.settings_tab, "Settings")
        self.dashboard_tab = DashboardTab()
        self.dashboard_tab.set_open_results_callback(self._open_run_in_results)
        self.tabs.addTab(self.dashboard_tab, "Dashboard")
        self.results_browser = ResultsBrowser()
        self.tabs.addTab(self.results_browser, "Results")
        outer.addWidget(self.tabs, 1)

        self._check_environment()
        self._refresh_zone_badge()

    # ------------------------------------------------------------------
    # Header / environment
    # ------------------------------------------------------------------

    def _build_header(self) -> QHBoxLayout:
        header = QHBoxLayout()
        titles = QVBoxLayout()
        title = QLabel("AI Outdoor Security Video Analyzer")
        title.setObjectName("TitleLabel")
        subtitle = QLabel(
            "Local analysis for Raspberry Pi Hikvision 4K recordings — "
            "source files are never modified or uploaded."
        )
        subtitle.setObjectName("SubtitleLabel")
        subtitle.setWordWrap(True)
        titles.addWidget(title)
        titles.addWidget(subtitle)
        header.addLayout(titles, 1)

        self.gpu_label = QLabel("Checking GPU…")
        self.gpu_label.setObjectName("GpuWarn")
        header.addWidget(self.gpu_label, 0, Qt.AlignTop)
        return header

    def _check_environment(self) -> None:
        issues = []

        # GPU / CUDA
        try:
            import torch

            if torch.cuda.is_available():
                name = torch.cuda.get_device_name(0)
                self.gpu_label.setText(f"GPU ready: {name}")
                self.gpu_label.setObjectName("GpuOk")
                self.gpu_label.style().unpolish(self.gpu_label)
                self.gpu_label.style().polish(self.gpu_label)
            else:
                self.gpu_label.setText("CUDA unavailable — CPU mode")
                issues.append("CUDA is not available; analysis will use CPU.")
        except Exception:
            self.gpu_label.setText("PyTorch not configured")
            issues.append("PyTorch could not be imported.")

        # FFmpeg
        if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            issues.append("FFmpeg/FFprobe not found in PATH.")

        # Models
        required = [
            MODELS_DIR / "yolo11n.pt",
            MODELS_DIR / "best.pt",
            MODELS_DIR / "best_char_reader.pt",
        ]
        missing = [p.name for p in required if not p.exists()]
        if missing:
            issues.append("Missing model files: " + ", ".join(missing))

        if issues:
            self.status_label.setText("Setup issues: " + " | ".join(issues))
        else:
            self.status_label.setText(
                "Ready. Select a completed MKV/MP4 recording to analyze."
            )

    # ------------------------------------------------------------------
    # Analyze tab
    # ------------------------------------------------------------------

    def _build_analyze_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(8, 12, 8, 8)
        layout.setSpacing(10)

        # File selection
        file_group = QGroupBox("1. Select recording")
        fg = QHBoxLayout(file_group)
        self.file_edit = QLineEdit()
        self.file_edit.setReadOnly(True)
        self.file_edit.setPlaceholderText(
            "Choose a completed .mkv / .mp4 security recording"
        )
        browse = QPushButton("Browse…")
        browse.clicked.connect(self.browse_file)
        fg.addWidget(self.file_edit, 1)
        fg.addWidget(browse)
        layout.addWidget(file_group)

        # Settings + live stats
        mid = QHBoxLayout()
        mid.addWidget(self._build_settings_group(), 3)
        mid.addWidget(self._build_stats_group(), 2)
        layout.addLayout(mid)

        # Actions
        actions = QHBoxLayout()
        self.start_btn = QPushButton("Start analysis")
        self.start_btn.setObjectName("PrimaryButton")
        self.start_btn.setMinimumHeight(44)
        self.start_btn.clicked.connect(self.start_analysis)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setObjectName("DangerButton")
        self.stop_btn.setMinimumHeight(44)
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_analysis)
        self.open_results_btn = QPushButton("Open last results")
        self.open_results_btn.setEnabled(False)
        self.open_results_btn.clicked.connect(self.open_last_results)
        actions.addWidget(self.start_btn, 2)
        actions.addWidget(self.stop_btn, 1)
        actions.addWidget(self.open_results_btn, 1)
        layout.addLayout(actions)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        layout.addWidget(self.progress)

        self.status_label = QLabel("Initializing…")
        layout.addWidget(self.status_label)

        log_group = QGroupBox("Analysis log")
        lg = QVBoxLayout(log_group)
        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        lg.addWidget(self.log_box)
        layout.addWidget(log_group, 1)

        return tab

    def _build_settings_group(self) -> QGroupBox:
        settings = QGroupBox("2. Processing settings")
        grid = QGridLayout(settings)

        self.sample_fps = QDoubleSpinBox()
        self.sample_fps.setRange(0.5, 25.0)
        self.sample_fps.setSingleStep(0.5)
        self.sample_fps.setValue(2.0)
        self.sample_fps.setToolTip(
            "Frames analyzed per second of video. "
            "2–5 FPS is recommended for GTX 1650 / 4K HEVC."
        )

        self.conf = QDoubleSpinBox()
        self.conf.setRange(0.10, 0.95)
        self.conf.setSingleStep(0.05)
        self.conf.setValue(0.35)

        self.imgsz = QSpinBox()
        self.imgsz.setRange(320, 1280)
        self.imgsz.setSingleStep(32)
        self.imgsz.setValue(640)
        self.imgsz.setToolTip(
            "YOLO inference size. 640 balances accuracy and GTX 1650 VRAM."
        )

        self.plate_conf = QDoubleSpinBox()
        self.plate_conf.setRange(0.05, 0.95)
        self.plate_conf.setSingleStep(0.05)
        self.plate_conf.setValue(0.25)

        self.save_annotated = QCheckBox("Save annotated summary video")
        self.save_annotated.setChecked(True)
        self.faces = QCheckBox("Detect and save face crops (no identity recognition)")
        self.faces.setChecked(True)
        self.plates = QCheckBox(
            "Detect Iranian plates + character recognition (best.pt / best_char_reader.pt)"
        )
        self.plates.setChecked(True)
        self.zones = QCheckBox(
            "Detect red-zone / home-door entries (configure in Settings)"
        )
        self.zones.setChecked(True)
        self.faces.setToolTip(
            "Faces are searched only inside person boxes when the person is "
            "approaching the camera (bbox growing). Leaving / distant backs are skipped."
        )

        grid.addWidget(QLabel("Sampling FPS"), 0, 0)
        grid.addWidget(self.sample_fps, 0, 1)
        grid.addWidget(QLabel("Object confidence"), 0, 2)
        grid.addWidget(self.conf, 0, 3)
        grid.addWidget(QLabel("Inference image size"), 1, 0)
        grid.addWidget(self.imgsz, 1, 1)
        grid.addWidget(QLabel("Plate confidence"), 1, 2)
        grid.addWidget(self.plate_conf, 1, 3)
        grid.addWidget(self.save_annotated, 2, 0, 1, 4)
        grid.addWidget(self.faces, 3, 0, 1, 4)
        grid.addWidget(self.plates, 4, 0, 1, 4)
        grid.addWidget(self.zones, 5, 0, 1, 4)
        self.zone_badge = QLabel("")
        self.zone_badge.setObjectName("SubtitleLabel")
        grid.addWidget(self.zone_badge, 6, 0, 1, 4)
        return settings

    def _build_stats_group(self) -> QGroupBox:
        group = QGroupBox("Live statistics")
        grid = QGridLayout(group)

        self.stat_people = self._stat_cell("People tracks")
        self.stat_vehicles = self._stat_cell("Vehicle tracks")
        self.stat_faces = self._stat_cell("Faces")
        self.stat_plates = self._stat_cell("Plates")
        self.stat_zones = self._stat_cell("Zone entries")
        self.stat_events = self._stat_cell("Events")
        self.stat_frames = self._stat_cell("Frames")
        self.stat_unique_plates = self._stat_cell("Unique plates")

        cells = [
            self.stat_people,
            self.stat_vehicles,
            self.stat_faces,
            self.stat_plates,
            self.stat_zones,
            self.stat_unique_plates,
            self.stat_events,
            self.stat_frames,
        ]
        for i, cell in enumerate(cells):
            grid.addWidget(cell, i // 2, i % 2)
        return group

    def _stat_cell(self, caption: str) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(8, 6, 8, 6)
        value = QLabel("0")
        value.setObjectName("StatValue")
        value.setAlignment(Qt.AlignCenter)
        cap = QLabel(caption)
        cap.setObjectName("StatCaption")
        cap.setAlignment(Qt.AlignCenter)
        layout.addWidget(value)
        layout.addWidget(cap)
        widget.value_label = value  # type: ignore[attr-defined]
        return widget

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def browse_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select recording",
            str(Path.home() / "Downloads"),
            "Video files (*.mkv *.mp4 *.avi *.mov);;All files (*.*)",
        )
        if path:
            self.video_path = Path(path)
            self.file_edit.setText(path)
            self.settings_tab.set_video_path(self.video_path)

    def _on_zones_saved(self, path: str) -> None:
        self._refresh_zone_badge()
        self.log_box.append(f"Zones saved: {path}")

    def _refresh_zone_badge(self) -> None:
        cfg = load_zone_config(DEFAULT_ZONES_PATH)
        if cfg and cfg.zones:
            names = ", ".join(z.name for z in cfg.zones)
            self.zone_badge.setText(
                f"Saved zones: {len(cfg.zones)} ({names}) — dwell {cfg.dwell_seconds:g}s"
            )
        else:
            self.zone_badge.setText(
                "No zones saved yet. Open Settings → Start zone editor."
            )

    def start_analysis(self) -> None:
        if not self.video_path or not self.video_path.exists():
            QMessageBox.warning(
                self, "Select video", "Please select a completed recording first."
            )
            return

        if self.plates.isChecked():
            for name in ("best.pt", "best_char_reader.pt"):
                if not (MODELS_DIR / name).exists():
                    QMessageBox.warning(
                        self,
                        "Missing plate model",
                        f"Required model not found: models/{name}",
                    )
                    return

        if not (MODELS_DIR / "yolo11n.pt").exists():
            QMessageBox.warning(
                self,
                "Missing object model",
                "Required model not found: models/yolo11n.pt",
            )
            return

        if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            QMessageBox.critical(
                self,
                "FFmpeg required",
                "FFmpeg and FFprobe must be installed and available in PATH.",
            )
            return

        zone_cfg = load_zone_config(DEFAULT_ZONES_PATH)
        dwell = float(zone_cfg.dwell_seconds) if zone_cfg else 1.5

        DATA_DIR.mkdir(parents=True, exist_ok=True)
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        cfg = AnalysisConfig(
            video_path=self.video_path,
            output_root=DATA_DIR,
            sample_fps=float(self.sample_fps.value()),
            confidence=float(self.conf.value()),
            imgsz=int(self.imgsz.value()),
            save_annotated=self.save_annotated.isChecked(),
            detect_faces=self.faces.isChecked(),
            detect_plates=self.plates.isChecked(),
            detect_zones=self.zones.isChecked(),
            plate_confidence=float(self.plate_conf.value()),
            zones_path=DEFAULT_ZONES_PATH,
            zone_dwell_seconds=dwell,
            object_model=MODELS_DIR / "yolo11n.pt",
            plate_model=MODELS_DIR / "best.pt",
            character_model=MODELS_DIR / "best_char_reader.pt",
        )

        self.log_box.clear()
        self.progress.setValue(0)
        self._reset_live_stats()
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.open_results_btn.setEnabled(False)
        self.status_label.setText("Starting analysis…")

        self.worker = AnalysisWorker(cfg)
        self.worker.progress.connect(self.on_progress)
        self.worker.log.connect(self.log_box.append)
        self.worker.stats.connect(self.on_stats)
        self.worker.finished_ok.connect(self.on_finished)
        self.worker.failed.connect(self.on_failed)
        self.worker.start()

    def stop_analysis(self) -> None:
        if self.worker and self.worker.isRunning():
            self.worker.request_stop()
            self.status_label.setText("Stopping after the current frame…")
            self.stop_btn.setEnabled(False)

    def open_last_results(self) -> None:
        if self.last_output and self.last_output.exists():
            self.results_browser.load_directory(self.last_output)
            self.dashboard_tab.load_directory(self.last_output)
            self.tabs.setCurrentWidget(self.dashboard_tab)
        else:
            QMessageBox.information(self, "No results", "No completed results yet.")

    def _open_run_in_results(self, path: str) -> None:
        self.results_browser.load_directory(path)
        self.tabs.setCurrentWidget(self.results_browser)

    def _reset_live_stats(self) -> None:
        for cell in (
            self.stat_people,
            self.stat_vehicles,
            self.stat_faces,
            self.stat_plates,
            self.stat_zones,
            self.stat_unique_plates,
            self.stat_events,
            self.stat_frames,
        ):
            cell.value_label.setText("0")

    def on_progress(self, value: int, message: str) -> None:
        self.progress.setValue(value)
        self.status_label.setText(message)

    def on_stats(self, stats: dict) -> None:
        self.stat_people.value_label.setText(str(stats.get("unique_people_count", 0)))
        self.stat_vehicles.value_label.setText(
            str(stats.get("unique_vehicle_count", 0))
        )
        self.stat_faces.value_label.setText(str(stats.get("face_count", 0)))
        self.stat_plates.value_label.setText(str(stats.get("plate_count", 0)))
        self.stat_zones.value_label.setText(str(stats.get("zone_entries", 0)))
        self.stat_unique_plates.value_label.setText(
            str(stats.get("unique_plates", 0))
        )
        self.stat_events.value_label.setText(str(stats.get("event_count", 0)))
        self.stat_frames.value_label.setText(str(stats.get("processed_frames", 0)))

    def on_finished(self, output: str) -> None:
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.open_results_btn.setEnabled(True)
        self.progress.setValue(100)
        self.status_label.setText("Analysis finished.")
        self.last_output = Path(output)
        self.log_box.append(f"\nOutput folder: {output}")
        self.results_browser.refresh_runs()
        self.results_browser.load_directory(output)
        self.dashboard_tab.load_directory(output)
        QMessageBox.information(
            self,
            "Analysis complete",
            f"Results saved to:\n{output}\n\n"
            "Open the Dashboard tab for charts, or Results to review crops.",
        )

    def on_failed(self, error: str) -> None:
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.status_label.setText("Analysis failed.")
        self.log_box.append("ERROR: " + error)
        QMessageBox.critical(self, "Analysis failed", error)

    def closeEvent(self, event) -> None:
        if self.worker and self.worker.isRunning():
            self.worker.request_stop()
            self.worker.wait(5000)
        event.accept()
