"""Visual statistics dashboard: KPIs, rankings, and trend charts."""

from __future__ import annotations

from pathlib import Path

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from app.config import DATA_DIR
from app.dashboard_data import (
    DashboardData,
    MultiRunTrend,
    list_runs,
    load_multi_run_trend,
    load_run_dashboard,
)


# Calm security-dashboard palette (no purple / neon)
COLORS = {
    "people": "#1b7f4e",
    "vehicles": "#1e5bb8",
    "plates": "#0f766e",
    "faces": "#9a3412",
    "zones": "#b45309",
    "grid": "#d5dde5",
    "text": "#1a2332",
    "muted": "#5a6a7a",
    "bars": [
        "#1e5bb8",
        "#0f766e",
        "#1b7f4e",
        "#b45309",
        "#9a3412",
        "#334155",
        "#0369a1",
        "#15803d",
    ],
}


class MplCanvas(FigureCanvas):
    def __init__(self, width=5, height=3.2, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi, tight_layout=True)
        self.fig.patch.set_facecolor("#ffffff")
        super().__init__(self.fig)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.axes = self.fig.add_subplot(111)
        self._style_axes(self.axes)

    @staticmethod
    def _style_axes(ax) -> None:
        ax.set_facecolor("#f8fafc")
        ax.tick_params(colors=COLORS["muted"], labelsize=8)
        for spine in ax.spines.values():
            spine.set_color(COLORS["grid"])
        ax.grid(True, axis="y", color=COLORS["grid"], linewidth=0.8, alpha=0.8)


class KpiCard(QFrame):
    def __init__(self, title: str, color: str, parent=None):
        super().__init__(parent)
        self.setObjectName("KpiCard")
        self.setStyleSheet(
            f"""
            QFrame#KpiCard {{
                background: #ffffff;
                border: 1px solid #d5dde5;
                border-top: 3px solid {color};
                border-radius: 8px;
            }}
            """
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        self.value = QLabel("0")
        self.value.setObjectName("StatValue")
        self.value.setAlignment(Qt.AlignCenter)
        caption = QLabel(title)
        caption.setObjectName("StatCaption")
        caption.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.value)
        layout.addWidget(caption)

    def set_value(self, value) -> None:
        self.value.setText(str(value))


class DashboardTab(QWidget):
    """Interactive dashboard for one analysis run + cross-run trends."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._current: DashboardData | None = None
        self._build_ui()
        self.refresh_runs()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 12, 8, 8)
        root.setSpacing(10)

        top = QHBoxLayout()
        top.addWidget(QLabel("Analysis run:"))
        self.run_combo = QComboBox()
        self.run_combo.setMinimumWidth(360)
        self.run_combo.currentIndexChanged.connect(self._on_run_changed)
        refresh_btn = QPushButton("Refresh")
        refresh_btn.clicked.connect(self.refresh_runs)
        open_results = QPushButton("Open this run in Results")
        open_results.clicked.connect(self._emit_open_results)
        top.addWidget(self.run_combo, 1)
        top.addWidget(refresh_btn)
        top.addWidget(open_results)
        root.addLayout(top)

        self.subtitle = QLabel("Select a completed analysis to visualize statistics.")
        self.subtitle.setObjectName("SubtitleLabel")
        self.subtitle.setWordWrap(True)
        root.addWidget(self.subtitle)

        # Scrollable body
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        body = QWidget()
        self.body_layout = QVBoxLayout(body)
        self.body_layout.setSpacing(12)

        # KPI row
        kpi_wrap = QWidget()
        self.kpi_grid = QGridLayout(kpi_wrap)
        self.kpi_grid.setSpacing(8)
        self.kpi_people = KpiCard("People tracks", COLORS["people"])
        self.kpi_vehicles = KpiCard("Vehicle tracks", COLORS["vehicles"])
        self.kpi_faces = KpiCard("Faces saved", COLORS["faces"])
        self.kpi_plates = KpiCard("Plate reads", COLORS["plates"])
        self.kpi_unique_plates = KpiCard("Unique plates", COLORS["plates"])
        self.kpi_zones = KpiCard("Zone entries", COLORS["zones"])
        for i, card in enumerate(
            [
                self.kpi_people,
                self.kpi_vehicles,
                self.kpi_faces,
                self.kpi_plates,
                self.kpi_unique_plates,
                self.kpi_zones,
            ]
        ):
            self.kpi_grid.addWidget(card, 0, i)
        self.body_layout.addWidget(kpi_wrap)

        # Chart grid 2x2
        charts = QGridLayout()
        charts.setSpacing(10)

        self.plate_canvas = MplCanvas(5.5, 3.4)
        self.vehicle_canvas = MplCanvas(5.5, 3.4)
        self.trend_canvas = MplCanvas(11, 3.6)
        self.object_canvas = MplCanvas(5.5, 3.2)
        self.multi_canvas = MplCanvas(11, 3.6)
        self.zone_canvas = MplCanvas(5.5, 3.2)

        charts.addWidget(self._chart_box("Most frequent license plates", self.plate_canvas), 0, 0)
        charts.addWidget(
            self._chart_box("Vehicles with most appearances", self.vehicle_canvas), 0, 1
        )
        charts.addWidget(
            self._chart_box(
                "Activity trend inside this recording (unique tracks / detections per time bucket)",
                self.trend_canvas,
            ),
            1,
            0,
            1,
            2,
        )
        charts.addWidget(self._chart_box("Detection mix by class", self.object_canvas), 2, 0)
        charts.addWidget(self._chart_box("Zone / door entries", self.zone_canvas), 2, 1)
        charts.addWidget(
            self._chart_box(
                "Trend across recent analysis runs",
                self.multi_canvas,
            ),
            3,
            0,
            1,
            2,
        )
        self.body_layout.addLayout(charts)

        # Galleries
        gal = QHBoxLayout()
        self.face_gallery = self._gallery_box("Recent faces")
        self.plate_gallery = self._gallery_box("Recent plates")
        self.vehicle_gallery = self._gallery_box("Recent vehicles")
        gal.addWidget(self.face_gallery["group"])
        gal.addWidget(self.plate_gallery["group"])
        gal.addWidget(self.vehicle_gallery["group"])
        self.body_layout.addLayout(gal)

        self.body_layout.addStretch(1)
        scroll.setWidget(body)
        root.addWidget(scroll, 1)

        self._open_results_callback = None

    def set_open_results_callback(self, callback) -> None:
        self._open_results_callback = callback

    def _emit_open_results(self) -> None:
        if self._current and self._open_results_callback:
            self._open_results_callback(self._current.run_path)

    @staticmethod
    def _chart_box(title: str, canvas: MplCanvas) -> QGroupBox:
        box = QGroupBox(title)
        layout = QVBoxLayout(box)
        layout.addWidget(canvas)
        return box

    def _gallery_box(self, title: str) -> dict:
        group = QGroupBox(title)
        layout = QHBoxLayout(group)
        layout.setSpacing(6)
        thumbs: list[QLabel] = []
        for _ in range(5):
            lab = QLabel()
            lab.setFixedSize(110, 84)
            lab.setAlignment(Qt.AlignCenter)
            lab.setStyleSheet(
                "background:#eef2f6; border:1px solid #d5dde5; border-radius:4px;"
            )
            lab.setText("—")
            layout.addWidget(lab)
            thumbs.append(lab)
        layout.addStretch(1)
        return {"group": group, "thumbs": thumbs, "layout": layout}

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def refresh_runs(self) -> None:
        current = self.run_combo.currentData()
        self.run_combo.blockSignals(True)
        self.run_combo.clear()
        runs = list_runs(DATA_DIR)
        for run in runs:
            self.run_combo.addItem(run.name, str(run))
        self.run_combo.blockSignals(False)

        if not runs:
            self._clear_dashboard()
            self.subtitle.setText("No analysis results yet. Run an analysis first.")
            return

        # Restore selection or pick newest
        idx = 0
        if current:
            for i in range(self.run_combo.count()):
                if self.run_combo.itemData(i) == current:
                    idx = i
                    break
        self.run_combo.setCurrentIndex(idx)
        self._on_run_changed(idx)

    def load_directory(self, path: str | Path) -> None:
        path = Path(path)
        self.refresh_runs()
        for i in range(self.run_combo.count()):
            if Path(self.run_combo.itemData(i)) == path:
                self.run_combo.setCurrentIndex(i)
                return
        # External / new run not listed yet
        self.run_combo.blockSignals(True)
        self.run_combo.insertItem(0, path.name, str(path))
        self.run_combo.setCurrentIndex(0)
        self.run_combo.blockSignals(False)
        self._render(load_run_dashboard(path))

    def _on_run_changed(self, index: int) -> None:
        if index < 0:
            return
        data = self.run_combo.itemData(index)
        if not data:
            return
        self._render(load_run_dashboard(Path(data)))

    def _clear_dashboard(self) -> None:
        self._current = None
        for card in (
            self.kpi_people,
            self.kpi_vehicles,
            self.kpi_faces,
            self.kpi_plates,
            self.kpi_unique_plates,
            self.kpi_zones,
        ):
            card.set_value(0)
        for canvas in (
            self.plate_canvas,
            self.vehicle_canvas,
            self.trend_canvas,
            self.object_canvas,
            self.multi_canvas,
            self.zone_canvas,
        ):
            canvas.axes.clear()
            canvas._style_axes(canvas.axes)
            canvas.axes.text(
                0.5,
                0.5,
                "No data",
                ha="center",
                va="center",
                color=COLORS["muted"],
                transform=canvas.axes.transAxes,
            )
            canvas.draw()
        for gallery in (self.face_gallery, self.plate_gallery, self.vehicle_gallery):
            for thumb in gallery["thumbs"]:
                thumb.setPixmap(QPixmap())
                thumb.setText("—")

    # ------------------------------------------------------------------
    # Render
    # ------------------------------------------------------------------

    def _render(self, data: DashboardData) -> None:
        self._current = data
        src = Path(data.source_video).name if data.source_video else data.run_name
        bits = [f"Run: {data.run_name}", f"Source: {src}"]
        if data.source_recording_time:
            bits.append(f"Recording time: {data.source_recording_time}")
        if data.device:
            bits.append(f"Device: {data.device}")
        self.subtitle.setText("  ·  ".join(bits))

        self.kpi_people.set_value(data.unique_people)
        self.kpi_vehicles.set_value(data.unique_vehicles)
        self.kpi_faces.set_value(data.face_count)
        self.kpi_plates.set_value(data.plate_detections)
        self.kpi_unique_plates.set_value(data.unique_plates)
        self.kpi_zones.set_value(data.zone_entries)

        self._draw_hbar(
            self.plate_canvas,
            data.top_plates,
            "Appearances",
            COLORS["plates"],
            empty="No license plates in this run",
        )
        self._draw_hbar(
            self.vehicle_canvas,
            data.top_vehicle_tracks,
            "Frame appearances",
            COLORS["vehicles"],
            empty="No vehicles in this run",
        )
        self._draw_activity_trend(data)
        self._draw_object_mix(data)
        self._draw_zones(data)
        self._draw_multi_run_trend()
        self._fill_gallery(self.face_gallery, data.face_images)
        self._fill_gallery(self.plate_gallery, data.plate_images)
        self._fill_gallery(self.vehicle_gallery, data.vehicle_images)

    def _draw_hbar(
        self,
        canvas: MplCanvas,
        pairs: list[tuple[str, int]],
        xlabel: str,
        color: str,
        empty: str,
    ) -> None:
        ax = canvas.axes
        ax.clear()
        canvas._style_axes(ax)
        if not pairs:
            ax.text(
                0.5,
                0.5,
                empty,
                ha="center",
                va="center",
                color=COLORS["muted"],
                transform=ax.transAxes,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            canvas.draw()
            return

        labels = [p[0] for p in reversed(pairs)]
        values = [p[1] for p in reversed(pairs)]
        ax.barh(labels, values, color=color, height=0.65)
        ax.set_xlabel(xlabel, color=COLORS["muted"], fontsize=8)
        for i, v in enumerate(values):
            ax.text(v + max(values) * 0.01, i, str(v), va="center", fontsize=8)
        canvas.draw()

    def _draw_activity_trend(self, data: DashboardData) -> None:
        ax = self.trend_canvas.axes
        ax.clear()
        self.trend_canvas._style_axes(ax)
        if not data.timeline_labels:
            ax.text(
                0.5,
                0.5,
                "No timeline data",
                ha="center",
                va="center",
                color=COLORS["muted"],
                transform=ax.transAxes,
            )
            self.trend_canvas.draw()
            return

        x = list(range(len(data.timeline_labels)))
        ax.plot(
            x,
            data.timeline_people,
            marker="o",
            linewidth=2,
            color=COLORS["people"],
            label="People (unique tracks in bucket)",
        )
        ax.plot(
            x,
            data.timeline_vehicles,
            marker="o",
            linewidth=2,
            color=COLORS["vehicles"],
            label="Vehicles (unique tracks in bucket)",
        )
        ax.plot(
            x,
            data.timeline_plates,
            marker="s",
            linewidth=2,
            color=COLORS["plates"],
            label="Plate detections",
        )
        ax.plot(
            x,
            data.timeline_faces,
            marker="^",
            linewidth=2,
            color=COLORS["faces"],
            label="Faces saved",
        )
        ax.set_xticks(x)
        labels = data.timeline_labels
        step = max(1, len(labels) // 10)
        ax.set_xticklabels(
            [labels[i] if i % step == 0 else "" for i in range(len(labels))],
            rotation=30,
            ha="right",
            fontsize=7,
        )
        ax.set_ylabel("Count", color=COLORS["muted"], fontsize=8)
        ax.set_xlabel("Recording time", color=COLORS["muted"], fontsize=8)
        ax.legend(loc="upper right", fontsize=7, frameon=False)
        self.trend_canvas.draw()

    def _draw_object_mix(self, data: DashboardData) -> None:
        ax = self.object_canvas.axes
        ax.clear()
        self.object_canvas._style_axes(ax)
        items = sorted(data.object_counts.items(), key=lambda kv: kv[1], reverse=True)
        if not items:
            ax.text(
                0.5,
                0.5,
                "No object counts",
                ha="center",
                va="center",
                color=COLORS["muted"],
                transform=ax.transAxes,
            )
            self.object_canvas.draw()
            return
        labels = [k for k, _ in items]
        values = [v for _, v in items]
        colors = [COLORS["bars"][i % len(COLORS["bars"])] for i in range(len(labels))]
        ax.bar(labels, values, color=colors)
        ax.set_ylabel("Detections", color=COLORS["muted"], fontsize=8)
        ax.tick_params(axis="x", rotation=25, labelsize=8)
        self.object_canvas.draw()

    def _draw_zones(self, data: DashboardData) -> None:
        ax = self.zone_canvas.axes
        ax.clear()
        self.zone_canvas._style_axes(ax)
        if not data.zone_stats:
            ax.text(
                0.5,
                0.5,
                "No zone entries\n(paint zones in Settings)",
                ha="center",
                va="center",
                color=COLORS["muted"],
                transform=ax.transAxes,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            self.zone_canvas.draw()
            return

        names = list(data.zone_stats.keys())
        entries = [int(data.zone_stats[n].get("entries", 0)) for n in names]
        people = [int(data.zone_stats[n].get("unique_people", 0)) for n in names]
        x = list(range(len(names)))
        width = 0.38
        ax.bar(
            [i - width / 2 for i in x],
            entries,
            width=width,
            color=COLORS["zones"],
            label="Entries",
        )
        ax.bar(
            [i + width / 2 for i in x],
            people,
            width=width,
            color=COLORS["people"],
            label="Unique people",
        )
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=8)
        ax.set_ylabel("Count", color=COLORS["muted"], fontsize=8)
        ax.legend(fontsize=7, frameon=False)
        self.zone_canvas.draw()

    def _draw_multi_run_trend(self) -> None:
        ax = self.multi_canvas.axes
        ax.clear()
        self.multi_canvas._style_axes(ax)
        trend: MultiRunTrend = load_multi_run_trend(limit=12)
        if len(trend.labels) < 1:
            ax.text(
                0.5,
                0.5,
                "Need analysis runs for cross-run trends",
                ha="center",
                va="center",
                color=COLORS["muted"],
                transform=ax.transAxes,
            )
            self.multi_canvas.draw()
            return

        x = list(range(len(trend.labels)))
        ax.plot(x, trend.people, marker="o", color=COLORS["people"], label="People")
        ax.plot(
            x, trend.vehicles, marker="o", color=COLORS["vehicles"], label="Vehicles"
        )
        ax.plot(x, trend.faces, marker="^", color=COLORS["faces"], label="Faces")
        ax.plot(
            x,
            trend.unique_plates,
            marker="s",
            color=COLORS["plates"],
            label="Unique plates",
        )
        ax.plot(
            x, trend.zone_entries, marker="d", color=COLORS["zones"], label="Zone entries"
        )
        ax.set_xticks(x)
        ax.set_xticklabels(trend.labels, rotation=25, ha="right", fontsize=7)
        ax.set_ylabel("Count", color=COLORS["muted"], fontsize=8)
        ax.set_xlabel("Analysis run (oldest → newest)", color=COLORS["muted"], fontsize=8)
        ax.legend(loc="upper left", fontsize=7, frameon=False, ncol=3)
        self.multi_canvas.draw()

    def _fill_gallery(self, gallery: dict, paths: list[str]) -> None:
        thumbs: list[QLabel] = gallery["thumbs"]
        recent = list(reversed(paths[-5:])) if paths else []
        for i, thumb in enumerate(thumbs):
            if i >= len(recent):
                thumb.setPixmap(QPixmap())
                thumb.setText("—")
                continue
            pix = QPixmap(recent[i])
            if pix.isNull():
                thumb.setText("?")
                continue
            thumb.setText("")
            thumb.setPixmap(
                pix.scaled(thumb.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            )
            thumb.setToolTip(Path(recent[i]).name)
