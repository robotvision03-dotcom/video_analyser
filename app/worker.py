"""Background worker thread for non-blocking video analysis."""

from __future__ import annotations

from PySide6.QtCore import QThread, Signal

from app.analyzer import VideoAnalyzer
from app.config import AnalysisConfig


class AnalysisWorker(QThread):
    """Runs VideoAnalyzer off the GUI thread."""

    progress = Signal(int, str)
    log = Signal(str)
    stats = Signal(dict)
    finished_ok = Signal(str)
    failed = Signal(str)

    def __init__(self, config: AnalysisConfig):
        super().__init__()
        self.config = config
        self.analyzer: VideoAnalyzer | None = None

    def run(self) -> None:
        try:
            self.analyzer = VideoAnalyzer(
                self.config,
                progress_callback=lambda p, s: self.progress.emit(p, s),
                log_callback=self.log.emit,
                stats_callback=self.stats.emit,
                stop_check=lambda: self.isInterruptionRequested(),
            )
            output = self.analyzer.run()
            self.finished_ok.emit(str(output))
        except Exception as exc:
            self.failed.emit(str(exc))

    def request_stop(self) -> None:
        self.requestInterruption()
        if self.analyzer is not None:
            self.analyzer.stop()
