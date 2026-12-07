"""Entry point for the AI Outdoor Security Video Analyzer."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is on sys.path when launched as a script
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    from PySide6.QtWidgets import QApplication
    from app.main_window import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("AI Outdoor Security Video Analyzer")
    app.setOrganizationName("LocalSecurityAnalyzer")
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
