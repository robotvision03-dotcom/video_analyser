"""Application stylesheet — professional outdoor-security look."""

APP_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #f3f5f7;
    color: #1a2332;
    font-family: "Segoe UI", "Candara", sans-serif;
    font-size: 13px;
}

QLabel#TitleLabel {
    font-size: 22px;
    font-weight: 700;
    color: #0f2744;
    letter-spacing: 0.3px;
}

QLabel#SubtitleLabel {
    color: #4a5a6a;
    font-size: 12px;
}

QLabel#GpuOk {
    padding: 6px 12px;
    background: #e3f2e8;
    color: #1b5e20;
    border: 1px solid #a5d6a7;
    border-radius: 6px;
    font-weight: 600;
}

QLabel#GpuWarn {
    padding: 6px 12px;
    background: #fff6e0;
    color: #8a5a00;
    border: 1px solid #ffe082;
    border-radius: 6px;
    font-weight: 600;
}

QGroupBox {
    background: #ffffff;
    border: 1px solid #d5dde5;
    border-radius: 8px;
    margin-top: 12px;
    padding: 14px 12px 12px 12px;
    font-weight: 600;
}

QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
    color: #0f2744;
}

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
    background: #ffffff;
    border: 1px solid #c5d0db;
    border-radius: 5px;
    padding: 6px 8px;
    min-height: 22px;
}

QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border: 1px solid #2f6fed;
}

QPushButton {
    background: #e8eef5;
    border: 1px solid #b8c6d6;
    border-radius: 6px;
    padding: 8px 14px;
    font-weight: 600;
    color: #0f2744;
}

QPushButton:hover {
    background: #d9e4f0;
}

QPushButton:pressed {
    background: #c8d6e6;
}

QPushButton:disabled {
    color: #8a96a3;
    background: #eef1f4;
}

QPushButton#PrimaryButton {
    background: #1e5bb8;
    border: 1px solid #174a94;
    color: #ffffff;
}

QPushButton#PrimaryButton:hover {
    background: #2569cf;
}

QPushButton#PrimaryButton:disabled {
    background: #9bb6d9;
    border-color: #9bb6d9;
    color: #eef3fa;
}

QPushButton#DangerButton {
    background: #c62828;
    border: 1px solid #a11f1f;
    color: #ffffff;
}

QPushButton#DangerButton:hover {
    background: #d32f2f;
}

QPushButton#DangerButton:disabled {
    background: #e8a0a0;
    border-color: #e8a0a0;
    color: #f8eaea;
}

QProgressBar {
    border: 1px solid #c5d0db;
    border-radius: 6px;
    background: #ffffff;
    text-align: center;
    min-height: 18px;
}

QProgressBar::chunk {
    background: #2f6fed;
    border-radius: 5px;
}

QTextEdit, QListWidget, QTableWidget {
    background: #ffffff;
    border: 1px solid #d5dde5;
    border-radius: 6px;
}

QTabWidget::pane {
    border: 1px solid #d5dde5;
    border-radius: 8px;
    background: #ffffff;
    top: -1px;
}

QTabBar::tab {
    background: #e8eef5;
    border: 1px solid #d5dde5;
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    padding: 8px 16px;
    margin-right: 2px;
    font-weight: 600;
}

QTabBar::tab:selected {
    background: #ffffff;
    color: #1e5bb8;
}

QLabel#StatValue {
    font-size: 20px;
    font-weight: 700;
    color: #0f2744;
}

QLabel#StatCaption {
    color: #5a6a7a;
    font-size: 11px;
}

QCheckBox {
    spacing: 8px;
}

QScrollArea {
    border: none;
    background: transparent;
}
"""
