"""Analysis configuration for the AI Outdoor Security Video Analyzer."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


APP_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = APP_DIR / "models"
DATA_DIR = APP_DIR / "data"
CONFIG_DIR = APP_DIR / "config"


@dataclass
class AnalysisConfig:
    """Runtime settings for a single video analysis job."""

    video_path: Path
    output_root: Path = field(default_factory=lambda: DATA_DIR)

    # Frame sampling and object detection
    sample_fps: float = 2.0
    confidence: float = 0.35
    imgsz: int = 640

    # Output options
    save_annotated: bool = True
    detect_faces: bool = True
    detect_plates: bool = True
    detect_zones: bool = True

    # Model paths (absolute or relative to app root)
    object_model: Path = field(default_factory=lambda: MODELS_DIR / "yolo11n.pt")
    plate_model: Path = field(default_factory=lambda: MODELS_DIR / "best.pt")
    character_model: Path = field(
        default_factory=lambda: MODELS_DIR / "best_char_reader.pt"
    )

    # Plate detector / character reader (GTX 1650–friendly sizes)
    plate_confidence: float = 0.25
    plate_imgsz: int = 960
    character_confidence: float = 0.20
    character_imgsz: int = 640

    # Red-zone / door entry
    zones_path: Path = field(default_factory=lambda: CONFIG_DIR / "camera_zones.json")
    zone_dwell_seconds: float = 1.5

    # Face detection: only inside person boxes, and only when approaching
    face_min_person_height: int = 80
    face_max_per_track: int = 3
    face_approach_ratio: float = 1.02  # height growth vs previous sample

    # Annotated preview resolution (keeps output light)
    preview_width: int = 1280
    preview_height: int = 720

    # Periodic CUDA cache clear interval (frames) for limited VRAM
    cuda_cache_interval: int = 30
