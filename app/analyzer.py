"""Core video analysis engine: decode, detect, track, report."""

from __future__ import annotations

import csv
import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from app.config import AnalysisConfig, APP_DIR
from app.zones import (
    ZoneDwellTracker,
    draw_zones_on_image,
    load_zone_config,
)


# COCO classes used for outdoor security scenes
PERSON_CLASS = [0]
VEHICLE_CLASSES = [2, 3, 5, 7]  # car, motorcycle, bus, truck
VEHICLE_LABELS = {"car", "motorcycle", "bus", "truck"}


class VideoAnalyzer:
    """Analyze a security recording with YOLO tracking, faces, and Iranian plates."""

    def __init__(
        self,
        cfg: AnalysisConfig,
        progress_callback: Optional[Callable[[int, str], None]] = None,
        log_callback: Optional[Callable[[str], None]] = None,
        stats_callback: Optional[Callable[[dict], None]] = None,
        stop_check: Optional[Callable[[], bool]] = None,
    ):
        self.cfg = cfg
        self.progress_callback = progress_callback
        self.log_callback = log_callback
        self.stats_callback = stats_callback
        self.stop_check = stop_check

        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.use_cuda = torch.cuda.is_available()

        self.object_model = None
        self.person_model = None
        self.vehicle_model = None
        self.plate_model = None
        self.character_model = None
        self.face_detector = None

        self.output_dir: Optional[Path] = None
        self.csv_file = None
        self.csv_writer = None
        self.detections: list[dict] = []

        self.stats: dict = {
            "source_video": "",
            "video_duration_seconds": 0.0,
            "sample_fps": 0.0,
            "processed_frames": 0,
            "people_tracks": [],
            "vehicle_tracks": [],
            "unique_people_count": 0,
            "unique_vehicle_count": 0,
            "face_count": 0,
            "plate_count": 0,
            "unique_plates": [],
            "zone_entries": 0,
            "zone_stats": {},
            "event_count": 0,
            "object_counts": {},
            "plate_results": [],
            "device": "",
            "models": {},
            "started_at": "",
            "completed_at": "",
            "status": "not_started",
            "source_recording_time": "",
        }

        self.start_time: Optional[str] = None
        self.source_datetime: Optional[datetime] = None

        self.video_width = 0
        self.video_height = 0
        self.video_fps = 0.0
        self.video_duration = 0.0
        self.processed_frames = 0

        self.seen_people: set[int] = set()
        self.seen_vehicles: set[int] = set()
        self._stop_requested = False
        self._events: list[dict] = []

        # Zone / door entry tracking
        self.zone_config = None
        self.zone_tracker: Optional[ZoneDwellTracker] = None

        # Face approach history: track_id -> last person height px
        self._person_heights: dict[int, float] = {}
        self._faces_saved_per_track: dict[int, int] = {}
        self._unique_plate_texts: set[str] = set()
        # Offset vehicle track IDs so they never collide with person IDs
        self._vehicle_id_offset = 100000

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------

    def log(self, message: str) -> None:
        text = str(message)
        print(text)
        if self.log_callback:
            try:
                self.log_callback(text)
            except Exception:
                pass

    def progress(self, percent: int, message: str = "") -> None:
        percent = max(0, min(100, int(percent)))
        if self.progress_callback:
            try:
                self.progress_callback(percent, str(message))
            except Exception:
                pass

    def emit_stats(self) -> None:
        zone_entries = 0
        zone_stats = {}
        if self.zone_tracker is not None:
            zone_stats = self.zone_tracker.summary()
            zone_entries = sum(v.get("entries", 0) for v in zone_stats.values())
        snapshot = {
            "processed_frames": self.processed_frames,
            "unique_people_count": len(self.seen_people),
            "unique_vehicle_count": len(self.seen_vehicles),
            "face_count": self.stats["face_count"],
            "plate_count": self.stats["plate_count"],
            "unique_plates": len(self._unique_plate_texts),
            "zone_entries": zone_entries,
            "zone_stats": zone_stats,
            "event_count": len(self._events),
            "object_counts": dict(self.stats["object_counts"]),
            "status": self.stats["status"],
        }
        if self.stats_callback:
            try:
                self.stats_callback(snapshot)
            except Exception:
                pass

    def should_stop(self) -> bool:
        if self._stop_requested:
            return True
        if self.stop_check:
            try:
                return bool(self.stop_check())
            except Exception:
                return False
        return False

    def stop(self) -> None:
        self._stop_requested = True

    # ------------------------------------------------------------------
    # Paths / output
    # ------------------------------------------------------------------

    def prepare_output(self) -> None:
        video_path = Path(self.cfg.video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        folder_name = f"{video_path.stem}_{timestamp}"
        self.output_dir = Path(self.cfg.output_root) / folder_name
        self.output_dir.mkdir(parents=True, exist_ok=True)

        for folder in (
            "faces",
            "vehicles",
            "license_plates",
            "license_plates/crops",
            "license_plates/chars",
            "license_plates/texts",
            "events",
            "zones",
        ):
            (self.output_dir / folder).mkdir(parents=True, exist_ok=True)

        csv_path = self.output_dir / "detections.csv"
        self.csv_file = open(csv_path, "w", newline="", encoding="utf-8-sig")
        self.csv_writer = csv.DictWriter(
            self.csv_file,
            fieldnames=[
                "video_time_seconds",
                "wallclock_source_time",
                "track_id",
                "object_type",
                "confidence",
                "x1",
                "y1",
                "x2",
                "y2",
                "plate_text",
                "notes",
            ],
        )
        self.csv_writer.writeheader()
        self.csv_file.flush()

        # Save a copy of the analysis config for reproducibility
        config_path = self.output_dir / "analysis_config.json"
        with open(config_path, "w", encoding="utf-8") as fh:
            payload = asdict(self.cfg)
            for key, value in payload.items():
                if isinstance(value, Path):
                    payload[key] = str(value)
            json.dump(payload, fh, indent=2, ensure_ascii=False)

    def get_source_datetime(self) -> Optional[datetime]:
        """Parse recording time from Hikvision-style filenames."""
        filename = Path(self.cfg.video_path).stem
        patterns = [
            (r"(\d{4}-\d{2}-\d{2})_(\d{2}-\d{2}-\d{2})", "%Y-%m-%d_%H-%M-%S"),
            (r"(\d{4}_\d{2}_\d{2})_(\d{2}_\d{2}_\d{2})", "%Y_%m_%d_%H_%M_%S"),
            (r"(\d{8})_(\d{6})", "%Y%m%d_%H%M%S"),
            (r"(\d{4}-\d{2}-\d{2})[T _](\d{2}:\d{2}:\d{2})", "%Y-%m-%d_%H:%M:%S"),
        ]
        for pattern, fmt in patterns:
            match = re.search(pattern, filename)
            if not match:
                continue
            try:
                combined = match.group(1) + "_" + match.group(2)
                return datetime.strptime(combined, fmt)
            except ValueError:
                continue
        return None

    def get_wallclock_time(self, video_seconds: float) -> str:
        if self.source_datetime is None:
            return ""
        dt = self.source_datetime + timedelta(seconds=float(video_seconds))
        return dt.strftime("%Y-%m-%d %H:%M:%S")

    # ------------------------------------------------------------------
    # FFmpeg / FFprobe
    # ------------------------------------------------------------------

    @staticmethod
    def executable_path(name: str) -> str:
        path = shutil.which(name)
        if path:
            return path
        raise FileNotFoundError(
            f"{name} was not found in PATH. "
            "Install FFmpeg and add its bin directory to PATH."
        )

    def probe_video(self) -> None:
        ffprobe = self.executable_path("ffprobe")
        command = [
            ffprobe,
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,avg_frame_rate,duration,codec_name",
            "-show_entries",
            "format=duration",
            "-of", "json",
            str(self.cfg.video_path),
        ]
        result = subprocess.run(
            command, capture_output=True, text=True, check=True
        )
        info = json.loads(result.stdout)
        streams = info.get("streams", [])
        if not streams:
            raise RuntimeError("No video stream found in the selected file.")

        stream = streams[0]
        self.video_width = int(stream["width"])
        self.video_height = int(stream["height"])
        codec = stream.get("codec_name", "unknown")

        duration = stream.get(
            "duration", info.get("format", {}).get("duration", 0)
        )
        self.video_duration = float(duration or 0)

        fps_string = (
            stream.get("avg_frame_rate")
            or stream.get("r_frame_rate")
            or "25/1"
        )
        try:
            numerator, denominator = fps_string.split("/")
            self.video_fps = float(numerator) / float(denominator)
        except Exception:
            self.video_fps = 25.0

        self.log(f"Video codec: {codec}")
        self.log(f"Video resolution: {self.video_width}x{self.video_height}")
        self.log(f"Source FPS: {self.video_fps:.2f}")
        self.log(f"Duration: {self.video_duration:.1f} seconds")

        if self.video_width <= 0 or self.video_height <= 0:
            raise RuntimeError("Invalid video dimensions reported by FFprobe.")

    # ------------------------------------------------------------------
    # Models
    # ------------------------------------------------------------------

    def _resolve_model(self, path: Path) -> Path:
        path = Path(path)
        if not path.is_absolute():
            path = APP_DIR / path
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        return path

    def load_models(self) -> None:
        object_path = self._resolve_model(self.cfg.object_model)
        plate_path = self._resolve_model(self.cfg.plate_model)
        character_path = self._resolve_model(self.cfg.character_model)

        self.log("Loading YOLO models...")
        if self.use_cuda:
            self.log(f"GPU: {torch.cuda.get_device_name(0)}")
            props = torch.cuda.get_device_properties(0)
            vram_gb = props.total_memory / (1024 ** 3)
            self.log(f"VRAM: {vram_gb:.1f} GB — using half-precision inference")
        else:
            self.log("CUDA unavailable. Using CPU fallback.")

        # Two model instances so person/vehicle ByteTrack states stay independent.
        # A shared tracker lets large car boxes swallow nearby person tracks.
        self.object_model = YOLO(str(object_path))
        self.person_model = self.object_model
        self.vehicle_model = YOLO(str(object_path))

        if self.cfg.detect_plates:
            self.plate_model = YOLO(str(plate_path))
            self.character_model = YOLO(str(character_path))

        self.face_detector = None
        if self.cfg.detect_faces:
            cascade_path = (
                Path(cv2.data.haarcascades)
                / "haarcascade_frontalface_default.xml"
            )
            self.face_detector = cv2.CascadeClassifier(str(cascade_path))
            if self.face_detector.empty():
                self.log("WARNING: Face detector could not be loaded.")
                self.face_detector = None

        self.stats["device"] = (
            torch.cuda.get_device_name(0) if self.use_cuda else "CPU"
        )
        self.stats["models"] = {
            "object_detector": str(object_path),
            "plate_detector": str(plate_path) if self.cfg.detect_plates else None,
            "character_reader": (
                str(character_path) if self.cfg.detect_plates else None
            ),
        }
        self.log("All required models loaded successfully.")

    def _load_zones(self) -> None:
        """Load saved camera red zones for door / home entry detection."""
        self.zone_config = None
        self.zone_tracker = None
        if not self.cfg.detect_zones:
            return

        path = Path(self.cfg.zones_path)
        cfg = load_zone_config(path)
        if cfg is None or not cfg.zones:
            self.log(
                "No red zones configured. Paint zones in the Settings tab "
                "to detect home-door entries."
            )
            return

        dwell = float(self.cfg.zone_dwell_seconds or cfg.dwell_seconds)
        if cfg.video_width and self.video_width and cfg.video_width != self.video_width:
            self.log(
                f"WARNING: Zone config resolution {cfg.video_width}x{cfg.video_height} "
                f"differs from video {self.video_width}x{self.video_height}. "
                "Re-paint zones on this camera frame for best accuracy."
            )

        self.zone_config = cfg
        self.zone_tracker = ZoneDwellTracker(
            zones=cfg.zones,
            dwell_seconds=dwell,
            sample_fps=self.cfg.sample_fps,
            min_height_px=40,
        )
        # Copy painted reference into this run's output for audit
        try:
            from app.zones import ZONES_DIR
            import shutil as _shutil

            painted = ZONES_DIR / (cfg.reference_image or "zones_painted.jpg")
            if painted.exists() and self.output_dir is not None:
                _shutil.copy2(painted, self.output_dir / "zones" / painted.name)
            save_src = path if path.exists() else None
            if save_src is not None:
                _shutil.copy2(save_src, self.output_dir / "zones" / "camera_zones.json")
        except Exception:
            pass

        names = ", ".join(z.name for z in cfg.zones)
        self.log(
            f"Loaded {len(cfg.zones)} red zone(s): {names} "
            f"(dwell ≥ {dwell:g}s using foot-point membership)"
        )

    # ------------------------------------------------------------------
    # CSV / events
    # ------------------------------------------------------------------

    def write_detection(
        self,
        video_seconds: float,
        object_type: str,
        confidence: float,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        track_id="",
        plate_text: str = "",
        notes: str = "",
    ) -> None:
        row = {
            "video_time_seconds": round(float(video_seconds), 3),
            "wallclock_source_time": self.get_wallclock_time(video_seconds),
            "track_id": track_id,
            "object_type": object_type,
            "confidence": round(float(confidence), 4),
            "x1": int(x1),
            "y1": int(y1),
            "x2": int(x2),
            "y2": int(y2),
            "plate_text": plate_text,
            "notes": notes,
        }
        self.csv_writer.writerow(row)
        self.csv_file.flush()
        self.detections.append(row)

    def record_event(self, event: dict) -> None:
        self._events.append(event)
        self.stats["event_count"] = len(self._events)

    # ------------------------------------------------------------------
    # Image helpers
    # ------------------------------------------------------------------

    @staticmethod
    def safe_crop(frame: np.ndarray, box) -> Optional[np.ndarray]:
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in box]
        x1 = max(0, min(width - 1, x1))
        x2 = max(0, min(width, x2))
        y1 = max(0, min(height - 1, y1))
        y2 = max(0, min(height, y2))
        if x2 <= x1 or y2 <= y1:
            return None
        return frame[y1:y2, x1:x2].copy()

    @staticmethod
    def save_image(path: Path, image: np.ndarray) -> bool:
        if image is None or image.size == 0:
            return False
        return bool(
            cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        )

    def _maybe_clear_cuda(self) -> None:
        if (
            self.use_cuda
            and self.cfg.cuda_cache_interval > 0
            and self.processed_frames % self.cfg.cuda_cache_interval == 0
        ):
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Object detection / tracking
    # ------------------------------------------------------------------

    def _parse_track_results(
        self, results, names, object_type: str, id_offset: int = 0
    ):
        if not results:
            return []
        result = results[0]
        if result.boxes is None:
            return []

        boxes = result.boxes
        coordinates = boxes.xyxy.cpu().numpy()
        confidences = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy().astype(int)
        if boxes.id is not None:
            track_ids = boxes.id.cpu().numpy().astype(int)
        else:
            track_ids = [None] * len(coordinates)

        detections = []
        for box, confidence, cls, track_id in zip(
            coordinates, confidences, classes, track_ids
        ):
            label = names[int(cls)]
            if object_type == "person" and label != "person":
                continue
            if object_type == "vehicle" and label not in VEHICLE_LABELS:
                continue
            tid = None
            if track_id is not None:
                tid = int(track_id) + id_offset
            detections.append(
                {
                    "box": box.astype(int),
                    "confidence": float(confidence),
                    "class": label,
                    "object_type": object_type,
                    "track_id": tid,
                }
            )
        return detections

    def detect_objects(self, frame: np.ndarray) -> list[dict]:
        """Track people and vehicles on separate model/tracker instances.

        A shared YOLO+ByteTrack pass lets large car boxes swallow person tracks
        when someone walks in front of a vehicle. Separate streams keep both.
        """
        person_results = self.person_model.track(
            source=frame,
            persist=True,
            tracker="bytetrack.yaml",
            imgsz=self.cfg.imgsz,
            conf=max(0.20, self.cfg.confidence - 0.05),
            device=self.device,
            half=self.use_cuda,
            verbose=False,
            classes=PERSON_CLASS,
            agnostic_nms=False,
        )
        vehicle_results = self.vehicle_model.track(
            source=frame,
            persist=True,
            tracker="bytetrack.yaml",
            imgsz=self.cfg.imgsz,
            conf=self.cfg.confidence,
            device=self.device,
            half=self.use_cuda,
            verbose=False,
            classes=VEHICLE_CLASSES,
            agnostic_nms=False,
        )

        people = self._parse_track_results(
            person_results, self.person_model.names, "person", id_offset=0
        )
        vehicles = self._parse_track_results(
            vehicle_results,
            self.vehicle_model.names,
            "vehicle",
            id_offset=self._vehicle_id_offset,
        )
        return people + vehicles

    # ------------------------------------------------------------------
    # Faces — only inside approaching person boxes
    # ------------------------------------------------------------------

    def _person_is_approaching(self, track_id: Optional[int], height: float) -> bool:
        """True when person bbox is growing (walking toward camera) or first seen large."""
        if track_id is None:
            return height >= self.cfg.face_min_person_height

        prev = self._person_heights.get(track_id)
        self._person_heights[track_id] = height
        if prev is None:
            return height >= self.cfg.face_min_person_height

        # Growing or roughly stable while already large enough → likely facing camera
        growing = height >= prev * self.cfg.face_approach_ratio
        stable_large = (
            height >= self.cfg.face_min_person_height
            and height >= prev * 0.98
        )
        shrinking = height < prev * 0.95
        if shrinking:
            return False
        return growing or stable_large

    def detect_faces_on_people(
        self, frame: np.ndarray, people: list[dict], video_seconds: float
    ) -> list:
        """Search for faces only inside person boxes when approaching the camera."""
        if self.face_detector is None or not people:
            return []

        output = []
        for person in people:
            track_id = person.get("track_id")
            box = person["box"]
            x1, y1, x2, y2 = [int(v) for v in box]
            person_h = max(0, y2 - y1)
            person_w = max(0, x2 - x1)

            if person_h < self.cfg.face_min_person_height:
                continue
            if track_id is not None:
                saved = self._faces_saved_per_track.get(track_id, 0)
                if saved >= self.cfg.face_max_per_track:
                    continue
            if not self._person_is_approaching(track_id, float(person_h)):
                continue

            # Head region: upper ~45% of the person box (avoids torso / background)
            head_y2 = y1 + max(1, int(person_h * 0.45))
            head_x1 = x1 + int(person_w * 0.1)
            head_x2 = x2 - int(person_w * 0.1)
            head = self.safe_crop(frame, [head_x1, y1, head_x2, head_y2])
            if head is None or head.size == 0:
                continue

            gray = cv2.cvtColor(head, cv2.COLOR_BGR2GRAY)
            min_side = max(24, int(min(head.shape[0], head.shape[1]) * 0.18))
            faces = self.face_detector.detectMultiScale(
                gray,
                scaleFactor=1.08,
                minNeighbors=6,
                minSize=(min_side, min_side),
                flags=cv2.CASCADE_SCALE_IMAGE,
            )
            if len(faces) == 0:
                continue

            # Keep the largest face inside this person head crop
            fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
            # Reject absurdly large "faces" that are really building texture
            if fw * fh > 0.85 * head.shape[0] * head.shape[1]:
                continue

            abs_x1 = head_x1 + int(fx)
            abs_y1 = y1 + int(fy)
            abs_x2 = abs_x1 + int(fw)
            abs_y2 = abs_y1 + int(fh)
            face_box = [abs_x1, abs_y1, abs_x2, abs_y2]
            crop = self.safe_crop(frame, face_box)
            if crop is None:
                continue

            tid_tag = track_id if track_id is not None else "unk"
            filename = (
                f"face_t{tid_tag}_{self.processed_frames:07d}.jpg"
            )
            self.save_image(self.output_dir / "faces" / filename, crop)
            output.append(face_box)
            self.stats["face_count"] += 1
            if track_id is not None:
                self._faces_saved_per_track[track_id] = (
                    self._faces_saved_per_track.get(track_id, 0) + 1
                )

            self.write_detection(
                video_seconds,
                "face",
                float(person["confidence"]),
                abs_x1,
                abs_y1,
                abs_x2,
                abs_y2,
                track_id=track_id if track_id is not None else "",
                notes=f"Face inside person box; Image: {filename}",
            )
            self.record_event(
                {
                    "type": "face",
                    "track_id": track_id,
                    "video_time_seconds": round(float(video_seconds), 3),
                    "wallclock_source_time": self.get_wallclock_time(video_seconds),
                    "image": filename,
                }
            )
        return output

    # ------------------------------------------------------------------
    # Iranian plate OCR
    # ------------------------------------------------------------------

    def read_plate_characters(self, plate_crop: np.ndarray):
        if plate_crop is None or plate_crop.size == 0:
            return [], ""

        results = self.character_model.predict(
            source=plate_crop,
            imgsz=self.cfg.character_imgsz,
            conf=self.cfg.character_confidence,
            device=self.device,
            half=self.use_cuda,
            verbose=False,
            max_det=40,
        )
        if not results:
            return [], ""

        result = results[0]
        if result.boxes is None:
            return [], ""

        boxes = result.boxes
        coordinates = boxes.xyxy.cpu().numpy()
        confidences = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy().astype(int)
        names = self.character_model.names

        characters = []
        for box, confidence, cls in zip(coordinates, confidences, classes):
            label = str(names[int(cls)])
            x1, y1, x2, y2 = [int(v) for v in box]
            characters.append(
                {
                    "label": label,
                    "confidence": float(confidence),
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "center_x": (x1 + x2) / 2,
                    "center_y": (y1 + y2) / 2,
                }
            )

        characters.sort(key=lambda item: item["center_x"])
        plate_text = "".join(item["label"] for item in characters)
        return characters, plate_text

    def detect_plates(self, frame: np.ndarray, video_seconds: float) -> list[dict]:
        if self.plate_model is None:
            return []

        results = self.plate_model.predict(
            source=frame,
            imgsz=self.cfg.plate_imgsz,
            conf=self.cfg.plate_confidence,
            device=self.device,
            half=self.use_cuda,
            verbose=False,
            max_det=30,
        )
        if not results:
            return []

        result = results[0]
        if result.boxes is None:
            return []

        coordinates = result.boxes.xyxy.cpu().numpy()
        confidences = result.boxes.conf.cpu().numpy()
        output = []

        for index, (box, confidence) in enumerate(zip(coordinates, confidences)):
            x1, y1, x2, y2 = [int(v) for v in box]
            plate_crop = self.safe_crop(frame, [x1, y1, x2, y2])
            if plate_crop is None:
                continue
            if plate_crop.shape[0] < 8 or plate_crop.shape[1] < 20:
                continue

            characters, plate_text = self.read_plate_characters(plate_crop)
            stem = f"plate_{self.processed_frames:07d}_{index:02d}"
            filename = f"{stem}.jpg"
            crop_path = self.output_dir / "license_plates" / "crops" / filename
            self.save_image(crop_path, plate_crop)
            # Also keep a flat copy for quick browsing
            self.save_image(self.output_dir / "license_plates" / filename, plate_crop)

            annotated_crop = plate_crop.copy()
            for character in characters:
                cx1, cy1 = character["x1"], character["y1"]
                cx2, cy2 = character["x2"], character["y2"]
                cv2.rectangle(annotated_crop, (cx1, cy1), (cx2, cy2), (0, 255, 0), 1)
                cv2.putText(
                    annotated_crop,
                    character["label"],
                    (cx1, max(12, cy1 - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (0, 255, 0),
                    1,
                )

            annotated_name = f"{stem}_characters.jpg"
            self.save_image(
                self.output_dir / "license_plates" / "chars" / annotated_name,
                annotated_crop,
            )
            self.save_image(
                self.output_dir / "license_plates" / annotated_name,
                annotated_crop,
            )

            # Plain-text OCR result for later naming / re-identification
            text_name = f"{stem}.txt"
            text_path = self.output_dir / "license_plates" / "texts" / text_name
            with open(text_path, "w", encoding="utf-8") as fh:
                fh.write(plate_text + "\n")
                for c in characters:
                    fh.write(
                        f"{c['label']}\t{c['confidence']:.4f}\t"
                        f"{c['x1']},{c['y1']},{c['x2']},{c['y2']}\n"
                    )

            if plate_text:
                self._unique_plate_texts.add(plate_text)

            # Simple vehicle color cue near the plate (for later re-ID)
            color_hint = self._estimate_nearby_color(frame, [x1, y1, x2, y2])

            output.append(
                {
                    "box": [x1, y1, x2, y2],
                    "confidence": float(confidence),
                    "plate_text": plate_text,
                    "characters": characters,
                    "filename": filename,
                    "color_hint": color_hint,
                }
            )
            self.stats["plate_count"] += 1

            plate_record = {
                "video_time_seconds": round(float(video_seconds), 3),
                "wallclock_source_time": self.get_wallclock_time(video_seconds),
                "plate_text_raw": plate_text,
                "plate_confidence": float(confidence),
                "characters": characters,
                "image": filename,
                "text_file": text_name,
                "color_hint": color_hint,
            }
            self.stats["plate_results"].append(plate_record)

            character_details = ";".join(
                f"{c['label']}:{c['confidence']:.2f}" for c in characters
            )
            self.write_detection(
                video_seconds,
                "license_plate",
                confidence,
                x1,
                y1,
                x2,
                y2,
                plate_text=plate_text,
                notes=(
                    f"Raw model labels: {character_details}; "
                    f"Image: {filename}; Color: {color_hint}"
                ),
            )
            self.record_event(
                {
                    "type": "license_plate",
                    "video_time_seconds": round(float(video_seconds), 3),
                    "wallclock_source_time": self.get_wallclock_time(video_seconds),
                    "plate_text": plate_text,
                    "confidence": float(confidence),
                    "image": filename,
                    "color_hint": color_hint,
                }
            )

        return output

    @staticmethod
    def _estimate_nearby_color(frame: np.ndarray, plate_box) -> str:
        """Rough dominant color above the plate — useful later for car re-ID."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in plate_box]
        pw = max(1, x2 - x1)
        ph = max(1, y2 - y1)
        cx1 = max(0, x1 - pw // 2)
        cx2 = min(w, x2 + pw // 2)
        cy2 = max(0, y1 - 2)
        cy1 = max(0, cy2 - max(20, ph * 3))
        region = frame[cy1:cy2, cx1:cx2]
        if region.size == 0:
            return "unknown"
        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
        # Ignore very dark / very bright pixels
        mask = (hsv[:, :, 2] > 40) & (hsv[:, :, 2] < 230)
        if not np.any(mask):
            return "unknown"
        hue = float(np.median(hsv[:, :, 0][mask]))
        sat = float(np.median(hsv[:, :, 1][mask]))
        val = float(np.median(hsv[:, :, 2][mask]))
        if sat < 35:
            if val < 80:
                return "black"
            if val > 180:
                return "white"
            return "gray"
        if hue < 10 or hue >= 170:
            return "red"
        if hue < 25:
            return "orange"
        if hue < 35:
            return "yellow"
        if hue < 85:
            return "green"
        if hue < 130:
            return "blue"
        return "purple"

    # ------------------------------------------------------------------
    # Annotation
    # ------------------------------------------------------------------

    def draw_box(self, image, box, label, color, scale_x, scale_y) -> None:
        x1, y1, x2, y2 = box
        x1 = int(x1 * scale_x)
        x2 = int(x2 * scale_x)
        y1 = int(y1 * scale_y)
        y2 = int(y2 * scale_y)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            image,
            str(label),
            (x1, max(20, y1 - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )

    def annotate_frame(self, frame, objects, faces, plates, video_seconds):
        height, width = frame.shape[:2]

        # Draw zones at full resolution first, then scale preview
        canvas = frame
        if self.zone_config and self.zone_config.zones:
            canvas = draw_zones_on_image(frame, self.zone_config.zones, alpha=0.25)

        preview = cv2.resize(
            canvas, (self.cfg.preview_width, self.cfg.preview_height)
        )
        scale_x = self.cfg.preview_width / width
        scale_y = self.cfg.preview_height / height

        for item in objects:
            box = item["box"]
            track_id = item["track_id"]
            if item["object_type"] == "person":
                color = (0, 200, 80)
                display_id = track_id
                label = (
                    f"Person ID:{display_id}"
                    if display_id is not None
                    else "Person"
                )
            else:
                color = (40, 140, 255)
                display_id = (
                    track_id - self._vehicle_id_offset
                    if track_id is not None
                    else None
                )
                label = (
                    f"{item['class']} ID:{display_id}"
                    if display_id is not None
                    else item["class"]
                )
            self.draw_box(preview, box, label, color, scale_x, scale_y)

        for box in faces:
            self.draw_box(preview, box, "Face", (200, 60, 200), scale_x, scale_y)

        for plate in plates:
            text = (
                f"Plate: {plate['plate_text']}"
                if plate["plate_text"]
                else "Plate"
            )
            self.draw_box(
                preview, plate["box"], text, (0, 220, 220), scale_x, scale_y
            )

        wall = self.get_wallclock_time(video_seconds)
        overlay = f"t={video_seconds:.1f}s | frame={self.processed_frames}"
        if wall:
            overlay += f" | {wall}"
        cv2.putText(
            preview,
            overlay,
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )
        return preview

    # ------------------------------------------------------------------
    # Frame processing
    # ------------------------------------------------------------------

    def process_frame(self, frame, video_seconds, writer=None):
        self.processed_frames += 1
        objects = self.detect_objects(frame)
        people = [o for o in objects if o["object_type"] == "person"]

        for item in objects:
            box = item["box"]
            x1, y1, x2, y2 = [int(v) for v in box]
            track_id = item["track_id"]

            if item["object_type"] == "person":
                if track_id is not None and track_id not in self.seen_people:
                    self.seen_people.add(track_id)
                    self.record_event(
                        {
                            "type": "person",
                            "track_id": track_id,
                            "video_time_seconds": round(float(video_seconds), 3),
                            "wallclock_source_time": self.get_wallclock_time(
                                video_seconds
                            ),
                            "class": "person",
                            "confidence": item["confidence"],
                        }
                    )
                elif track_id is not None:
                    self.seen_people.add(track_id)

                # Door / home red-zone dwell tracking
                if self.zone_tracker is not None:
                    zone_events = self.zone_tracker.update(
                        track_id,
                        box,
                        video_seconds,
                        wallclock=self.get_wallclock_time(video_seconds),
                    )
                    for event in zone_events:
                        self.record_event(event)
                        self.write_detection(
                            video_seconds,
                            event["type"],
                            item["confidence"],
                            x1,
                            y1,
                            x2,
                            y2,
                            track_id=track_id if track_id is not None else "",
                            notes=f"{event['zone']} dwell={event.get('dwell_seconds', '')}s",
                        )
                        if event["type"] == "zone_enter":
                            self.log(
                                f"Person ID {track_id} entered {event['zone']} "
                                f"at t={video_seconds:.1f}s"
                            )
            else:
                is_new = track_id is not None and track_id not in self.seen_vehicles
                if track_id is not None:
                    self.seen_vehicles.add(track_id)

                crop = self.safe_crop(frame, box)
                vehicle_name = None
                if crop is not None and (
                    is_new or self.processed_frames % 10 == 0
                ):
                    vid = (
                        track_id - self._vehicle_id_offset
                        if track_id is not None
                        else "unknown"
                    )
                    vehicle_name = (
                        f"vehicle_{self.processed_frames:07d}_{vid}.jpg"
                    )
                    self.save_image(
                        self.output_dir / "vehicles" / vehicle_name, crop
                    )

                if is_new:
                    self.record_event(
                        {
                            "type": "vehicle",
                            "track_id": track_id,
                            "video_time_seconds": round(float(video_seconds), 3),
                            "wallclock_source_time": self.get_wallclock_time(
                                video_seconds
                            ),
                            "class": item["class"],
                            "confidence": item["confidence"],
                            "image": vehicle_name,
                        }
                    )

            self.stats["object_counts"][item["class"]] = (
                self.stats["object_counts"].get(item["class"], 0) + 1
            )
            self.write_detection(
                video_seconds,
                item["object_type"],
                item["confidence"],
                x1,
                y1,
                x2,
                y2,
                track_id=track_id if track_id is not None else "",
                notes=item["class"],
            )

        faces = []
        if self.cfg.detect_faces:
            faces = self.detect_faces_on_people(frame, people, video_seconds)

        plates = []
        if self.cfg.detect_plates:
            plates = self.detect_plates(frame, video_seconds)

        if writer is not None:
            annotated = self.annotate_frame(
                frame, objects, faces, plates, video_seconds
            )
            writer.write(annotated)

        self._maybe_clear_cuda()
        return objects, faces, plates

    # ------------------------------------------------------------------
    # Sequential FFmpeg decoding (source never modified)
    # ------------------------------------------------------------------

    def _build_ffmpeg_command(self, sample_fps: float) -> list[str]:
        ffmpeg = self.executable_path("ffmpeg")
        # Prefer software decode for reliability on mixed HEVC streams;
        # CUDA decode can be flaky with some Hikvision bitstreams.
        return [
            ffmpeg,
            "-hide_banner",
            "-loglevel", "error",
            "-nostdin",
            "-i", str(self.cfg.video_path),
            "-map", "0:v:0",
            "-an",
            "-vf", f"fps={sample_fps}",
            "-vsync", "0",
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "pipe:1",
        ]

    def process_video(self) -> None:
        sample_fps = max(0.1, float(self.cfg.sample_fps))
        width = self.video_width
        height = self.video_height
        frame_size = width * height * 3

        command = self._build_ffmpeg_command(sample_fps)
        self.log("Decoding via FFmpeg pipe. Source recording is never modified.")
        self.log(f"Sampling rate: {sample_fps:g} FPS")

        expected_frames = max(1, int(self.video_duration * sample_fps) + 1)
        writer = None

        if self.cfg.save_annotated:
            output_video = self.output_dir / "annotated_summary.mp4"
            writer = cv2.VideoWriter(
                str(output_video),
                cv2.VideoWriter_fourcc(*"mp4v"),
                sample_fps,
                (self.cfg.preview_width, self.cfg.preview_height),
            )
            if not writer.isOpened():
                writer.release()
                writer = None
                raise RuntimeError("Could not create annotated_summary.mp4")

        stderr_file = tempfile.TemporaryFile()
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=stderr_file,
            bufsize=frame_size * 2,
        )

        frame_index = 0
        try:
            while True:
                if self.should_stop():
                    self.log("Stop requested. Finishing current frame.")
                    break

                raw_frame = process.stdout.read(frame_size)
                if len(raw_frame) == 0:
                    break
                if len(raw_frame) != frame_size:
                    self.log("WARNING: Incomplete final frame received.")
                    break

                frame = np.frombuffer(raw_frame, dtype=np.uint8).reshape(
                    (height, width, 3)
                )
                video_seconds = frame_index / sample_fps
                self.process_frame(frame, video_seconds, writer)
                frame_index += 1

                if self.processed_frames % 5 == 0 or frame_index == 1:
                    percent = int(
                        min(99, frame_index / expected_frames * 100)
                    )
                    self.progress(
                        percent,
                        f"Processed {frame_index} sampled frames",
                    )
                    self.emit_stats()
                    if frame_index == 1 or frame_index % 10 == 0:
                        self.log(f"Processed frame {frame_index}")

        finally:
            if process.stdout:
                process.stdout.close()
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            if writer is not None:
                writer.release()

        return_code = process.returncode
        stderr_file.seek(0)
        ffmpeg_error = stderr_file.read().decode(
            "utf-8", errors="replace"
        ).strip()
        stderr_file.close()

        if return_code not in (0, None) and not self.should_stop():
            raise RuntimeError(
                "FFmpeg decoding failed:\n" + ffmpeg_error[-3000:]
            )

        self.log(f"Decoded and processed {self.processed_frames} frames.")

    # ------------------------------------------------------------------
    # Reports
    # ------------------------------------------------------------------

    def save_statistics(self) -> None:
        self.stats["source_video"] = str(self.cfg.video_path)
        self.stats["video_duration_seconds"] = self.video_duration
        self.stats["sample_fps"] = self.cfg.sample_fps
        self.stats["processed_frames"] = self.processed_frames
        self.stats["people_tracks"] = sorted(self.seen_people)
        self.stats["vehicle_tracks"] = sorted(self.seen_vehicles)
        self.stats["unique_people_count"] = len(self.seen_people)
        self.stats["unique_vehicle_count"] = len(self.seen_vehicles)
        self.stats["unique_plates"] = sorted(self._unique_plate_texts)
        self.stats["event_count"] = len(self._events)
        if self.zone_tracker is not None:
            self.stats["zone_stats"] = self.zone_tracker.summary()
            self.stats["zone_entries"] = sum(
                v.get("entries", 0) for v in self.stats["zone_stats"].values()
            )
        self.stats["started_at"] = self.start_time
        self.stats["completed_at"] = datetime.now().isoformat(timespec="seconds")
        if self.source_datetime is not None:
            self.stats["source_recording_time"] = (
                self.source_datetime.isoformat(timespec="seconds")
            )

        statistics_path = self.output_dir / "statistics.json"
        with open(statistics_path, "w", encoding="utf-8") as file:
            json.dump(self.stats, file, ensure_ascii=False, indent=4)

        events_path = self.output_dir / "events" / "events.json"
        with open(events_path, "w", encoding="utf-8") as file:
            json.dump(self._events, file, ensure_ascii=False, indent=2)

        if self.zone_tracker is not None:
            zones_report = {
                "dwell_seconds": self.zone_tracker.dwell_seconds,
                "summary": self.zone_tracker.summary(),
                "enter_events": self.zone_tracker.enter_events,
                "exit_events": self.zone_tracker.exit_events,
            }
            with open(
                self.output_dir / "zones" / "zone_events.json",
                "w",
                encoding="utf-8",
            ) as file:
                json.dump(zones_report, file, ensure_ascii=False, indent=2)

        report_path = self.output_dir / "report.json"
        with open(report_path, "w", encoding="utf-8") as file:
            json.dump(
                {
                    "statistics": self.stats,
                    "detection_count": len(self.detections),
                    "events": self._events,
                    "output_dir": str(self.output_dir),
                },
                file,
                ensure_ascii=False,
                indent=2,
            )

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------

    def run(self) -> Path:
        self.start_time = datetime.now().isoformat(timespec="seconds")
        self.stats["status"] = "running"

        self.log("=" * 55)
        self.log("AI OUTDOOR SECURITY VIDEO ANALYZER")
        self.log("=" * 55)

        try:
            self.prepare_output()
            self.source_datetime = self.get_source_datetime()
            if self.source_datetime:
                self.log(
                    f"Source recording time: "
                    f"{self.source_datetime.strftime('%Y-%m-%d %H:%M:%S')}"
                )
            else:
                self.log(
                    "WARNING: Could not parse recording timestamp from filename."
                )

            self.probe_video()
            self.load_models()
            self._load_zones()
            self.log(f"Output directory: {self.output_dir}")
            self.progress(0, "Starting video analysis")
            self.emit_stats()

            self.process_video()

            if self.should_stop():
                self.stats["status"] = "stopped"
                self.log("Analysis stopped by user.")
            else:
                self.stats["status"] = "completed"
                self.log("Analysis completed successfully.")

            self.save_statistics()
            self.emit_stats()
            self.progress(100, "Analysis finished")
            self.log(f"Results saved in: {self.output_dir}")
            return self.output_dir

        except Exception as error:
            self.stats["status"] = "error"
            self.log(f"ERROR: {error}")
            try:
                if self.output_dir is not None:
                    self.save_statistics()
            except Exception:
                pass
            raise

        finally:
            if self.csv_file is not None:
                try:
                    self.csv_file.flush()
                    self.csv_file.close()
                except Exception:
                    pass
            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            self.log("Analyzer finished.")
