"""Aggregate analysis results into dashboard-ready statistics."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

from app.config import DATA_DIR


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class DashboardData:
    run_name: str = ""
    run_path: str = ""
    source_video: str = ""
    source_recording_time: str = ""
    status: str = ""
    device: str = ""

    # Totals
    unique_people: int = 0
    unique_vehicles: int = 0
    face_count: int = 0
    plate_detections: int = 0
    unique_plates: int = 0
    zone_entries: int = 0
    event_count: int = 0
    processed_frames: int = 0
    duration_seconds: float = 0.0

    # Charts
    object_counts: dict[str, int] = field(default_factory=dict)
    top_plates: list[tuple[str, int]] = field(default_factory=list)
    top_vehicle_tracks: list[tuple[str, int]] = field(default_factory=list)
    top_person_tracks: list[tuple[str, int]] = field(default_factory=list)
    plate_colors: dict[str, int] = field(default_factory=dict)
    zone_stats: dict[str, dict] = field(default_factory=dict)

    # Trends: list of (label, people, vehicles, plates, faces)
    timeline_labels: list[str] = field(default_factory=list)
    timeline_people: list[int] = field(default_factory=list)
    timeline_vehicles: list[int] = field(default_factory=list)
    timeline_plates: list[int] = field(default_factory=list)
    timeline_faces: list[int] = field(default_factory=list)

    face_images: list[str] = field(default_factory=list)
    plate_images: list[str] = field(default_factory=list)
    vehicle_images: list[str] = field(default_factory=list)


@dataclass
class MultiRunTrend:
    """Cross-run trend for comparing multiple analysis folders."""

    labels: list[str] = field(default_factory=list)
    people: list[int] = field(default_factory=list)
    vehicles: list[int] = field(default_factory=list)
    faces: list[int] = field(default_factory=list)
    plates: list[int] = field(default_factory=list)
    unique_plates: list[int] = field(default_factory=list)
    zone_entries: list[int] = field(default_factory=list)
    top_plates_overall: list[tuple[str, int]] = field(default_factory=list)


def list_runs(data_root: Path | None = None) -> list[Path]:
    root = Path(data_root) if data_root else DATA_DIR
    if not root.exists():
        return []
    runs = [
        p
        for p in root.iterdir()
        if p.is_dir() and not p.name.startswith("_") and (p / "detections.csv").exists()
    ]
    return sorted(runs, key=lambda p: p.stat().st_mtime, reverse=True)


def _safe_int(value, default=0) -> int:
    try:
        if value is None or value == "":
            return default
        return int(float(value))
    except Exception:
        return default


def _parse_color_from_notes(notes: str) -> str:
    if not notes:
        return "unknown"
    marker = "Color: "
    idx = notes.find(marker)
    if idx < 0:
        return "unknown"
    return notes[idx + len(marker) :].strip().split(";")[0].strip() or "unknown"


def _bucket_time(seconds: float, bucket: float) -> float:
    if bucket <= 0:
        return seconds
    return (int(seconds / bucket)) * bucket


def load_run_dashboard(run_dir: Path | str) -> DashboardData:
    run_dir = Path(run_dir)
    data = DashboardData(run_name=run_dir.name, run_path=str(run_dir))

    stats_path = run_dir / "statistics.json"
    stats: dict = {}
    if stats_path.exists():
        try:
            stats = json.loads(stats_path.read_text(encoding="utf-8"))
        except Exception:
            stats = {}

    data.source_video = str(stats.get("source_video", ""))
    data.source_recording_time = str(stats.get("source_recording_time", ""))
    data.status = str(stats.get("status", ""))
    data.device = str(stats.get("device", ""))
    data.unique_people = int(stats.get("unique_people_count") or 0)
    data.unique_vehicles = int(stats.get("unique_vehicle_count") or 0)
    data.face_count = int(stats.get("face_count") or 0)
    data.plate_detections = int(stats.get("plate_count") or 0)
    unique_plates = stats.get("unique_plates") or []
    if isinstance(unique_plates, list):
        data.unique_plates = len(unique_plates)
    else:
        data.unique_plates = int(unique_plates or 0)
    data.zone_entries = int(stats.get("zone_entries") or 0)
    data.event_count = int(stats.get("event_count") or 0)
    data.processed_frames = int(stats.get("processed_frames") or 0)
    data.duration_seconds = float(stats.get("video_duration_seconds") or 0)
    data.object_counts = dict(stats.get("object_counts") or {})
    data.zone_stats = dict(stats.get("zone_stats") or {})

    # Image galleries
    faces_dir = run_dir / "faces"
    if faces_dir.exists():
        data.face_images = sorted(
            str(p) for p in faces_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS
        )
        if not data.face_count:
            data.face_count = len(data.face_images)

    vehicles_dir = run_dir / "vehicles"
    if vehicles_dir.exists():
        data.vehicle_images = sorted(
            str(p) for p in vehicles_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS
        )

    plates_dir = run_dir / "license_plates"
    if plates_dir.exists():
        data.plate_images = sorted(
            str(p)
            for p in plates_dir.rglob("*")
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTS
            and "_characters" not in p.name
        )

    # CSV-driven charts / trends
    csv_path = run_dir / "detections.csv"
    plate_counter: Counter[str] = Counter()
    vehicle_track_counter: Counter[str] = Counter()
    person_track_counter: Counter[str] = Counter()
    color_counter: Counter[str] = Counter()
    object_counter: Counter[str] = Counter()

    # Timeline buckets keyed by wallclock or video seconds
    people_buckets: dict[float, set] = defaultdict(set)
    vehicle_buckets: dict[float, set] = defaultdict(set)
    plate_buckets: dict[float, int] = defaultdict(int)
    face_buckets: dict[float, int] = defaultdict(int)
    bucket_labels: dict[float, str] = {}

    duration = data.duration_seconds or 0.0
    bucket_size = 30.0 if duration >= 300 else (10.0 if duration >= 60 else 2.0)

    if csv_path.exists():
        with open(csv_path, "r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                obj = (row.get("object_type") or "").strip()
                notes = (row.get("notes") or "").strip()
                track = str(row.get("track_id") or "").strip()
                plate_text = (row.get("plate_text") or "").strip()
                t = float(row.get("video_time_seconds") or 0)
                wall = (row.get("wallclock_source_time") or "").strip()
                b = _bucket_time(t, bucket_size)
                if wall:
                    bucket_labels[b] = wall[11:16] if len(wall) >= 16 else wall
                else:
                    bucket_labels[b] = f"{b:.0f}s"

                if obj in {"person", "vehicle", "face", "license_plate"}:
                    key = notes if obj == "vehicle" and notes else obj
                    if obj == "vehicle" and notes:
                        object_counter[notes] += 1
                    elif obj == "person":
                        object_counter["person"] += 1
                    elif obj == "face":
                        object_counter["face"] += 1
                    elif obj == "license_plate":
                        object_counter["license_plate"] += 1

                if obj == "person" and track:
                    person_track_counter[f"Person {track}"] += 1
                    people_buckets[b].add(track)
                    if not data.unique_people:
                        pass
                elif obj == "vehicle" and track:
                    label = notes or "vehicle"
                    vehicle_track_counter[f"{label} #{track}"] += 1
                    vehicle_buckets[b].add(track)
                elif obj == "license_plate":
                    if plate_text:
                        plate_counter[plate_text] += 1
                    color_counter[_parse_color_from_notes(notes)] += 1
                    plate_buckets[b] += 1
                elif obj == "face":
                    face_buckets[b] += 1
                elif obj == "zone_enter":
                    data.zone_entries += 1

    if not data.object_counts and object_counter:
        data.object_counts = dict(object_counter)

    if plate_counter:
        data.top_plates = plate_counter.most_common(12)
        if not data.unique_plates:
            data.unique_plates = len(plate_counter)
        if not data.plate_detections:
            data.plate_detections = sum(plate_counter.values())

    if vehicle_track_counter:
        data.top_vehicle_tracks = vehicle_track_counter.most_common(10)
        if not data.unique_vehicles:
            data.unique_vehicles = len(vehicle_track_counter)

    if person_track_counter:
        data.top_person_tracks = person_track_counter.most_common(10)
        if not data.unique_people:
            data.unique_people = len(person_track_counter)

    data.plate_colors = dict(color_counter)

    all_buckets = sorted(
        set(people_buckets)
        | set(vehicle_buckets)
        | set(plate_buckets)
        | set(face_buckets)
    )
    for b in all_buckets:
        data.timeline_labels.append(bucket_labels.get(b, f"{b:.0f}s"))
        data.timeline_people.append(len(people_buckets.get(b, set())))
        data.timeline_vehicles.append(len(vehicle_buckets.get(b, set())))
        data.timeline_plates.append(int(plate_buckets.get(b, 0)))
        data.timeline_faces.append(int(face_buckets.get(b, 0)))

    # Zone events file fallback
    zone_events = run_dir / "zones" / "zone_events.json"
    if zone_events.exists() and not data.zone_stats:
        try:
            zdata = json.loads(zone_events.read_text(encoding="utf-8"))
            data.zone_stats = dict(zdata.get("summary") or {})
            if not data.zone_entries:
                data.zone_entries = sum(
                    int(v.get("entries", 0)) for v in data.zone_stats.values()
                )
        except Exception:
            pass

    return data


def load_multi_run_trend(
    runs: list[Path] | None = None, limit: int = 12
) -> MultiRunTrend:
    runs = runs if runs is not None else list_runs()
    runs = list(reversed(runs[:limit]))  # chronological
    trend = MultiRunTrend()
    overall_plates: Counter[str] = Counter()

    for run in runs:
        d = load_run_dashboard(run)
        # Short label from folder / recording time
        label = d.source_recording_time[:16] if d.source_recording_time else run.name[:19]
        trend.labels.append(label)
        trend.people.append(d.unique_people)
        trend.vehicles.append(d.unique_vehicles)
        trend.faces.append(d.face_count)
        trend.plates.append(d.plate_detections)
        trend.unique_plates.append(d.unique_plates)
        trend.zone_entries.append(d.zone_entries)
        for plate, count in d.top_plates:
            overall_plates[plate] += count

    trend.top_plates_overall = overall_plates.most_common(12)
    return trend
