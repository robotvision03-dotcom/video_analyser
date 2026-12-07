#!/usr/bin/env python3
"""Local event log for NVR status (power loss, recording, motion, etc.)."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

USB_DIR = Path("/mnt/nvr/system")
LOCAL_DIR = Path("/opt/nvr/system")
TEHRAN = ZoneInfo("Asia/Tehran")


def _writable_dir(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def _base_dir() -> Path:
    # Prefer USB, but fall back if FAT remounted read-only.
    if Path("/mnt/nvr").exists():
        if _writable_dir(USB_DIR):
            return USB_DIR
    if _writable_dir(LOCAL_DIR):
        return LOCAL_DIR
    # Last resort: /tmp (lost on reboot, but keeps services alive)
    tmp = Path("/tmp/nvr-system")
    tmp.mkdir(parents=True, exist_ok=True)
    return tmp


def events_path() -> Path:
    return _base_dir() / "events.json"


def heartbeat_path() -> Path:
    return _base_dir() / "heartbeat.json"


def now_ts() -> float:
    return time.time()


def fmt_local(ts: float) -> str:
    return datetime.fromtimestamp(ts, TEHRAN).strftime("%Y-%m-%d %H:%M:%S")


def boot_time() -> float:
    try:
        uptime = float(Path("/proc/uptime").read_text(encoding="utf-8").split()[0])
        return now_ts() - uptime
    except Exception:
        return now_ts()


def load_events(limit: int = 200) -> list[dict]:
    # Merge USB + local if both exist
    merged: list[dict] = []
    seen = set()
    for path in (USB_DIR / "events.json", LOCAL_DIR / "events.json", events_path()):
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, list):
            continue
        for item in data:
            key = item.get("id") or json.dumps(item, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            merged.append(item)
    merged.sort(key=lambda e: float(e.get("start_ts") or e.get("created_ts") or 0))
    return merged[-limit:]


def _save_events(events: list[dict]) -> None:
    path = events_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    trimmed = events[-500:]
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(trimmed, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def add_event(
    event_type: str,
    message: str,
    *,
    start_ts: Optional[float] = None,
    end_ts: Optional[float] = None,
    extra: Optional[dict] = None,
) -> dict:
    start = float(start_ts if start_ts is not None else now_ts())
    end = float(end_ts if end_ts is not None else start)
    event = {
        "id": f"{int(start * 1000)}_{event_type}",
        "type": event_type,
        "message": message,
        "start_ts": start,
        "end_ts": end,
        "start_local": fmt_local(start),
        "end_local": fmt_local(end),
        "duration_seconds": max(0, int(end - start)),
        "created_ts": now_ts(),
        "created_local": fmt_local(now_ts()),
    }
    if extra:
        event["extra"] = extra

    events = load_events(limit=1000)
    for prev in reversed(events[-10:]):
        if (
            prev.get("type") == event_type
            and abs(float(prev.get("start_ts", 0)) - start) < 60
            and abs(float(prev.get("end_ts", 0)) - end) < 60
        ):
            return prev
    events.append(event)
    try:
        _save_events(events)
    except OSError as exc:
        # Never crash recorder/dashboard because storage went read-only.
        print(f"events write failed: {exc}")
    return event


def write_heartbeat(source: str = "recorder") -> None:
    payload = {
        "timestamp": now_ts(),
        "local": fmt_local(now_ts()),
        "source": source,
    }
    try:
        path = heartbeat_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, path)
    except OSError as exc:
        print(f"heartbeat write failed: {exc}")


def read_heartbeat() -> Optional[dict]:
    for path in (USB_DIR / "heartbeat.json", LOCAL_DIR / "heartbeat.json", heartbeat_path()):
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "timestamp" in data:
                return data
        except Exception:
            continue
    return None


def check_power_loss_on_startup(
    *,
    source: str = "recorder",
    min_gap_seconds: float = 90.0,
) -> Optional[dict]:
    """If last heartbeat is older than boot/startup gap, log a POWER_OFF event."""
    try:
        hb = read_heartbeat()
        started = now_ts()
        boot = boot_time()

        if hb is None:
            # First run / no history — do not spam events.
            write_heartbeat(source=source)
            return None

        last = float(hb.get("timestamp", 0))
        gap = boot - last
        if gap >= min_gap_seconds:
            event = add_event(
                "POWER_OFF",
                (
                    f"Raspberry Pi was offline from {fmt_local(last)} "
                    f"to {fmt_local(boot)} "
                    f"({_human_duration(gap)})."
                ),
                start_ts=last,
                end_ts=boot,
                extra={
                    "detected_by": source,
                    "boot_local": fmt_local(boot),
                    "gap_seconds": int(gap),
                },
            )
            add_event(
                "POWER_ON",
                f"Raspberry Pi powered on at {fmt_local(boot)}.",
                start_ts=boot,
                end_ts=started,
                extra={"detected_by": source},
            )
            write_heartbeat(source=source)
            return event

        write_heartbeat(source=source)
        return None
    except Exception as exc:
        print(f"power-loss check failed: {exc}")
        return None


def _human_duration(seconds: float) -> str:
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m}m"
    if m:
        return f"{m}m {s}s"
    return f"{s}s"


IMPORTANT_EVENT_TYPES = {"POWER_OFF", "POWER_ON"}


def summarize_events(limit: int = 50) -> list[dict]:
    """Newest-first important events only (power cut / restore)."""
    events = [
        e
        for e in load_events(limit=500)
        if e.get("type") in IMPORTANT_EVENT_TYPES
    ]
    return list(reversed(events[-limit:]))
