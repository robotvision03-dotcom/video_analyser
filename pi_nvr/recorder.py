#!/usr/bin/env python3
"""Raspberry Pi NVR recorder with optional motion-triggered 4K capture."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import time
from pathlib import Path
from urllib.parse import quote, urlsplit, urlunsplit

import cv2

from events import (
    check_power_loss_on_startup,
    write_heartbeat,
)
from motion_detect import ZoneMotionDetector, load_zones

CONFIG = Path("/etc/nvr/camera.env")
RECORDINGS = Path("/mnt/nvr/recordings")
STATUS = Path("/tmp/nvr-camera-status.json")
FFMPEG_LOG = Path("/tmp/nvr-ffmpeg.log")
ZONES_PATH = Path("/opt/nvr/zones.json")
_last_heartbeat = 0.0


def set_status(state, message, **extra):
    data = {
        "status": state,
        "message": message,
        "timestamp": time.time(),
    }
    data.update(extra)
    try:
        temp = STATUS.with_suffix(".tmp")
        temp.write_text(json.dumps(data), encoding="utf-8")
        os.chmod(temp, 0o644)
        os.replace(temp, STATUS)
    except OSError:
        pass


def read_config():
    values = {}
    with CONFIG.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip()

    for key in ("CAMERA_USER", "CAMERA_PASSWORD", "CAMERA_RTSP"):
        if not values.get(key):
            raise ValueError(f"Missing configuration: {key}")
    return values


def build_rtsp_url(config, channel_path=None):
    parsed = urlsplit(config["CAMERA_RTSP"])
    if not parsed.hostname:
        raise ValueError("Invalid CAMERA_RTSP address")

    if channel_path:
        parsed = parsed._replace(path=channel_path)

    host = parsed.hostname
    if ":" in host:
        host = f"[{host}]"
    if parsed.port:
        host += f":{parsed.port}"

    username = quote(config["CAMERA_USER"], safe="")
    password = quote(config["CAMERA_PASSWORD"], safe="")

    return urlunsplit(
        (
            parsed.scheme,
            f"{username}:{password}@{host}",
            parsed.path,
            parsed.query,
            parsed.fragment,
        )
    )


def latest_recording():
    files = list(RECORDINGS.glob("*.mkv"))
    if not files:
        return None
    return max(files, key=lambda p: p.stat().st_mtime_ns)


def recording_signature():
    path = latest_recording()
    if path is None:
        return None
    try:
        return str(path), path.stat().st_size
    except OSError:
        return None


def stop_process(process):
    if process is None:
        return
    if process.poll() is None:
        process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def maybe_heartbeat(force: bool = False) -> None:
    global _last_heartbeat
    now = time.monotonic()
    if force or (now - _last_heartbeat) >= 15.0:
        write_heartbeat(source="recorder")
        _last_heartbeat = now


def start_ffmpeg_record(rtsp_url, segment_seconds, test_seconds=None):
    RECORDINGS.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "warning",
        "-nostdin",
        "-rtsp_transport", "tcp",
        "-timeout", "10000000",
        "-i", rtsp_url,
        "-map", "0:v:0",
        "-an",
        "-c:v", "copy",
    ]
    if test_seconds:
        command += ["-t", str(test_seconds)]
    command += [
        "-f", "segment",
        "-segment_time", str(segment_seconds),
        "-reset_timestamps", "1",
        "-strftime", "1",
        "-segment_format", "matroska",
        str(RECORDINGS / "%Y-%m-%d_%H-%M-%S.mkv"),
    ]
    log = FFMPEG_LOG.open("a")
    process = subprocess.Popen(
        command,
        stdout=subprocess.DEVNULL,
        stderr=log,
    )
    return process, log


def record_continuous(segment_seconds, test_seconds=None):
    """Original always-on recording path."""
    config = read_config()
    rtsp_url = build_rtsp_url(config)
    print("Connecting to camera. Credentials are hidden.")
    print(f"Recording folder: {RECORDINGS}")
    set_status("CONNECTING", "Connecting to camera...", mode="continuous")

    previous = recording_signature()
    last_progress = time.monotonic()
    recording_started = False
    process, log = start_ffmpeg_record(rtsp_url, segment_seconds, test_seconds)

    try:
        while process.poll() is None:
            time.sleep(2)
            current = recording_signature()
            now = time.monotonic()

            if current is not None and current != previous:
                previous = current
                last_progress = now
                if not recording_started:
                    recording_started = True
                    print("Camera stream received. Recording started.")
                    set_status(
                        "RECORDING",
                        "4K camera recording is active.",
                        mode="continuous",
                    )
                maybe_heartbeat()

            timeout = 20 if recording_started else 30
            if now - last_progress > timeout:
                print("No recording progress. Restarting FFmpeg.")
                set_status(
                    "DISCONNECTED",
                    "No video data received. Reconnecting...",
                    mode="continuous",
                )
                stop_process(process)
                break
    except KeyboardInterrupt:
        stop_process(process)
        raise
    finally:
        try:
            log.close()
        except Exception:
            pass

    return_code = process.wait()
    if not recording_started:
        set_status("DISCONNECTED", "Camera stream unavailable.", mode="continuous")
    else:
        set_status(
            "DISCONNECTED",
            "Recording stopped. Reconnecting...",
            mode="continuous",
        )
    return return_code


def open_substream(config):
    url = build_rtsp_url(config, channel_path="/Streaming/Channels/102")
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def motion_watch_loop(segment_seconds=900):
    """Watch substream zone; start/stop 4K main-stream recording on real motion."""
    config = read_config()
    main_url = build_rtsp_url(config)  # channel 101 / configured main
    detector = ZoneMotionDetector(load_zones(ZONES_PATH))
    zones = detector.zones
    stop_idle = float(zones.get("stop_idle_seconds", 8))

    print("Motion-triggered recorder started.")
    print("Watching substream zone; 4K main stream records only on object motion.")
    set_status(
        "WATCHING",
        "Waiting for motion inside the configured zone.",
        mode="motion",
        motion=False,
        reason="startup",
    )

    ffmpeg = None
    ffmpeg_log = None
    last_motion_at = 0.0
    last_progress = time.monotonic()
    previous_sig = recording_signature()
    frame_interval = 0.2  # ~5 FPS analysis

    while True:
        zones = load_zones(ZONES_PATH)
        # Allow live switch back to continuous
        if not zones.get("enabled", True) or zones.get("mode") == "continuous":
            print("Switching to continuous recording mode.")
            stop_process(ffmpeg)
            if ffmpeg_log:
                try:
                    ffmpeg_log.close()
                except Exception:
                    pass
            return "continuous"

        if len(zones.get("points") or []) < 3:
            set_status(
                "WATCHING",
                "No motion zone configured. Draw a polygon in the web UI.",
                mode="motion",
                motion=False,
                reason="no_zone",
            )
            stop_process(ffmpeg)
            ffmpeg = None
            time.sleep(2)
            continue

        detector.maybe_reload_file(ZONES_PATH)
        stop_idle = float(detector.zones.get("stop_idle_seconds", 8))

        cap = open_substream(config)
        if not cap.isOpened():
            set_status(
                "DISCONNECTED",
                "Substream unavailable for motion watch. Retrying...",
                mode="motion",
            )
            stop_process(ffmpeg)
            ffmpeg = None
            time.sleep(5)
            continue

        print("Motion substream connected.")
        next_frame_at = 0.0

        try:
            while True:
                zones = load_zones(ZONES_PATH)
                if not zones.get("enabled", True) or zones.get("mode") == "continuous":
                    print("Mode changed to continuous.")
                    return "continuous"
                if len(zones.get("points") or []) < 3:
                    break

                ok, frame = cap.read()
                if not ok:
                    print("Substream frame lost.")
                    break

                now = time.monotonic()
                if now < next_frame_at:
                    # Still consume frames but skip heavy analysis
                    if ffmpeg is not None and ffmpeg.poll() is not None:
                        print("FFmpeg exited while recording.")
                        ffmpeg = None
                        set_status(
                            "WATCHING",
                            "Recording ended. Waiting for next motion.",
                            mode="motion",
                            motion=False,
                        )
                    continue
                next_frame_at = now + frame_interval

                detector.maybe_reload_file(ZONES_PATH)
                moving = detector.process(frame)

                if moving:
                    last_motion_at = now
                    if ffmpeg is None or ffmpeg.poll() is not None:
                        print("Object motion in zone — starting 4K recording.")
                        ffmpeg, ffmpeg_log = start_ffmpeg_record(
                            main_url, segment_seconds
                        )
                        previous_sig = recording_signature()
                        last_progress = now
                        set_status(
                            "RECORDING",
                            "Motion detected in zone. 4K recording active.",
                            mode="motion",
                            motion=True,
                            reason=detector.last_reason,
                            score=round(detector.last_score, 5),
                        )
                    else:
                        set_status(
                            "RECORDING",
                            "Motion in zone. 4K recording active.",
                            mode="motion",
                            motion=True,
                            reason=detector.last_reason,
                            score=round(detector.last_score, 5),
                        )
                    maybe_heartbeat()
                else:
                    maybe_heartbeat()
                    # Stop after idle post-roll when object left the scene/zone
                    if (
                        ffmpeg is not None
                        and ffmpeg.poll() is None
                        and last_motion_at > 0
                        and (now - last_motion_at) >= stop_idle
                    ):
                        print(
                            f"No motion for {stop_idle:g}s — stopping 4K recording."
                        )
                        stop_process(ffmpeg)
                        ffmpeg = None
                        if ffmpeg_log:
                            try:
                                ffmpeg_log.close()
                            except Exception:
                                pass
                            ffmpeg_log = None
                        set_status(
                            "WATCHING",
                            "Zone quiet. Recording stopped; waiting for next motion.",
                            mode="motion",
                            motion=False,
                            reason=detector.last_reason,
                        )
                    elif ffmpeg is None:
                        set_status(
                            "WATCHING",
                            "Waiting for person/vehicle motion in zone.",
                            mode="motion",
                            motion=False,
                            reason=detector.last_reason,
                            score=round(detector.last_score, 5),
                        )

                # Health-check active ffmpeg output
                if ffmpeg is not None and ffmpeg.poll() is None:
                    sig = recording_signature()
                    if sig is not None and sig != previous_sig:
                        previous_sig = sig
                        last_progress = now
                    elif now - last_progress > 25:
                        print("Recording stalled. Restarting FFmpeg.")
                        stop_process(ffmpeg)
                        ffmpeg = None
                        set_status(
                            "DISCONNECTED",
                            "Recording stalled. Will retry on next motion.",
                            mode="motion",
                        )

                if ffmpeg is not None and ffmpeg.poll() is not None:
                    ffmpeg = None
                    set_status(
                        "WATCHING",
                        "Recording process ended. Waiting for next motion.",
                        mode="motion",
                        motion=False,
                    )

        finally:
            cap.release()

        stop_process(ffmpeg)
        ffmpeg = None
        set_status(
            "DISCONNECTED",
            "Motion watch reconnecting...",
            mode="motion",
        )
        time.sleep(3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    parser.add_argument(
        "--continuous",
        action="store_true",
        help="Force continuous recording for this run",
    )
    args = parser.parse_args()

    if args.test:
        print("Starting short recording test...")
        code = record_continuous(segment_seconds=30, test_seconds=40)
        print(f"Test finished. FFmpeg exit code: {code}")
        return

    print("NVR recorder started.")
    power_event = check_power_loss_on_startup(source="recorder")
    if power_event:
        print(power_event.get("message", "Power-loss event logged."))
    maybe_heartbeat(force=True)

    while True:
        try:
            zones = load_zones(ZONES_PATH)
            use_motion = (
                not args.continuous
                and zones.get("enabled", True)
                and zones.get("mode", "motion") == "motion"
            )

            if use_motion:
                result = motion_watch_loop(segment_seconds=900)
                if result == "continuous":
                    code = record_continuous(segment_seconds=900)
                    print(f"Continuous recorder stopped (code {code}).")
                    time.sleep(2)
                continue

            code = record_continuous(segment_seconds=900)
            print(f"Recorder stopped (code {code}). Retrying in 5 seconds...")
            set_status(
                "DISCONNECTED",
                "Camera unavailable. Retrying in 5 seconds.",
            )
            time.sleep(5)

        except KeyboardInterrupt:
            set_status("STOPPED", "Recorder manually stopped.")
            print("Recorder stopped.")
            break

        except Exception as error:
            print(f"Recorder error: {type(error).__name__}: {error}. Retrying...")
            set_status("DISCONNECTED", "Recorder error. Retrying connection.")
            time.sleep(5)


if __name__ == "__main__":
    main()
