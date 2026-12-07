# AI Outdoor Security Video Analyzer

Professional Windows desktop app for local analysis of outdoor security recordings from a Raspberry Pi Hikvision 4K camera.

All processing stays on this machine. Source recordings are never modified, re-encoded, or uploaded.

## Features

- Select and analyze completed MKV/MP4 (and AVI/MOV) security recordings
- NVIDIA CUDA GPU inference with automatic CPU fallback (optimized for GTX 1650 VRAM)
- Detect and track people, cars, motorcycles, buses, and trucks (YOLO11n + ByteTrack)
  - People and vehicles use **separate trackers** so a person walking in front of a car is not swallowed by the car box
- Detect faces **only inside person boxes**, and only when the person is **approaching** the camera (bbox growing). Leaving / distant backs are skipped
- Detect Iranian license plates (`best.pt`) and read characters (`best_char_reader.pt`)
  - Saves plate crops, character overlays, and `.txt` OCR files under `license_plates/`
- **Settings → Red zones**: paint door/home polygons on a full-resolution reference frame; dwell-based entry events (foot-point membership)
- Generate annotated summary video, CSV detections, and JSON reports/events
- Live statistics: people, vehicles, faces, plates, unique plates, zone entries, events, frames
- **Dashboard** tab: KPI cards, top plates/vehicles, activity trend charts, zone charts, cross-run trends, image galleries
- In-app Results browser for reviewing crops, zones, events, and reports
- Uses recording filename timestamps as the source wall-clock time
- Responsive GUI with background worker threads and Start/Stop controls

## Red zones (home / door entry)

1. Select a recording on **Analyze**.
2. Open **Settings** → **Start zone editor** (extracts one full-resolution frame).
3. Left-click polygon corners around each door; right-click (or Finish) to close as Zone 1, Zone 2, …
4. **Save zones** → writes `config/camera_zones.json` + painted reference image.
5. During analysis, a person’s **foot point** (bottom-center of bbox) must stay inside a zone for the dwell time (default **1.5s**) before an enter event is logged. This filters walk-bys better than a raw timer alone.

Zone events appear in live stats, `events/events.json`, and `zones/zone_events.json`.

## Separation of duties

| Role | Responsibility |
|------|----------------|
| Raspberry Pi / Hikvision | Continuous 4K HEVC recording |
| This Windows app | Decode, AI inference, crops, statistics, reports |

## Requirements

- Windows 10/11
- Python 3.10
- NVIDIA GTX 1650 (or other CUDA GPU) with a CUDA-enabled PyTorch build
- FFmpeg and FFprobe on PATH (required for reliable 4K HEVC MKV decoding)

### Models (included under `models/`)

| File | Purpose |
|------|---------|
| `yolo11n.pt` | People and vehicle detection |
| `best.pt` | Iranian license plate detection |
| `best_char_reader.pt` | License plate character recognition |

## Install and run

1. Confirm FFmpeg is available:

```powershell
ffmpeg -version
ffprobe -version
```

2. Confirm CUDA PyTorch (example for the verified GTX 1650 setup):

```powershell
py -3.10 -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

3. Launch:

```powershell
cd C:\Users\omid\Documents\video_analyzer
.\run.bat
```

`run.bat` installs GUI dependencies from `requirements.txt`, verifies the three models load, then starts the app.

You can also run manually:

```powershell
py -3.10 -m pip install -r requirements.txt
py -3.10 verify_setup.py
py -3.10 main.py
```

## Usage

1. Open the **Analyze** tab.
2. Browse to a completed recording (do not select a file still being written).
3. Adjust sampling FPS, confidence, and inference size if needed.
   - For GTX 1650 + 4K: start with **2 FPS**, confidence **0.35**, image size **640**.
4. Click **Start analysis**. Use **Stop** to cancel after the current frame.
5. When finished, open the **Results** tab to review faces, vehicles, plates, events, and reports.

## Output

Each run creates a timestamped folder under `data/`:

```
data/<video_stem>_<analysis_timestamp>/
  annotated_summary.mp4
  detections.csv
  statistics.json
  report.json
  analysis_config.json
  faces/
  vehicles/
  license_plates/
  events/events.json
```

## Notes and limitations

- Unique people/vehicle counts are approximate (ByteTrack IDs can change after long occlusions).
- The annotated MP4 is a sampled summary at the configured sampling FPS, not a full-rate remux of the source.
- Haar face detection can miss small, angled, distant, or poorly lit faces.
- Outdoor plate/face readability depends on distance, angle, shutter, and lighting — 4K alone is not enough.
- Process only footage you are authorized to analyze. Face images and plate numbers are personal data.

## Project layout

```
video_analyzer/
  main.py
  verify_setup.py
  run.bat
  requirements.txt
  README.md
  models/
  config/                 # camera_zones.json + painted reference frame
  app/
    config.py
    analyzer.py
    zones.py
    zone_editor.py
    settings_tab.py
    dashboard_data.py
    dashboard_tab.py
    worker.py
    styles.py
    main_window.py
    results_browser.py
  data/
```
