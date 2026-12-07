"""Verify models, FFmpeg, and CUDA before launching the GUI."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODELS = [
    ROOT / "models" / "yolo11n.pt",
    ROOT / "models" / "best.pt",
    ROOT / "models" / "best_char_reader.pt",
]


def main() -> int:
    print("=" * 55)
    print("SETUP VERIFICATION")
    print("=" * 55)
    ok = True

    # FFmpeg
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    print(f"ffmpeg : {ffmpeg or 'NOT FOUND'}")
    print(f"ffprobe: {ffprobe or 'NOT FOUND'}")
    if not ffmpeg or not ffprobe:
        ok = False

    # Torch / CUDA
    try:
        import torch

        print(f"torch  : {torch.__version__}")
        cuda = torch.cuda.is_available()
        print(f"CUDA   : {cuda}")
        if cuda:
            print(f"GPU    : {torch.cuda.get_device_name(0)}")
        else:
            print("GPU    : CPU fallback")
    except Exception as exc:
        print(f"torch  : ERROR — {exc}")
        ok = False

    # Models present
    for path in MODELS:
        exists = path.exists()
        size = path.stat().st_size if exists else 0
        print(f"model  : {path.name} — {'OK' if exists else 'MISSING'} ({size} bytes)")
        if not exists:
            ok = False

    # Try loading models (smoke test)
    if ok:
        try:
            from ultralytics import YOLO
            import torch

            device = 0 if torch.cuda.is_available() else "cpu"
            print("-" * 55)
            print("Loading models (smoke test)...")
            for path in MODELS:
                model = YOLO(str(path))
                # Tiny warm-up prediction to ensure weights are readable
                import numpy as np

                dummy = np.zeros((320, 320, 3), dtype=np.uint8)
                model.predict(
                    source=dummy,
                    imgsz=320,
                    conf=0.25,
                    device=device,
                    half=torch.cuda.is_available(),
                    verbose=False,
                )
                print(f"  loaded: {path.name}")
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            print("All three models loaded successfully.")
        except Exception as exc:
            print(f"Model load failed: {exc}")
            ok = False

    print("=" * 55)
    if ok:
        print("VERIFICATION PASSED")
        return 0

    print("VERIFICATION FAILED")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
