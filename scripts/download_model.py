"""Download the MediaPipe Pose Landmarker model bundle(s) into models/.

Usage:
    python scripts/download_model.py            # the 'full' model (the default in config/default.yaml)
    python scripts/download_model.py lite       # the faster, less accurate model
    python scripts/download_model.py all        # lite, full and heavy

The URLs are the ones listed in the "Models" table of Google's official Pose Landmarker guide
(https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker), checked 2026-12-17.
If a download fails, check that page for the current link and update MODEL_URLS below.
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"

MODEL_URLS = {
    "lite": "https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Lite/resolve/main/pose_landmarker_lite.task",
    "full": "https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Full/resolve/main/pose_landmarker_full.task",
    "heavy": "https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Heavy/resolve/main/pose_landmarker_heavy.task",
}

# A real model bundle is several MB; anything under this is an error page, not a model.
MIN_SIZE_BYTES = 1_000_000


def download(variant: str) -> Path:
    url = MODEL_URLS[variant]
    target = MODELS_DIR / f"pose_landmarker_{variant}.task"
    partial = target.with_suffix(".task.part")  # write to a temp name so a failed download leaves no bad file
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {variant} model from {url}")
    urllib.request.urlretrieve(url, partial)

    size = partial.stat().st_size
    if size < MIN_SIZE_BYTES:
        partial.unlink()
        raise RuntimeError(f"{variant}: downloaded only {size} bytes — not a model file. Check the URL.")
    partial.replace(target)
    print(f"  saved {target.relative_to(PROJECT_ROOT)} ({size / 1e6:.1f} MB)")
    return target


def main(argv: list[str]) -> int:
    choice = argv[0] if argv else "full"
    if choice not in (*MODEL_URLS, "all"):
        print(f"Unknown model '{choice}'. Choose one of: {', '.join(MODEL_URLS)}, all")
        return 2
    variants = list(MODEL_URLS) if choice == "all" else [choice]
    try:
        for v in variants:
            download(v)
    except Exception as exc:  # report any network / file error plainly for beginners
        print(f"FAILED: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
