"""Test reading the Orbbec Astra's COLOUR stream through Orbbec's OpenNI2 (run inside WSL / Linux).

Usage (inside Ubuntu, from the project folder, after scripts/wsl/setup_astra.sh):
    ~/photobot-venv/bin/python scripts/wsl/astra_color_test.py
    ~/photobot-venv/bin/python scripts/wsl/astra_color_test.py --seconds 10

Prints the OpenNI2 version, the measured frame rate, the frame size and whether the image is mirrored, then
saves one frame to sessions/astra_test_color.jpg so a human can check it looks right.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))  # so `import photobot` works without installing it

import cv2  # noqa: E402

from photobot.openni2_camera import OpenNI2ColorCamera  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seconds", type=float, default=5.0, help="how long to measure the frame rate")
    args = parser.parse_args()

    cam = OpenNI2ColorCamera(width=640, height=480, fps=30)
    cam.open()
    try:
        print(f"OpenNI2 {cam.version}; colour stream opened. Mirroring: {cam.mirroring} "
              "(True = flipped left-right like a mirror)")
        n, t0, image = 0, time.monotonic(), None
        first_ts = last_ts = None
        while time.monotonic() - t0 < args.seconds:
            result = cam.read()
            if result is None:
                print("  (no frame within 200 ms)")
                continue
            image, ts = result
            first_ts = ts if first_ts is None else first_ts
            last_ts = ts
            n += 1
        elapsed = time.monotonic() - t0
        print(f"Received {n} frames in {elapsed:.1f} s -> {n / elapsed:.1f} fps "
              f"(camera clock: {(n - 1) / ((last_ts - first_ts) / 1e6):.1f} fps)")
        h, w = image.shape[:2]
        out = PROJECT_ROOT / "sessions" / "astra_test_color.jpg"
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), image)
        print(f"Frame {w}x{h}, mean brightness {image.mean():.0f}/255; saved {out.relative_to(PROJECT_ROOT)}")
    finally:
        cam.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
