"""Live viewer: shows the camera (or a recorded clip) with FPS and frame age in the corner.

Usage:
    python scripts/webcam_view.py                       # webcam from config/default.yaml
    python scripts/webcam_view.py --robot               # the robot's Astra (config/robot.yaml; inside WSL)
    python scripts/webcam_view.py --index 1             # another webcam
    python scripts/webcam_view.py --file data/clips/walk_left.mp4   # replay a clip in real time
    python scripts/webcam_view.py --seconds 10          # stop by itself after 10 s and print a summary

Keys: q = quit.

FPS       = new frames received per second (the camera's real rate, not how fast this window redraws).
Frame age = how old the frame is when we draw it (now - t_capture), in milliseconds.
Dropped   = frames skipped because a newer one had already arrived (expected; see LatestFrameReader).
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))  # so `import photobot` works without installing it

import cv2  # noqa: E402

from photobot.config import DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH, load_config  # noqa: E402
from photobot.sources import VideoFileSource, WebcamSource, make_source  # noqa: E402


def draw_text(image, lines: list[str]) -> None:
    """White text with a black outline so it is readable on any background."""
    for i, text in enumerate(lines):
        org = (10, 25 + 25 * i)
        cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot", action="store_true", help="use config/robot.yaml (the robot's camera)")
    parser.add_argument("--file", type=Path, help="replay this video file instead of the webcam")
    parser.add_argument("--index", type=int, help="webcam index (default: camera.webcam_index in config)")
    parser.add_argument("--seconds", type=float, help="quit automatically after this many seconds")
    parser.add_argument("--no-window", action="store_true", help="do not open a window (for measuring fps only)")
    args = parser.parse_args()

    cfg = load_config(DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH if args.robot else None)
    if args.file is None and args.index is not None:
        source = WebcamSource(args.index, cfg.camera.width, cfg.camera.height)
    else:
        source = make_source(cfg, file_path=args.file, realtime=True)

    clock = time.monotonic
    arrivals: deque[float] = deque()  # arrival times of frames in the last second, for the FPS display
    n_frames, age_sum_ms = 0, 0.0
    last_image = None
    window = "webcam_view (q = quit)"

    with source:
        t_start = clock()
        while True:
            now = clock()
            if args.seconds is not None and now - t_start >= args.seconds:
                break

            frame = source.read()
            now = clock()
            if frame is None:
                if isinstance(source, VideoFileSource):
                    print("End of clip.")
                    break
                status = ["NO NEW FRAME (camera covered? unplugged?)"]  # a live camera may hiccup; keep going
            else:
                n_frames += 1
                age_ms = (now - frame.t_capture) * 1000.0
                age_sum_ms += age_ms
                arrivals.append(now)
                while arrivals and now - arrivals[0] > 1.0:
                    arrivals.popleft()
                h, w = frame.image.shape[:2]
                status = [f"FPS: {len(arrivals)}", f"Frame age: {age_ms:.0f} ms",
                          f"Size: {w}x{h}   Frame #{frame.index}   Dropped: {source.dropped}"]
                last_image = frame.image.copy()

            if not args.no_window and last_image is not None:
                shown = last_image.copy()
                draw_text(shown, status)
                cv2.imshow(window, shown)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        elapsed = clock() - t_start

    cv2.destroyAllWindows()
    if n_frames:
        print(f"Frames: {n_frames} in {elapsed:.1f} s -> average {n_frames / elapsed:.1f} fps; "
              f"mean frame age {age_sum_ms / n_frames:.0f} ms; dropped {source.dropped}")
    else:
        print("No frames received.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
