"""Live pose demo: camera (or clip) -> MediaPipe pose -> stick figure on screen, with FPS and inference time.

Usage:
    python scripts/pose_demo.py --robot                      # the robot's Astra (inside WSL)
    python scripts/pose_demo.py                              # laptop webcam (config/default.yaml)
    python scripts/pose_demo.py --file data/clips/stand_3m.mp4
    python scripts/pose_demo.py --robot --seconds 20         # stop by itself and print a summary

Keys: q = quit.

Colours: each point and line goes from red (visibility 0: hidden / out of frame) through yellow (0.5) to
green (1: clearly visible).
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from collections import deque
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))  # so `import photobot` works without installing it

import cv2  # noqa: E402

from photobot.config import DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH, load_config  # noqa: E402
from photobot.overlay import draw_skeleton, draw_status  # noqa: E402
from photobot.pose import PoseDetector  # noqa: E402
from photobot.sources import VideoFileSource, make_source  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot", action="store_true", help="use config/robot.yaml (the robot's camera)")
    parser.add_argument("--file", type=Path, help="run on this video file instead of a camera")
    parser.add_argument("--seconds", type=float, help="quit automatically after this many seconds")
    parser.add_argument("--no-window", action="store_true", help="no window (for measuring only)")
    args = parser.parse_args()

    cfg = load_config(DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH if args.robot else None)
    source = make_source(cfg, file_path=args.file, realtime=True)
    model_path = cfg.resolve_path(cfg.pose.model_path)
    window = "pose_demo (q = quit)"

    clock = time.monotonic
    shown_times: deque[float] = deque()   # when each processed frame finished, for the FPS display
    inference_ms: list[float] = []
    n_frames = n_detected = 0

    with source, PoseDetector(cfg.pose, model_path) as detector:
        t_start = clock()
        while args.seconds is None or clock() - t_start < args.seconds:
            frame = source.read()
            if frame is None:
                if isinstance(source, VideoFileSource):
                    break  # end of clip
                continue   # live camera hiccup: just try again

            landmarks = detector.detect(frame)
            n_frames += 1
            n_detected += landmarks.detected
            inference_ms.append(detector.last_inference_ms)

            now = clock()
            shown_times.append(now)
            while shown_times and now - shown_times[0] > 1.0:
                shown_times.popleft()

            if not args.no_window:
                view = frame.image.copy()
                draw_skeleton(view, landmarks)
                draw_status(view, [
                    f"FPS: {len(shown_times)}   pose: {detector.last_inference_ms:.0f} ms",
                    "person found" if landmarks.detected else "NO PERSON",
                    f"model: {model_path.name}",
                ])
                cv2.imshow(window, view)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        elapsed = clock() - t_start

    if not args.no_window:
        cv2.destroyAllWindows()
    if n_frames == 0:
        print("No frames processed.")
        return 1
    ms = sorted(inference_ms[5:] or inference_ms)  # skip warm-up frames
    print(f"Processed {n_frames} frames in {elapsed:.1f} s -> {n_frames / elapsed:.1f} fps; "
          f"person found in {n_detected}/{n_frames}; pose time median {statistics.median(ms):.0f} ms, "
          f"slowest 10% {ms[int(0.9 * (len(ms) - 1))]:.0f} ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
