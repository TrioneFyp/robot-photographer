"""Record a short test clip from the webcam into data/clips/<name>.mp4.

Usage:
    python scripts/record_clip.py --name walk_left                 # 15 s, after a 3 s countdown
    python scripts/record_clip.py --name too_close --seconds 10
    python scripts/record_clip.py --name walk_left --overwrite     # replace an existing clip
    python scripts/record_clip.py --name walk_left --robot         # from the robot's Astra (inside WSL)

Keys: q = stop recording early.

How the frame rate is chosen: webcams often deliver fewer frames per second than they advertise (especially
in dim rooms). The clip's playback speed must match reality or replayed clips would run too fast or too slow,
so the camera's real rate is measured during the countdown and written into the file.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))  # so `import photobot` works without installing it

import cv2  # noqa: E402

from photobot.config import DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH, load_config  # noqa: E402
from photobot.overlay import draw_label  # noqa: E402
from photobot.sources import WebcamSource, make_source  # noqa: E402

CLIPS_DIR = PROJECT_ROOT / "data" / "clips"
WARMUP_S = 1.0   # ignore the camera's first second (exposure settling makes it slow)
MEASURE_S = 1.5  # then measure the real frame rate over at least this long


def draw_text(image, text: str, colour=(255, 255, 255)) -> None:
    draw_label(image, text, (10, 30), colour, scale=0.8, thickness=2)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="clip name, e.g. walk_left (letters, digits, _ and - only)")
    parser.add_argument("--seconds", type=float, default=15.0, help="recording length (default 15)")
    parser.add_argument("--countdown", type=float, default=3.0, help="seconds to get into place (default 3)")
    parser.add_argument("--robot", action="store_true", help="use config/robot.yaml (the robot's camera)")
    parser.add_argument("--index", type=int, help="webcam index (default: camera.webcam_index in config)")
    parser.add_argument("--overwrite", action="store_true", help="replace the clip if it already exists")
    parser.add_argument("--no-window", action="store_true", help="record without a preview window")
    args = parser.parse_args()

    def show(image, text: str, colour) -> bool:
        """Show the preview (unless --no-window); return True if the user pressed q."""
        if args.no_window:
            return False
        shown = image.copy()
        draw_text(shown, text, colour)
        cv2.imshow(window, shown)
        return cv2.waitKey(1) & 0xFF == ord("q")

    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.name):
        print("Clip name may only contain letters, digits, _ and -")
        return 2
    out_path = CLIPS_DIR / f"{args.name}.mp4"
    if out_path.exists() and not args.overwrite:
        print(f"{out_path.relative_to(PROJECT_ROOT)} already exists (use --overwrite to replace it)")
        return 2
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)

    cfg = load_config(DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH if args.robot else None)
    if args.index is not None:
        source = WebcamSource(args.index, cfg.camera.width, cfg.camera.height)
    else:
        source = make_source(cfg)
    window = "record_clip (q = stop)"
    clock = time.monotonic

    with source:
        # --- Countdown: also measures the camera's real frame rate. ---
        # The first ~second after opening is slow (the camera is adjusting exposure), so it is ignored: we
        # tested this and including it measured 19.7 fps for a camera that really runs at 30 fps.
        t0 = clock()
        countdown = max(args.countdown, WARMUP_S + MEASURE_S)
        times = []
        first = None
        while clock() - t0 < countdown:
            frame = source.read()
            if frame is None:
                continue
            first = first or frame
            if frame.t_capture - t0 >= WARMUP_S:
                times.append(frame.t_capture)
            if show(frame.image, f"Recording in {max(countdown - (clock() - t0), 0):.0f} ...", (0, 255, 255)):
                print("Cancelled.")
                return 1
        if first is None or len(times) < 2:
            print("No frames (or too few) from the camera.")
            return 1
        # n frames span n-1 intervals; measuring from frame timestamps ignores time spent waiting before the first.
        measured_fps = (len(times) - 1) / (times[-1] - times[0])
        h, w = first.image.shape[:2]

        # mp4v is the MPEG-4 codec that OpenCV can write on Windows without extra software.
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), round(measured_fps, 1), (w, h))
        if not writer.isOpened():
            print(f"Cannot create {out_path}")
            return 1

        # --- Recording ---
        dropped_before = source.dropped
        n_written = 0
        t_rec = clock()
        try:
            while clock() - t_rec < args.seconds:
                frame = source.read()
                if frame is None:
                    continue
                writer.write(frame.image)
                n_written += 1
                if show(frame.image, f"REC {clock() - t_rec:4.1f} / {args.seconds:.0f} s", (0, 0, 255)):
                    break
        finally:
            writer.release()
        duration = clock() - t_rec
        dropped = source.dropped - dropped_before

    if not args.no_window:
        cv2.destroyAllWindows()
    actual_fps = n_written / duration if duration > 0 else 0.0
    print(f"Saved {out_path.relative_to(PROJECT_ROOT)}: {n_written} frames, {duration:.1f} s, "
          f"{w}x{h}, written at {measured_fps:.1f} fps (actual during recording {actual_fps:.1f} fps), "
          f"dropped {dropped}")
    if measured_fps > 0 and abs(actual_fps - measured_fps) / measured_fps > 0.10:
        print("WARNING: the frame rate changed by more than 10% during recording (lighting change?). "
              "Replay speed will be slightly off; consider recording again.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
