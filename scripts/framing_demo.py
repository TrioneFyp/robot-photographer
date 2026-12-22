"""Framing demo (Phase 3 part): camera (or clip) -> pose -> measurements -> lines on screen.

Shows what the program measures: the estimated head top (cyan line), the feet (magenta line; dashed = only a
guess because the feet are cut or hidden), the body centre x_c (yellow vertical line), every cut-off part
in red, and a thin red line near the bottom: the lowest the feet may go (framing.margin_bottom). Phase 4 adds the framing score, the thirds lines and the advice to this same script.

Usage:
    python scripts/framing_demo.py --robot                      # the robot's Astra (inside WSL)
    python scripts/framing_demo.py                              # laptop webcam
    python scripts/framing_demo.py --file data/clips/stand_3m.mp4
    python scripts/framing_demo.py --upper-body                 # upper-body mode (hips instead of feet)

Keys: q = quit, s = save a snapshot (clean + overlay) into sessions/framing_snapshots/.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))  # so `import photobot` works without installing it

import cv2  # noqa: E402

from photobot.config import DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH, load_config  # noqa: E402
from photobot.measure import Smoother, measure  # noqa: E402
from photobot.overlay import draw_measurement, draw_skeleton, draw_status  # noqa: E402
from photobot.pose import PoseDetector  # noqa: E402
from photobot.sources import VideoFileSource, make_source  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot", action="store_true", help="use config/robot.yaml (the robot's camera)")
    parser.add_argument("--file", type=Path, help="run on this video file instead of a camera")
    parser.add_argument("--upper-body", action="store_true", help="measure head-to-hips instead of head-to-feet")
    args = parser.parse_args()

    cfg = load_config(DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH if args.robot else None)
    framing = dataclasses.replace(cfg.framing, mode="upper_body") if args.upper_body else cfg.framing
    source = make_source(cfg, file_path=args.file, realtime=True)
    smoother = Smoother(framing.smoothing_alpha)
    snap_dir = cfg.resolve_path(cfg.logging.session_dir) / "framing_snapshots"
    window = "framing_demo (q = quit, s = snapshot)"
    n_frames = n_people = n_rejected = 0

    with source, PoseDetector(cfg.pose, cfg.resolve_path(cfg.pose.model_path)) as detector:
        while True:
            frame = source.read()
            if frame is None:
                if isinstance(source, VideoFileSource):
                    break  # end of clip
                continue   # live camera hiccup: try again

            landmarks = detector.detect(frame)
            raw = measure(landmarks, framing)
            m = smoother.update(raw)
            n_frames += 1
            n_people += m.detected
            n_rejected += bool(raw.reject_reason)

            view = frame.image.copy()
            draw_skeleton(view, landmarks)
            draw_measurement(view, m)
            # thin red line = the lowest the feet may go (framing.margin_bottom); below it they count as cut
            y_limit = int(round((1 - framing.margin_bottom) * view.shape[0]))
            cv2.line(view, (0, y_limit), (view.shape[1], y_limit), (0, 0, 255), 1)
            if m.detected:
                lines = [f"h = {m.h:.2f}{'' if m.h_reliable else ' (guess: bottom cut)'}   x_c = {m.x_c:.2f}",
                         f"head top y = {m.y_top:.2f}   bottom y = {m.y_bottom:.2f}",
                         f"cut parts: {m.n_cut}"]
            else:
                lines = ["NO PERSON"]
            draw_status(view, lines + [f"mode: {framing.mode}   target h = {framing.target_h}   "
                                       f"head_top_k = {framing.head_top_k}"])
            cv2.imshow(window, view)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                snap_dir.mkdir(parents=True, exist_ok=True)
                stem = time.strftime("%Y%m%d-%H%M%S") + f"_{frame.index}"
                cv2.imwrite(str(snap_dir / f"{stem}.jpg"), frame.image)
                cv2.imwrite(str(snap_dir / f"{stem}_overlay.jpg"), view)
                print(f"saved {snap_dir / stem}*.jpg")

    cv2.destroyAllWindows()
    print(f"{n_frames} frames: usable person in {n_people}, rejected as implausible {n_rejected}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
