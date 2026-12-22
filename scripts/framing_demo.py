"""Framing demo: camera (or clip) -> pose -> measurements -> framing score -> advice on screen.

Shows what the program measures and decides:
  - estimated head top (cyan line), feet (magenta; dashed = only a guess because the feet are cut or hidden),
    body centre x_c (yellow vertical line), cut-off parts in red, and a thin red line near the bottom: the
    lowest the feet may go (framing.margin_bottom);
  - the two third lines (grey) and the target box: where the body should end up (green = good framing);
  - the distance estimate (only with a calibration file: camera.calibration_file; frames are then undistorted)
  - the score, the size and x errors, the facing ratio, and the advice in large text (what the ROBOT should
    do; "please face the camera" is the one message for the person).

Usage:
    python scripts/framing_demo.py --robot                      # the robot's Astra (inside WSL), robot rules
    python scripts/framing_demo.py                              # laptop webcam, laptop rules
    python scripts/framing_demo.py --file data/clips/stand_3m.mp4 --robot
    python scripts/framing_demo.py --upper-body                 # upper-body mode (hips instead of feet)
    python scripts/framing_demo.py --save-dir data/labeled_frames   # snapshots for the regression set

Keys: q = quit, s = save a snapshot (clean image + overlay), r = reset (choose the third line again).
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
import time
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))  # so `import photobot` works without installing it

import cv2  # noqa: E402

from photobot.calibration import Undistorter, load_calibration, with_distance  # noqa: E402
from photobot.config import DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH, load_config  # noqa: E402
from photobot.framing import FramingScorer, advice_kind, target_height  # noqa: E402
from photobot.measure import Smoother, measure  # noqa: E402
from photobot.overlay import draw_framing, draw_measurement, draw_skeleton, draw_status  # noqa: E402
from photobot.pose import PoseDetector  # noqa: E402
from photobot.sources import VideoFileSource, make_source  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot", action="store_true", help="use config/robot.yaml (the robot's camera and rules)")
    parser.add_argument("--file", type=Path, help="run on this video file instead of a camera")
    parser.add_argument("--upper-body", action="store_true", help="measure head-to-hips instead of head-to-feet")
    parser.add_argument("--save-dir", type=Path, help="where `s` saves snapshots (default sessions/framing_snapshots)")
    args = parser.parse_args()

    cfg = load_config(DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH if args.robot else None)
    framing = dataclasses.replace(cfg.framing, mode="upper_body") if args.upper_body else cfg.framing
    source = make_source(cfg, file_path=args.file, realtime=True)
    smoother = Smoother(framing.smoothing_alpha)
    scorer = FramingScorer(framing, cfg.control.turn_first_threshold)
    snap_dir = args.save_dir or cfg.resolve_path(cfg.logging.session_dir) / "framing_snapshots"
    camera = "robot" if args.robot else "webcam"   # file-name prefix: tells the regression test which rules apply
    calib = load_calibration(cfg.resolve_path(cfg.camera.calibration_file)) if cfg.camera.calibration_file else None
    undistort = Undistorter(calib) if calib else None
    window = "framing_demo (q = quit, s = snapshot, r = reset)"
    n_frames = n_people = n_rejected = 0
    advice_counts: Counter[str] = Counter()
    last_seen = None

    with source, PoseDetector(cfg.pose, cfg.resolve_path(cfg.pose.model_path)) as detector:
        while True:
            frame = source.read()
            if frame is None:
                if isinstance(source, VideoFileSource):
                    break  # end of clip
                continue   # live camera hiccup: try again

            if undistort is not None:   # straighten the lens distortion BEFORE pose detection
                frame = dataclasses.replace(frame, image=undistort(frame.image))
            landmarks = detector.detect(frame)
            raw = measure(landmarks, framing, aspect=frame.image.shape[1] / frame.image.shape[0])
            m = with_distance(smoother.update(raw), calib, cfg.person.assumed_height_m, frame.image.shape[0])
            # Same idea as the state machine later: a person gone for longer than the re-acquire window counts
            # as a new attempt, so the third line is chosen again.
            if m.detected:
                last_seen = frame.t_capture
            elif last_seen is not None and frame.t_capture - last_seen > cfg.safety.reacquire_window_s:
                scorer.reset()
                last_seen = None
            r = scorer.update(m)
            n_frames += 1
            n_people += m.detected
            n_rejected += bool(raw.reject_reason)
            advice_counts[advice_kind(r.advice)] += 1

            view = frame.image.copy()
            draw_skeleton(view, landmarks)
            draw_measurement(view, m)
            y_limit = int(round((1 - framing.margin_bottom) * view.shape[0]))
            cv2.line(view, (0, y_limit), (view.shape[1], y_limit), (0, 0, 255), 1)
            draw_framing(view, m, r, framing)
            if m.detected:
                lines = [f"h = {m.h:.2f} (target {target_height(framing):.2f})"
                         f"{'' if m.h_reliable else ' bottom cut'}   x_c = {m.x_c:.2f} (target {r.x_target:.2f})",
                         f"size err {r.size_err:+.2f}   x err {r.x_err:+.2f}   cut {r.n_cut}",
                         f"score {r.score:.2f}   good streak {r.good_streak}   "
                         f"facing {m.facing_ratio:+.2f} (need {framing.facing_min_ratio:.2f})",
                         "distance: no calibration file" if calib is None else
                         (f"distance ~ {m.distance_m:.2f} m (if {cfg.person.assumed_height_m:.2f} m tall)"
                          if m.distance_m is not None else "distance: - (feet not seen)")]
            else:
                lines = ["NO PERSON"]
            draw_status(view, lines + [f"{camera} rules, {framing.mode}"])
            cv2.imshow(window, view)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                scorer.reset()
            if key == ord("s"):
                snap_dir.mkdir(parents=True, exist_ok=True)
                stem = f"{camera}_{time.strftime('%Y%m%d-%H%M%S')}_{frame.index}"
                cv2.imwrite(str(snap_dir / f"{stem}.jpg"), frame.image)
                cv2.imwrite(str(snap_dir / f"{stem}_overlay.jpg"), view)
                print(f"saved {snap_dir / stem}.jpg  (program said: {r.advice})")

    cv2.destroyAllWindows()
    print(f"{n_frames} frames: usable person in {n_people}, rejected as implausible {n_rejected}")
    print("advice shown:", ", ".join(f"{k} {v}" for k, v in advice_counts.most_common()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
