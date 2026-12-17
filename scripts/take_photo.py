"""Take ONE photo: wait for a person, then shoot when they stand with the whole body in view (or after 30 s).

The robot does NOT move in this script (no velocity output exists here); it only watches and takes the photo.

Usage:
    python scripts/take_photo.py --robot                       # the robot's Astra (inside WSL)
    python scripts/take_photo.py                               # laptop webcam
    python scripts/take_photo.py --file data/clips/stand_3m.mp4 --no-window
    python scripts/take_photo.py --robot --seconds 10          # give up after 10 s (e.g. to measure speed)

Rule (see src/photobot/capture.py): after the first detection, a frame is "good" when the whole body (nose,
shoulders, hips, ankles) is visible inside the picture AND the person looks upright (body in head-to-feet order,
legs at least as long as the torso, whole head inside). framing.good_frames good frames in a row, then
capture.settle_s more -> photo.jpg. If capture.timeout_s (30 s) pass first -> the best frame is saved as
photo_timeout.jpg. Output: sessions/<date-time>/photo.jpg (clean), photo_overlay.jpg, result.json (incl. the
33 landmarks of the saved frame and where the loop's time went).

Keys: q = quit without a photo.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))  # so `import photobot` works without installing it

import cv2  # noqa: E402

from photobot.capture import (PhotoTrigger, Status, body_score, new_session_dir, save_photo,  # noqa: E402
                              whole_body_visible)
from photobot.config import DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH, load_config  # noqa: E402
from photobot.overlay import draw_skeleton, draw_status  # noqa: E402
from photobot.pose import PoseDetector  # noqa: E402
from photobot.sources import VideoFileSource, make_source  # noqa: E402

WINDOW = "take_photo (q = quit)"


def status_lines(trigger: PhotoTrigger, status: Status, landmarks, t: float) -> list[str]:
    if status is Status.WAITING:
        return ["Waiting for a person ..."]
    since = t - trigger.t_first_detection
    if status is Status.SHOOT:
        return [f"Photo taken {since:.1f} s after detection"]
    if status is Status.TIMEOUT:
        return [f"Time up ({since:.0f} s): best frame saved"]
    if status is Status.SETTLING:
        main = f"Hold still - photo in {trigger.settle_left(t):.1f} s"
    elif trigger.streak > 0:
        main = f"Standing, whole body in view: {trigger.streak}/{trigger.good_frames}"
    elif not landmarks.detected:
        main = "Person lost - come back into view"
    elif not whole_body_visible(landmarks, trigger.min_visibility):
        main = "Show your whole body (head to feet)"
    else:
        main = "Stand up straight / step back (whole head in view)"
    return [main, f"Time left: {trigger.time_left(t):.0f} s"]


def median_ms(values: list[float]) -> float:
    return round(statistics.median(values), 1) if values else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot", action="store_true", help="use config/robot.yaml (the robot's camera)")
    parser.add_argument("--file", type=Path, help="run on this video file instead of a camera")
    parser.add_argument("--seconds", type=float, help="give up after this many seconds in total")
    parser.add_argument("--no-window", action="store_true", help="no window")
    args = parser.parse_args()

    cfg = load_config(DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH if args.robot else None)
    source = make_source(cfg, file_path=args.file, realtime=True)
    trigger = PhotoTrigger.from_config(cfg)

    # Best frame for a timeout photo: prefer upright frames, then the most complete body.
    best = None            # (key, score, clean image, overlay image, frame time, landmarks)
    saved = None
    n_frames = 0
    timing = {"wait_for_frame": [], "pose": [], "draw_and_show": [], "whole_loop": []}
    t_wall_start = time.monotonic()

    with source, PoseDetector(cfg.pose, cfg.resolve_path(cfg.pose.model_path)) as detector:
        while args.seconds is None or time.monotonic() - t_wall_start < args.seconds:
            t_loop = time.perf_counter()
            frame = source.read()
            t_got = time.perf_counter()
            if frame is None:
                if isinstance(source, VideoFileSource):
                    break
                continue
            n_frames += 1
            landmarks = detector.detect(frame)
            t_posed = time.perf_counter()
            t = frame.t_capture
            status = trigger.update(landmarks, t)

            view = frame.image.copy()
            draw_skeleton(view, landmarks)
            draw_status(view, status_lines(trigger, status, landmarks, t))

            if landmarks.detected:
                score = body_score(landmarks, cfg.framing.min_visibility)
                key = (trigger.is_good(landmarks), score)
                if best is None or key > best[0]:
                    best = (key, score, frame.image.copy(), view.copy(), t, landmarks)

            if status in (Status.SHOOT, Status.TIMEOUT):
                timeout = status is Status.TIMEOUT
                if timeout:
                    _, score, clean, overlay, t_photo, photo_landmarks = best
                else:
                    score, clean, overlay, t_photo, photo_landmarks = (
                        body_score(landmarks, cfg.framing.min_visibility), frame.image, view, t, landmarks)
                info = {
                    "source": str(args.file) if args.file else cfg.camera.source,
                    "seconds_detection_to_photo": round(t_photo - trigger.t_first_detection, 2),
                    "seconds_detection_to_decision": round(t - trigger.t_first_detection, 2),
                    "frames_processed": n_frames,
                    "body_score": round(score, 3),
                    "timing_ms_median": {k: median_ms(v) for k, v in timing.items()},
                    "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    # x, y, z, visibility of all 33 points, so a wrong photo can be checked exactly later
                    "landmarks": [[round(float(v), 4) for v in row] for row in photo_landmarks.points],
                }
                session = new_session_dir(cfg.resolve_path(cfg.logging.session_dir))
                photo = save_photo(session, clean, overlay, info, timeout=timeout)
                saved = (photo, overlay, info, timeout)
                break

            if not args.no_window:
                cv2.imshow(WINDOW, view)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("Quit without a photo.")
                    break
            t_end = time.perf_counter()
            timing["wait_for_frame"].append((t_got - t_loop) * 1000)
            timing["pose"].append((t_posed - t_got) * 1000)
            timing["draw_and_show"].append((t_end - t_posed) * 1000)
            timing["whole_loop"].append((t_end - t_loop) * 1000)

    elapsed = time.monotonic() - t_wall_start
    loop = timing["whole_loop"]
    rate = f"loop rate ~{1000 / median_ms(loop):.1f} fps" if loop and median_ms(loop) > 0 else "no full loops"
    print(f"{n_frames} frames in {elapsed:.1f} s incl. start-up ({rate}). Median ms per frame: "
          + ", ".join(f"{k} {median_ms(v)}" for k, v in timing.items())
          + (f"; slowest loop {max(loop):.0f} ms" if loop else ""))

    if saved is None:
        if not args.no_window:
            cv2.destroyAllWindows()
        if trigger.t_first_detection is None:
            print("No person was detected, so no photo was taken.")
        return 1

    photo, overlay, info, timeout = saved
    if not args.no_window:
        shown = overlay.copy()
        draw_status(shown, ["", "", "", "PHOTO SAVED" + (" (timeout: best frame)" if timeout else "")])
        cv2.imshow(WINDOW, shown)
        cv2.waitKey(2000)
        cv2.destroyAllWindows()
    kind = "TIMEOUT - saved the best frame seen" if timeout else "GOOD - standing, whole body in view"
    print(f"{kind}: {photo.relative_to(PROJECT_ROOT)}")
    print(f"  {info['seconds_detection_to_photo']:.1f} s from first detection to the photo; "
          f"body score {info['body_score']:.2f} / 8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
