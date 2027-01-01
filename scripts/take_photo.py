"""Take photos like a phone camera: wait for a person, shoot when they stand with the whole body in view
facing the camera (or save the best frame after 30 s), then show a flash and the photo.

The robot does NOT move in this script (no velocity output exists here); it only watches and takes the photo.

Usage:
    python scripts/take_photo.py --robot                       # the robot's Astra (inside WSL)
    python scripts/take_photo.py                               # laptop webcam
    python scripts/take_photo.py --file data/clips/stand_3m.mp4 --no-window
    python scripts/take_photo.py --robot --seconds 10          # give up after 10 s (e.g. to measure speed)
    python scripts/take_photo.py --once                        # stop after the first photo
    python scripts/take_photo.py --debug                       # start in the debug view (skeleton + text)

The window looks like a phone camera app (photobot/viewfinder.py): thirds grid, a focus box around the person
(white = seen, yellow = counting good frames, green = about to shoot), a hint at the top, the 30 s timer, and a
shutter ring at the bottom that fills up while good frames are counted. When the photo is taken: white flash,
then the photo for 2.5 s, then the live view again with a thumbnail of the last photo. Press n for the next
photo (one attempt = one photo, so a person standing still is not photographed over and over).

Rule (see src/photobot/capture.py): after the first detection, a frame is "good" when the whole body (nose,
shoulders, hips, ankles) is visible inside the picture AND the person looks upright (body in head-to-feet order,
legs at least as long as the torso, whole head inside). framing.good_frames good frames in a row, then
capture.settle_s more -> photo.jpg. If capture.timeout_s (30 s) pass first -> the best frame is saved as
photo_timeout.jpg. Output: sessions/<date-time>/photo.jpg (clean), photo_overlay.jpg, result.json (incl. the
33 landmarks of the saved frame and where the loop's time went).

Keys: n = new photo (after one was taken), d = phone view <-> debug view, q = quit.
With --no-window or --once the script stops after the first photo, as before.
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
                              standing_upright, whole_body_visible)
from photobot.config import DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH, load_config  # noqa: E402
from photobot.measure import facing_ratio  # noqa: E402
from photobot.overlay import draw_skeleton, draw_status  # noqa: E402
from photobot.pose import PoseDetector  # noqa: E402
from photobot.sources import VideoFileSource, make_source  # noqa: E402
from photobot.viewfinder import (GREEN, WHITE, YELLOW, ViewState, draw_viewfinder, flash_frames,  # noqa: E402
                                 make_thumbnail, person_box, review_frame)

WINDOW = "take_photo (n = new photo, d = debug view, q = quit)"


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
    elif not standing_upright(landmarks, trigger.min_leg_torso_ratio, trigger.head_top_k):
        main = "Stand up straight / step back (whole head in view)"
    else:
        main = "Please face the camera"
    return [main, f"Time left: {trigger.time_left(t):.0f} s"]


def median_ms(values: list[float]) -> float:
    return round(statistics.median(values), 1) if values else 0.0


def view_state(trigger: PhotoTrigger, status: Status | None, landmarks, t: float, hint: str, image_shape,
               thumbnail, n_photos: int, camera_name: str) -> ViewState:
    """What the phone-style view should show for this frame. status None = between photos (waiting for n)."""
    H, W = image_shape[:2]
    box = person_box(landmarks, W, H, trigger.min_visibility)
    if status is None:
        return ViewState(hint=hint, box=box, thumbnail=thumbnail, n_photos=n_photos, camera_name=camera_name)
    settling = trigger.settle_left(t) if status is Status.SETTLING else None
    colour = GREEN if settling is not None else (YELLOW if trigger.streak > 0 else WHITE)
    return ViewState(hint=hint, timer_s=trigger.time_left(t), progress=trigger.streak / trigger.good_frames,
                     settling_left=settling, box=box, box_colour=colour, thumbnail=thumbnail,
                     n_photos=n_photos, camera_name=camera_name)


def show(image, scale: float) -> int:
    """Show one image (enlarged by `scale`) and return the key pressed within 1 ms (or -1)."""
    if scale != 1.0:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    cv2.imshow(WINDOW, image)
    return cv2.waitKey(1) & 0xFF


def play_capture(clean, lines: list[str], good: bool, scale: float) -> bool:
    """Shutter flash, then the photo for 2.5 s (any key skips). Returns True if q was pressed."""
    for img in flash_frames(clean):
        show(img, scale)
        cv2.waitKey(35)
    review = review_frame(clean, lines, good)
    if scale != 1.0:
        review = cv2.resize(review, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    cv2.imshow(WINDOW, review)
    return (cv2.waitKey(2500) & 0xFF) == ord("q")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot", action="store_true", help="use config/robot.yaml (the robot's camera)")
    parser.add_argument("--file", type=Path, help="run on this video file instead of a camera")
    parser.add_argument("--seconds", type=float, help="give up after this many seconds in total")
    parser.add_argument("--no-window", action="store_true", help="no window (stops after the first photo)")
    parser.add_argument("--once", action="store_true", help="stop after the first photo")
    parser.add_argument("--debug", action="store_true", help="start in the debug view (skeleton + text)")
    parser.add_argument("--view-scale", type=float, default=1.5, help="window size x camera size (default 1.5)")
    args = parser.parse_args()

    cfg = load_config(DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH if args.robot else None)
    source = make_source(cfg, file_path=args.file, realtime=True)
    camera_name = "clip" if args.file else ("robot camera" if args.robot else "webcam")
    windowed = not args.no_window
    continuous = windowed and not args.once
    debug = args.debug

    trigger = PhotoTrigger.from_config(cfg)
    armed = True           # an attempt is running; False = photo taken, waiting for n
    # Best frame for a timeout photo: prefer good frames, then frames facing the camera, then the most complete body.
    best = None            # (key, score, clean image, overlay image, frame time, landmarks)
    photos: list[tuple[Path, dict, bool]] = []
    thumbnail = None
    quit_requested = False
    n_frames = 0
    timing = {"wait_for_frame": [], "pose": [], "draw_and_show": [], "whole_loop": []}
    t_wall_start = time.monotonic()

    with source, PoseDetector(cfg.pose, cfg.resolve_path(cfg.pose.model_path)) as detector:
        while not quit_requested and (args.seconds is None or time.monotonic() - t_wall_start < args.seconds):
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

            if armed:
                status = trigger.update(landmarks, t)
                lines = status_lines(trigger, status, landmarks, t)
            else:
                status, lines = None, ["Press N for a new photo  -  Q to quit"]
            debug_view = frame.image.copy()     # also saved as photo_overlay.jpg (for the report)
            draw_skeleton(debug_view, landmarks)
            draw_status(debug_view, lines)

            if armed and landmarks.detected:
                score = body_score(landmarks, cfg.framing.min_visibility)
                key = (trigger.is_good(landmarks), trigger.is_facing(landmarks), score)
                if best is None or key > best[0]:
                    best = (key, score, frame.image.copy(), debug_view.copy(), t, landmarks)

            if armed and status in (Status.SHOOT, Status.TIMEOUT):
                timeout = status is Status.TIMEOUT
                if timeout:
                    _, score, clean, overlay, t_photo, photo_landmarks = best
                else:
                    score, clean, overlay, t_photo, photo_landmarks = (
                        body_score(landmarks, cfg.framing.min_visibility), frame.image, debug_view, t, landmarks)
                info = {
                    "source": str(args.file) if args.file else cfg.camera.source,
                    "seconds_detection_to_photo": round(t_photo - trigger.t_first_detection, 2),
                    "seconds_detection_to_decision": round(t - trigger.t_first_detection, 2),
                    "frames_processed": n_frames,
                    "body_score": round(score, 3),
                    "facing_ratio": round(facing_ratio(photo_landmarks, trigger.aspect), 3),
                    "timing_ms_median": {k: median_ms(v) for k, v in timing.items()},
                    "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    # x, y, z, visibility of all 33 points, so a wrong photo can be checked exactly later
                    "landmarks": [[round(float(v), 4) for v in row] for row in photo_landmarks.points],
                }
                session = new_session_dir(cfg.resolve_path(cfg.logging.session_dir))
                photo = save_photo(session, clean, overlay, info, timeout=timeout)
                photos.append((photo, info, timeout))
                report(photo, info, timeout)
                if windowed:
                    caption = ["TIME UP - best frame saved" if timeout else "PHOTO SAVED",
                               str(photo.relative_to(PROJECT_ROOT))]
                    quit_requested = play_capture(clean, caption, not timeout, args.view_scale)
                    thumbnail = make_thumbnail(clean)
                if not continuous:
                    break
                armed = False
                continue

            if windowed:
                if debug:
                    shown = debug_view
                else:
                    state = view_state(trigger, status, landmarks, t, lines[0], frame.image.shape, thumbnail,
                                       len(photos), camera_name)
                    shown = draw_viewfinder(frame.image, state)
                k = show(shown, args.view_scale)
                if k == ord("q"):
                    break
                if k == ord("d"):
                    debug = not debug
                if k == ord("n") and not armed:
                    trigger, best, armed = PhotoTrigger.from_config(cfg), None, True
            t_end = time.perf_counter()
            timing["wait_for_frame"].append((t_got - t_loop) * 1000)
            timing["pose"].append((t_posed - t_got) * 1000)
            timing["draw_and_show"].append((t_end - t_posed) * 1000)
            timing["whole_loop"].append((t_end - t_loop) * 1000)

    if windowed:
        cv2.destroyAllWindows()
    elapsed = time.monotonic() - t_wall_start
    loop = timing["whole_loop"]
    rate = f"loop rate ~{1000 / median_ms(loop):.1f} fps" if loop and median_ms(loop) > 0 else "no full loops"
    print(f"{n_frames} frames in {elapsed:.1f} s incl. start-up ({rate}). Median ms per frame: "
          + ", ".join(f"{k} {median_ms(v)}" for k, v in timing.items())
          + (f"; slowest loop {max(loop):.0f} ms" if loop else ""))

    if not photos:
        if trigger.t_first_detection is None:
            print("No person was detected, so no photo was taken.")
        else:
            print("Quit without a photo.")
        return 1
    print(f"{len(photos)} photo(s) taken this run.")
    return 0


def report(photo: Path, info: dict, timeout: bool) -> None:
    kind = ("TIMEOUT - saved the best frame seen" if timeout
            else "GOOD - standing, whole body in view, facing the camera")
    print(f"{kind}: {photo.relative_to(PROJECT_ROOT)}")
    print(f"  {info['seconds_detection_to_photo']:.1f} s from first detection to the photo; "
          f"body score {info['body_score']:.2f} / 8")


if __name__ == "__main__":
    sys.exit(main())
