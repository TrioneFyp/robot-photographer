"""Capture: decide WHEN to take the photo, and save it.

Role in the pipeline: the last step — produces the required output (a photo per attempt). Contact sheets are
added in Phase 7.

Current rule (team choice 2026-12-17; the robot does not drive yet):
  1. Wait for a person. The 30 s clock (capture.timeout_s) starts at the FIRST detection.
  2. "Good" frame = the whole body is inside the picture and clearly visible (whole_body_visible) AND it looks
     like a person standing upright with the whole head in the picture (standing_upright) AND the person faces
     the camera (facing_camera). The second check was added after live test 1: someone sitting close to the
     camera, hugging their knees, passed the first check because MediaPipe confidently placed all points
     (wrongly) inside the picture. The third was a team request (2026-12-22): no photos of people side-on.
  3. After framing.good_frames good frames in a row (~1 s), wait capture.settle_s more (still good) -> SHOOT.
     Any non-good frame resets the count, so a passing moment cannot trigger the photo.
  4. If 30 s pass without that -> TIMEOUT: the caller saves the best frame seen (body_score), marked "timeout".
Later, the framing score (Phase 4) replaces whole_body_visible and the state machine (Phase 6) owns the states.
"""

from __future__ import annotations

import json
import time
from enum import Enum
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from photobot import types as T
from photobot.measure import facing_ratio
from photobot.types import Landmarks

# Head to feet: if all of these are visible and inside the image, the whole body is in the picture.
REQUIRED_POINTS = (T.NOSE, T.LEFT_SHOULDER, T.RIGHT_SHOULDER, T.LEFT_HIP, T.RIGHT_HIP, T.LEFT_ANKLE, T.RIGHT_ANKLE)


def _ok_points(landmarks: Landmarks, min_visibility: float) -> np.ndarray:
    """Boolean per required point: visible enough AND inside the image (0..1 in x and y)."""
    p = landmarks.points[list(REQUIRED_POINTS)]
    inside = (p[:, 0] >= 0.0) & (p[:, 0] <= 1.0) & (p[:, 1] >= 0.0) & (p[:, 1] <= 1.0)
    return inside & (p[:, 3] >= min_visibility)


def whole_body_visible(landmarks: Landmarks, min_visibility: float) -> bool:
    """True if a person is found and nose, shoulders, hips and ankles are all visible and inside the picture.

    The 5 % framing margin is deliberately NOT applied yet: at 3 m the 34 cm camera puts the feet at y = 0.98,
    so with the margin no photo could ever be taken (see PROGRESS.md, Phase 10 finding).
    """
    return landmarks.detected and bool(_ok_points(landmarks, min_visibility).all())


def _mid_y(landmarks: Landmarks, a: int, b: int) -> float:
    return float((landmarks.points[a, 1] + landmarks.points[b, 1]) / 2)


def standing_upright(landmarks: Landmarks, min_leg_torso_ratio: float, head_top_k: float) -> bool:
    """True if the pose looks like a person standing upright with the whole head in the picture.

    y grows DOWNWARDS in the image. Three checks:
      1. order top to bottom: nose < shoulders < hips < ankles;
      2. legs long enough: (ankle_y - hip_y) >= min_leg_torso_ratio * (hip_y - shoulder_y)
         (standing adult ~1.5; sitting / crouching / a wrong close-up skeleton << 1);
      3. estimated head top inside the picture: nose_y - head_top_k * (shoulder_y - nose_y) >= 0.
    """
    if not landmarks.detected:
        return False
    nose = float(landmarks.points[T.NOSE, 1])
    shoulders = _mid_y(landmarks, T.LEFT_SHOULDER, T.RIGHT_SHOULDER)
    hips = _mid_y(landmarks, T.LEFT_HIP, T.RIGHT_HIP)
    ankles = _mid_y(landmarks, T.LEFT_ANKLE, T.RIGHT_ANKLE)
    if not nose < shoulders < hips < ankles:
        return False
    if ankles - hips < min_leg_torso_ratio * (hips - shoulders):
        return False
    return nose - head_top_k * (shoulders - nose) >= 0.0


def facing_camera(landmarks: Landmarks, facing_min_ratio: float, aspect: float) -> bool:
    """True if the person faces the camera: signed shoulder width / torso height >= facing_min_ratio.

    Same rule as the framing score (measure.facing_ratio): front-on ~0.61, side-on ~0, back turned < 0.
    """
    return landmarks.detected and facing_ratio(landmarks, aspect) >= facing_min_ratio


def body_score(landmarks: Landmarks, min_visibility: float) -> float:
    """How complete the body is: number of good required points (0..7) + mean visibility (0..1) as tie-break.

    Used to pick the best frame when the attempt times out. -1 when no person.
    """
    if not landmarks.detected:
        return -1.0
    vis = landmarks.points[list(REQUIRED_POINTS), 3]
    return float(_ok_points(landmarks, min_visibility).sum()) + float(np.clip(vis, 0, 1).mean())


class Status(str, Enum):
    WAITING = "waiting"      # no person seen yet (the 30 s clock has not started)
    TRACKING = "tracking"    # person seen; counting good frames in a row
    SETTLING = "settling"    # enough good frames; short pause before the photo
    SHOOT = "shoot"          # take the photo now (current frame)
    TIMEOUT = "timeout"      # 30 s passed: save the best frame seen


class PhotoTrigger:
    """Decides when to take the photo. Feed it every frame's landmarks with the frame time (seconds)."""

    def __init__(self, good_frames: int, settle_s: float, timeout_s: float, min_visibility: float,
                 min_leg_torso_ratio: float, head_top_k: float, facing_min_ratio: float, aspect: float) -> None:
        self.good_frames = good_frames
        self.settle_s = settle_s
        self.timeout_s = timeout_s
        self.min_visibility = min_visibility
        self.min_leg_torso_ratio = min_leg_torso_ratio
        self.head_top_k = head_top_k
        self.facing_min_ratio = facing_min_ratio
        self.aspect = aspect                   # image width / height, for the facing ratio
        self.t_first_detection: Optional[float] = None
        self.streak = 0                    # good frames in a row
        self._t_ready: Optional[float] = None
        self.final: Optional[Status] = None

    def update(self, landmarks: Landmarks, t: float) -> Status:
        if self.final is not None:         # decision already made; one photo per attempt
            return self.final
        if landmarks.detected and self.t_first_detection is None:
            self.t_first_detection = t
        if self.t_first_detection is None:
            return Status.WAITING

        if self.is_good(landmarks):
            self.streak += 1
        else:
            self.streak, self._t_ready = 0, None

        status = Status.TRACKING
        if self.streak >= self.good_frames:
            if self._t_ready is None:
                self._t_ready = t          # the moment the streak became long enough
            status = Status.SHOOT if t - self._t_ready >= self.settle_s else Status.SETTLING

        # A photo that is due on the same frame as the timeout still counts as a good photo.
        if status is not Status.SHOOT and t - self.t_first_detection >= self.timeout_s:
            status = Status.TIMEOUT
        if status in (Status.SHOOT, Status.TIMEOUT):
            self.final = status
        return status

    def is_good(self, landmarks: Landmarks) -> bool:
        """A frame that may count towards the photo: whole body visible AND standing upright AND facing us."""
        return (whole_body_visible(landmarks, self.min_visibility)
                and standing_upright(landmarks, self.min_leg_torso_ratio, self.head_top_k)
                and self.is_facing(landmarks))

    def is_facing(self, landmarks: Landmarks) -> bool:
        return facing_camera(landmarks, self.facing_min_ratio, self.aspect)

    @classmethod
    def from_config(cls, cfg) -> "PhotoTrigger":
        return cls(good_frames=cfg.framing.good_frames, settle_s=cfg.capture.settle_s,
                   timeout_s=cfg.capture.timeout_s, min_visibility=cfg.framing.min_visibility,
                   min_leg_torso_ratio=cfg.framing.min_leg_torso_ratio, head_top_k=cfg.framing.head_top_k,
                   facing_min_ratio=cfg.framing.facing_min_ratio, aspect=cfg.camera.width / cfg.camera.height)

    def time_left(self, t: float) -> Optional[float]:
        """Seconds until the timeout, or None before the first detection."""
        if self.t_first_detection is None:
            return None
        return max(0.0, self.timeout_s - (t - self.t_first_detection))

    def settle_left(self, t: float) -> Optional[float]:
        return None if self._t_ready is None else max(0.0, self.settle_s - (t - self._t_ready))


def new_session_dir(root: Path) -> Path:
    """Create sessions/<YYYYmmdd-HHMMSS>/ (adds _2, _3 … if that second already exists)."""
    base = Path(root) / time.strftime("%Y%m%d-%H%M%S")
    path, n = base, 1
    while path.exists():
        n += 1
        path = base.with_name(f"{base.name}_{n}")
    path.mkdir(parents=True)
    return path


def save_photo(session_dir: Path, clean_bgr: np.ndarray, overlay_bgr: np.ndarray, info: dict,
               timeout: bool) -> Path:
    """Write the photo (clean), the overlay version (for the report) and result.json. Returns the photo path."""
    session_dir = Path(session_dir)
    photo = session_dir / ("photo_timeout.jpg" if timeout else "photo.jpg")
    if not cv2.imwrite(str(photo), clean_bgr):
        raise OSError(f"could not write {photo}")
    cv2.imwrite(str(session_dir / "photo_overlay.jpg"), overlay_bgr)
    result = {"mode": "timeout" if timeout else "good", "photo": photo.name, **info}
    (session_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return photo
