"""Viewfinder: a phone-camera-style live view for taking photos (display only).

Role in the pipeline: shows the humans what the camera sees and what the photo rule is waiting for, in the
familiar look of a phone camera app: thirds grid, a focus box around the person, a hint at the top, a shutter
ring at the bottom that fills up while good frames are counted, a white flash and a short review of the photo
when it is taken, and a thumbnail of the last photo. Nothing here changes a decision; every function draws on
a copy or on the image it is given. The detailed debug view (skeleton, numbers) stays in overlay.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from photobot.types import Landmarks

WHITE = (255, 255, 255)
YELLOW = (0, 215, 255)
GREEN = (0, 220, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX
# Like a phone, the controls sit in bars ABOVE and BELOW the camera picture, never on top of it: the feet at the
# bottom edge are exactly what the photo rule checks, so nothing may hide them.
BAR_H = 70           # height of the bottom bar (shutter ring, thumbnail) in pixels
TOP_H = 36           # height of the top bar (hint, timer)
BAR_COLOUR = (25, 25, 25)


@dataclass
class ViewState:
    """Everything the viewfinder shows besides the image itself."""

    hint: str                                   # message at the top, e.g. "Please face the camera"
    timer_s: Optional[float] = None             # seconds left before the 30 s timeout (None = not started)
    progress: float = 0.0                       # 0..1: good frames counted so far (fills the shutter ring)
    settling_left: Optional[float] = None       # seconds to the shot while holding still (ring turns green)
    box: Optional[tuple[int, int, int, int]] = None   # person focus box (x1, y1, x2, y2) in pixels
    box_colour: tuple[int, int, int] = WHITE    # white = person seen, yellow = counting, green = about to shoot
    thumbnail: Optional[np.ndarray] = None      # small copy of the last photo (bottom-left)
    n_photos: int = 0
    camera_name: str = ""                       # "webcam" or "robot camera" (bottom-right)


def canvas(image: np.ndarray) -> np.ndarray:
    """The camera picture with an empty dark bar above (TOP_H) and below (BAR_H): the window layout."""
    H, W = image.shape[:2]
    out = np.empty((TOP_H + H + BAR_H, W, 3), dtype=np.uint8)
    out[:] = BAR_COLOUR
    out[TOP_H:TOP_H + H] = image
    return out


def _text_centre(image: np.ndarray, text: str, cx: int, cy: int, scale: float, colour=WHITE, thick: int = 1) -> None:
    (w, h), _ = cv2.getTextSize(text, FONT, scale, thick)
    cv2.putText(image, text, (cx - w // 2, cy + h // 2), FONT, scale, colour, thick, cv2.LINE_AA)


def person_box(landmarks: Landmarks, width: int, height: int,
               min_visibility: float = 0.5) -> Optional[tuple[int, int, int, int]]:
    """Box around the visible body points, padded like a phone's face box; None if nobody is seen.

    The highest landmarks are the eyes and ears, so the top gets extra room for the rest of the head.
    """
    if not landmarks.detected:
        return None
    pts = landmarks.points[landmarks.points[:, 3] >= min_visibility]
    if len(pts) < 2:
        return None
    x1, x2 = float(pts[:, 0].min()), float(pts[:, 0].max())
    y1, y2 = float(pts[:, 1].min()), float(pts[:, 1].max())
    pad = 0.06 * (y2 - y1)
    x1, x2, y1, y2 = x1 - pad, x2 + pad, y1 - 1.3 * pad, y2 + pad
    clip = lambda v, hi: int(round(min(max(v, 0.0), 1.0) * (hi - 1)))  # noqa: E731
    return clip(x1, width), clip(y1, height), clip(x2, width), clip(y2, height)


def _corner_box(image: np.ndarray, box: tuple[int, int, int, int], colour) -> None:
    """Only the four corners of the box, like a phone's focus frame."""
    x1, y1, x2, y2 = box
    L = max(10, min(x2 - x1, y2 - y1) // 5)
    for (x, y, dx, dy) in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
        cv2.line(image, (x, y), (x + dx * L, y), colour, 2, cv2.LINE_AA)
        cv2.line(image, (x, y), (x, y + dy * L), colour, 2, cv2.LINE_AA)


def draw_viewfinder(image: np.ndarray, s: ViewState) -> np.ndarray:
    """Return a new, taller image: bar with hint + timer, the camera picture (thirds grid, focus box), and a bar
    with thumbnail + shutter ring. The input image is not changed."""
    picture = image.copy()
    H, W = picture.shape[:2]

    # thirds grid (thin, faint) - the same lines the framing score uses
    grid = picture.copy()
    for k in (1, 2):
        cv2.line(grid, (k * W // 3, 0), (k * W // 3, H), WHITE, 1)
        cv2.line(grid, (0, k * H // 3), (W, k * H // 3), WHITE, 1)
    picture = cv2.addWeighted(grid, 0.35, picture, 0.65, 0)
    if s.box is not None:
        _corner_box(picture, s.box, s.box_colour)

    view = canvas(picture)
    H = view.shape[0]          # from here on: coordinates in the whole window

    # top bar: hint in the middle, timer on the right
    _text_centre(view, s.hint, W // 2, TOP_H // 2, 0.6)
    if s.timer_s is not None:
        t = f"0:{int(np.ceil(s.timer_s)):02d}"
        (tw, _), _ = cv2.getTextSize(t, FONT, 0.55, 1)
        cv2.putText(view, t, (W - tw - 10, TOP_H // 2 + 6), FONT, 0.55, WHITE, 1, cv2.LINE_AA)

    # bottom bar: thumbnail left, shutter ring centre, camera name right
    cx, cy, r = W // 2, H - BAR_H // 2, BAR_H // 2 - 8
    cv2.circle(view, (cx, cy), r, WHITE, 2, cv2.LINE_AA)
    if s.settling_left is not None:
        cv2.circle(view, (cx, cy), r - 5, GREEN, -1, cv2.LINE_AA)
        _text_centre(view, f"{s.settling_left:.1f}", cx, cy, 0.55, WHITE, 2)
    elif s.progress > 0:
        cv2.ellipse(view, (cx, cy), (r - 4, r - 4), -90, 0, 360 * min(s.progress, 1.0), YELLOW, 5, cv2.LINE_AA)
    else:
        cv2.circle(view, (cx, cy), r - 6, (200, 200, 200), -1, cv2.LINE_AA)

    if s.thumbnail is not None:
        th, tw = s.thumbnail.shape[:2]
        y0, x0 = H - BAR_H + (BAR_H - th) // 2, 12
        view[y0:y0 + th, x0:x0 + tw] = s.thumbnail
        cv2.rectangle(view, (x0 - 1, y0 - 1), (x0 + tw, y0 + th), WHITE, 1)
        cv2.putText(view, str(s.n_photos), (x0 + tw + 8, y0 + th), FONT, 0.5, WHITE, 1, cv2.LINE_AA)
    if s.camera_name:
        (nw, _), _ = cv2.getTextSize(s.camera_name, FONT, 0.45, 1)
        cv2.putText(view, s.camera_name, (W - nw - 12, H - BAR_H // 2 + 5), FONT, 0.45, WHITE, 1, cv2.LINE_AA)
    return view


def make_thumbnail(photo: np.ndarray, height: int = BAR_H - 16) -> np.ndarray:
    """Small copy of a photo for the bottom-left corner (keeps the aspect ratio)."""
    h, w = photo.shape[:2]
    return cv2.resize(photo, (max(1, round(w * height / h)), height), interpolation=cv2.INTER_AREA)


def flash_frames(photo: np.ndarray, steps: int = 6) -> list[np.ndarray]:
    """The shutter flash (window layout): the picture goes white and fades back to the photo over `steps` frames."""
    white = np.full_like(photo, 255)
    return [canvas(cv2.addWeighted(white, 1 - i / steps, photo, i / steps, 0)) for i in range(steps + 1)]


def review_frame(photo: np.ndarray, lines: list[str], good: bool) -> np.ndarray:
    """The photo just taken (window layout), slightly smaller, with a coloured frame (green = good photo,
    yellow = timeout) and captions in the bottom bar."""
    H, W = photo.shape[:2]
    out = canvas(np.full_like(photo, BAR_COLOUR[0]))
    small = cv2.resize(photo, (int(W * 0.85), int(H * 0.85)), interpolation=cv2.INTER_AREA)
    y0, x0 = TOP_H + (H - small.shape[0]) // 2, (W - small.shape[1]) // 2
    out[y0:y0 + small.shape[0], x0:x0 + small.shape[1]] = small
    cv2.rectangle(out, (x0 - 2, y0 - 2), (x0 + small.shape[1] + 1, y0 + small.shape[0] + 1),
                  GREEN if good else YELLOW, 3)
    for i, text in enumerate(lines):
        _text_centre(out, text, W // 2, TOP_H + H + 20 + 24 * i, 0.55)
    return out
