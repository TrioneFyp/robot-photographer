"""Measurements from landmarks: head top, feet, subject height h, horizontal centre x_c, cut-off parts.

Role in the pipeline: reduce MediaPipe's 33 points to the few numbers the framing score (Phase 4) needs, and
smooth them over time. Pure functions on a `Landmarks` object plus the framing config: no MediaPipe, no
camera, so every rule can be tested with hand-made points (tests/test_measure.py).

Coordinates are normalised (0..1 of the image width / height, from the top-left corner, y DOWNWARDS).
MediaPipe also predicts points that lie OUTSIDE the picture (values below 0 or above 1, with low visibility);
we use those predictions on purpose to tell that a body part is cut off.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Optional

import numpy as np

from photobot import types as T
from photobot.types import Landmarks, Measurement

FEET = {
    "left foot": (T.LEFT_ANKLE, T.LEFT_HEEL, T.LEFT_FOOT_INDEX),
    "right foot": (T.RIGHT_ANKLE, T.RIGHT_HEEL, T.RIGHT_FOOT_INDEX),
}
ALL_FOOT_POINTS = FEET["left foot"] + FEET["right foot"]
CENTRE_POINTS = (T.LEFT_SHOULDER, T.RIGHT_SHOULDER, T.LEFT_HIP, T.RIGHT_HIP)


# ---------------------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------------------

def _y(lm: Landmarks, i: int) -> float:
    return float(lm.points[i, 1])


def _mid_y(lm: Landmarks, a: int, b: int) -> float:
    return (_y(lm, a) + _y(lm, b)) / 2


def _visible(lm: Landmarks, i: int, min_visibility: float) -> bool:
    return float(lm.points[i, 3]) >= min_visibility


def _inside(x: float, y: float, margin: float, margin_bottom: float) -> bool:
    """True if (x, y) is at least `margin` from the top, left and right edges and `margin_bottom` from the bottom.

    The bottom has its own value because the low robot camera puts people's feet near the bottom edge.
    """
    return margin <= x <= 1 - margin and margin <= y <= 1 - margin_bottom


# ---------------------------------------------------------------------------------------------------
# The measurements
# ---------------------------------------------------------------------------------------------------

def head_top_y(lm: Landmarks, head_top_k: float) -> float:
    """Estimated top of the head: nose_y - k * (shoulder_mid_y - nose_y).

    MediaPipe has no point on the top of the head, so we use the nose-to-shoulder distance as a ruler: it grows
    and shrinks with the person's size in the picture, and the crown sits about k of that distance above the
    nose. Uses the PREDICTED nose position even when its visibility is low, so a head above the picture
    gives a y_top below 0 (and is then reported as cut).
    """
    nose = _y(lm, T.NOSE)
    return nose - head_top_k * (_mid_y(lm, T.LEFT_SHOULDER, T.RIGHT_SHOULDER) - nose)


def bottom_y(lm: Landmarks, mode: str, min_visibility: float) -> tuple[float, bool]:
    """Lowest point of the body we frame, and whether it is trustworthy: (y_bottom, reliable).

    full_body:  the largest y of the ankle / heel / toe points that are visible enough. If no foot point is
                visible (feet below the picture or hidden), fall back to MediaPipe's predicted feet position
                and mark it unreliable: the true body may be taller, so h is then only a lower bound.
    upper_body: mean y of the two hips; unreliable if either hip is not visible.
    Also unreliable if MediaPipe predicts any of these points BELOW the picture (y > 1): part of the body is
    then outside, so the lowest visible point is not the real bottom.
    Note: a point inside the picture but within the bottom MARGIN is still measured correctly, so it does not
    make h unreliable (the margin is about how the photo looks, not about measuring; Phase 5 finding).
    """
    if mode == "upper_body":
        hips = (T.LEFT_HIP, T.RIGHT_HIP)
        reliable = all(_visible(lm, i, min_visibility) and _y(lm, i) <= 1.0 for i in hips)
        return _mid_y(lm, *hips), reliable
    visible = [i for i in ALL_FOOT_POINTS if _visible(lm, i, min_visibility)]
    if visible:
        all_inside = all(_y(lm, i) <= 1.0 for i in ALL_FOOT_POINTS)
        return max(_y(lm, i) for i in visible), all_inside
    return max(_y(lm, i) for i in ALL_FOOT_POINTS), False


def centre_x(lm: Landmarks) -> float:
    """Body centre x: mean x of both shoulders and both hips (steadier than the nose, which moves with the head)."""
    return float(np.mean(lm.points[list(CENTRE_POINTS), 0]))


def facing_ratio(lm: Landmarks, aspect: float) -> float:
    """Signed shoulder width / torso height, both in PIXELS: tells whether the person faces the camera.

        ratio = (x_left_shoulder - x_right_shoulder) * aspect / (hip_mid_y - shoulder_mid_y)

    `aspect` = image width / height (640 / 480 = 4/3) turns normalised x and y into the same pixel units.
    Facing the camera the person's LEFT shoulder is on the image's RIGHT, so the ratio is positive (0.61 on our
    3 m clip). Turning by an angle t shrinks the visible shoulder width by cos(t): side-on the two shoulders are
    one behind the other and the ratio is near 0. With the back to the camera left and right swap: negative.
    Dividing by the torso height makes it independent of distance (both shrink together). Uses predicted
    positions, even of a shoulder hidden behind the body. 0 if the torso has no height (degenerate pose).
    """
    torso = _mid_y(lm, T.LEFT_HIP, T.RIGHT_HIP) - _mid_y(lm, T.LEFT_SHOULDER, T.RIGHT_SHOULDER)
    if torso <= 0:
        return 0.0
    return float(lm.points[T.LEFT_SHOULDER, 0] - lm.points[T.RIGHT_SHOULDER, 0]) * aspect / torso


def cut_parts(lm: Landmarks, mode: str, head_top_k: float, margin: float, margin_bottom: float,
              min_visibility: float, sideways: bool = False) -> list[str]:
    """Names of the key body parts that are cut off (too close to / beyond the edge) or not visible.

    Checked parts (guide Phase 3): head top, both shoulders, and both feet (full body) or both hips (upper body).
    "Outside the margins" = closer than `margin` to the top / left / right edge or `margin_bottom` to the bottom.
    - head top:  the estimated head-top point (nose x, y_top) is outside the margins, or the nose is not visible.
    - shoulder:  outside the margins or not visible.
    - foot:      ANY of its three points (ankle, heel, toe) is outside the margins, or NONE of them is visible.
                 (One hidden point is normal: from the front the heel is often behind the toes.)
    - hip:       (upper body only) outside the margins or not visible.
    When the person stands `sideways`, the far shoulder / hip is hidden BEHIND the body, not cut: then a shoulder
    or hip counts as cut only if it is outside the margins.
    """
    pts = lm.points
    cut: list[str] = []

    if not (_inside(float(pts[T.NOSE, 0]), head_top_y(lm, head_top_k), margin, margin_bottom)
            and _visible(lm, T.NOSE, min_visibility)):
        cut.append("head top")

    singles = [("left shoulder", T.LEFT_SHOULDER), ("right shoulder", T.RIGHT_SHOULDER)]
    if mode == "upper_body":
        singles += [("left hip", T.LEFT_HIP), ("right hip", T.RIGHT_HIP)]
    for name, i in singles:
        inside = _inside(float(pts[i, 0]), float(pts[i, 1]), margin, margin_bottom)
        if not inside or not (sideways or _visible(lm, i, min_visibility)):
            cut.append(name)

    if mode == "full_body":
        for name, idx in FEET.items():
            all_inside = all(_inside(float(pts[i, 0]), float(pts[i, 1]), margin, margin_bottom) for i in idx)
            any_visible = any(_visible(lm, i, min_visibility) for i in idx)
            if not (all_inside and any_visible):
                cut.append(name)
    return cut


def plausibility(lm: Landmarks, mode: str, min_visibility: float, sideways: bool = False) -> str:
    """Return "" if the detection looks like a real upright person, otherwise the reason it does not.

    Why: MediaPipe can be confidently wrong. Very close to the camera it has reported a "person" made of an
    arm (Phase 2 finding), and it drew a full skeleton on someone sitting curled up (capture live test 1).
    A wrong person would make the robot drive towards nothing, so such detections count as "no person"
    and the lost-person stop applies. Deliberately weak checks: a real person who is too close or partly cut
    must still pass, so that the robot can be told to back up.
      1. both shoulders visible (the body's anchor; without them every other number is guesswork) - or, for a
         person standing sideways, at least one (the far shoulder is hidden behind the body);
      2. head above shoulders, shoulders above hips (upright, not upside down);
      3. full body only: hips above the feet.
    Sitting is NOT rejected here: it is a real person. The photo rule (capture.standing_upright) handles it.
    """
    seen = [_visible(lm, i, min_visibility) for i in (T.LEFT_SHOULDER, T.RIGHT_SHOULDER)]
    if not (any(seen) if sideways else all(seen)):
        return "shoulders not visible"
    nose = _y(lm, T.NOSE)
    shoulders = _mid_y(lm, T.LEFT_SHOULDER, T.RIGHT_SHOULDER)
    hips = _mid_y(lm, T.LEFT_HIP, T.RIGHT_HIP)
    if not nose < shoulders < hips:
        return "body not upright (head-shoulders-hips order wrong)"
    if mode == "full_body" and not hips < max(_y(lm, i) for i in ALL_FOOT_POINTS):
        return "feet above the hips"
    return ""


def measure(lm: Landmarks, framing_cfg, aspect: float = 640 / 480) -> Measurement:
    """All measurements for one frame.

    framing_cfg: config.framing (mode, head_top_k, margins, min_visibility, facing_min_ratio).
    aspect:      image width / height; both our cameras give 640 x 480. Callers with a frame pass the real value.
    """
    if not lm.detected:
        return Measurement(detected=False)
    mode, vis = framing_cfg.mode, framing_cfg.min_visibility
    facing = facing_ratio(lm, aspect)
    sideways = abs(facing) < framing_cfg.facing_min_ratio
    reason = plausibility(lm, mode, vis, sideways)
    if reason:
        return Measurement(detected=False, reject_reason=reason)

    y_top = head_top_y(lm, framing_cfg.head_top_k)
    y_bottom, reliable = bottom_y(lm, mode, vis)
    cut = cut_parts(lm, mode, framing_cfg.head_top_k, framing_cfg.margin, framing_cfg.margin_bottom, vis, sideways)
    return Measurement(detected=True, y_top=y_top, y_bottom=y_bottom, h=y_bottom - y_top, x_c=centre_x(lm),
                       n_cut=len(cut), cut_parts=tuple(cut), h_reliable=reliable, facing_ratio=facing)


# ---------------------------------------------------------------------------------------------------
# Smoothing over time
# ---------------------------------------------------------------------------------------------------

class Smoother:
    """Exponential moving average (EMA) of y_top, y_bottom and x_c:  s_new = alpha * value + (1 - alpha) * s_old.

    Landmarks jitter by a few pixels from frame to frame; without smoothing the robot would twitch. The cost
    is delay: with alpha = 0.5 a sudden change is 50 % through after 1 frame, 75 % after 2, 94 % after 4.
    h is recomputed from the smoothed top and bottom (not smoothed separately) so h = y_bottom - y_top holds.
    Cut parts and h_reliable are NOT smoothed: a cut must be reported on the frame it happens.
    The filter resets when the person is lost, so an old position never leaks into a new detection.
    """

    def __init__(self, alpha: float) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"smoothing alpha must be in (0, 1], got {alpha}")
        self.alpha = alpha
        self._state: Optional[tuple[float, float, float]] = None   # (y_top, y_bottom, x_c)

    def reset(self) -> None:
        self._state = None

    def update(self, m: Measurement) -> Measurement:
        if not m.detected:
            self.reset()
            return m
        new = (m.y_top, m.y_bottom, m.x_c)
        if self._state is None:
            self._state = new                     # first frame: nothing to average with
        else:
            a = self.alpha
            self._state = tuple(a * v + (1 - a) * s for v, s in zip(new, self._state))
        y_top, y_bottom, x_c = self._state
        return replace(m, y_top=y_top, y_bottom=y_bottom, h=y_bottom - y_top, x_c=x_c)
