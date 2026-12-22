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
    """
    if mode == "upper_body":
        y = _mid_y(lm, T.LEFT_HIP, T.RIGHT_HIP)
        reliable = _visible(lm, T.LEFT_HIP, min_visibility) and _visible(lm, T.RIGHT_HIP, min_visibility)
        return y, reliable
    visible = [i for i in ALL_FOOT_POINTS if _visible(lm, i, min_visibility)]
    if visible:
        return max(_y(lm, i) for i in visible), True
    return max(_y(lm, i) for i in ALL_FOOT_POINTS), False


def centre_x(lm: Landmarks) -> float:
    """Body centre x: mean x of both shoulders and both hips (steadier than the nose, which moves with the head)."""
    return float(np.mean(lm.points[list(CENTRE_POINTS), 0]))


def cut_parts(lm: Landmarks, mode: str, head_top_k: float, margin: float, margin_bottom: float,
              min_visibility: float) -> list[str]:
    """Names of the key body parts that are cut off (too close to / beyond the edge) or not visible.

    Checked parts (guide Phase 3): head top, both shoulders, and both feet (full body) or both hips (upper body).
    "Outside the margins" = closer than `margin` to the top / left / right edge or `margin_bottom` to the bottom.
    - head top:  the estimated head-top point (nose x, y_top) is outside the margins, or the nose is not visible.
    - shoulder:  outside the margins or not visible.
    - foot:      ANY of its three points (ankle, heel, toe) is outside the margins, or NONE of them is visible.
                 (One hidden point is normal: from the front the heel is often behind the toes.)
    - hip:       (upper body only) outside the margins or not visible.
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
        if not (_inside(float(pts[i, 0]), float(pts[i, 1]), margin, margin_bottom)
                and _visible(lm, i, min_visibility)):
            cut.append(name)

    if mode == "full_body":
        for name, idx in FEET.items():
            all_inside = all(_inside(float(pts[i, 0]), float(pts[i, 1]), margin, margin_bottom) for i in idx)
            any_visible = any(_visible(lm, i, min_visibility) for i in idx)
            if not (all_inside and any_visible):
                cut.append(name)
    return cut


def plausibility(lm: Landmarks, mode: str, min_visibility: float) -> str:
    """Return "" if the detection looks like a real upright person, otherwise the reason it does not.

    Why: MediaPipe can be confidently wrong. Very close to the camera it has reported a "person" made of an
    arm (Phase 2 finding), and it drew a full skeleton on someone sitting curled up (capture live test 1).
    A wrong person would make the robot drive towards nothing, so such detections count as "no person"
    and the lost-person stop applies. Deliberately weak checks: a real person who is too close or partly cut
    must still pass, so that the robot can be told to back up.
      1. both shoulders visible (the body's anchor; without them every other number is guesswork);
      2. head above shoulders, shoulders above hips (upright, not upside down);
      3. full body only: hips above the feet.
    Sitting is NOT rejected here: it is a real person. The photo rule (capture.standing_upright) handles it.
    """
    if not (_visible(lm, T.LEFT_SHOULDER, min_visibility) and _visible(lm, T.RIGHT_SHOULDER, min_visibility)):
        return "shoulders not visible"
    nose = _y(lm, T.NOSE)
    shoulders = _mid_y(lm, T.LEFT_SHOULDER, T.RIGHT_SHOULDER)
    hips = _mid_y(lm, T.LEFT_HIP, T.RIGHT_HIP)
    if not nose < shoulders < hips:
        return "body not upright (head-shoulders-hips order wrong)"
    if mode == "full_body" and not hips < max(_y(lm, i) for i in ALL_FOOT_POINTS):
        return "feet above the hips"
    return ""


def measure(lm: Landmarks, framing_cfg) -> Measurement:
    """All measurements for one frame. `framing_cfg` is config.framing (mode, head_top_k, margins, min_visibility)."""
    if not lm.detected:
        return Measurement(detected=False)
    mode, vis = framing_cfg.mode, framing_cfg.min_visibility
    reason = plausibility(lm, mode, vis)
    if reason:
        return Measurement(detected=False, reject_reason=reason)

    y_top = head_top_y(lm, framing_cfg.head_top_k)
    y_bottom, reliable = bottom_y(lm, mode, vis)
    cut = cut_parts(lm, mode, framing_cfg.head_top_k, framing_cfg.margin, framing_cfg.margin_bottom, vis)
    bottom_parts = {"left foot", "right foot"} if mode == "full_body" else {"left hip", "right hip"}
    # A cut bottom means the body may continue past the edge, so h is a lower bound, not a measurement.
    reliable = reliable and not bottom_parts & set(cut)
    return Measurement(detected=True, y_top=y_top, y_bottom=y_bottom, h=y_bottom - y_top, x_c=centre_x(lm),
                       n_cut=len(cut), cut_parts=tuple(cut), h_reliable=reliable)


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
