"""Framing score and advice: how badly framed is the person, and what should the robot do about it?

Role in the pipeline: takes the (smoothed) Measurement from measure.py and produces a FramingResult: one score
(lower is better), the two errors the controller will steer on (size and horizontal position), a "good" flag
with a streak counter (capture needs N good frames in a row), and advice in words for the screen and the log.

Directions are always from the ROBOT's point of view (camera image not mirrored): a person on the left of the
picture is on the robot's left, so "turn left" brings them towards the middle of the picture.

Pure logic: no camera, no MediaPipe; tested with hand-made Measurements (tests/test_framing.py).
"""

from __future__ import annotations

import math
from typing import Optional

from photobot.types import FramingResult, Measurement

THIRDS = (1 / 3, 2 / 3)

# Every advice the program can give, in priority order (see `advice`). Phrases are plain ASCII on purpose:
# OpenCV's built-in fonts cannot draw characters such as an em dash.
SEARCHING = "searching"
TOO_CLOSE = "too close - back up"
TURN_LEFT, TURN_RIGHT = "turn left", "turn right"
MOVE_CLOSER, BACK_UP = "move closer", "back up"
BACK_UP_A_LITTLE = "back up a little"
TURN_SLIGHTLY_LEFT, TURN_SLIGHTLY_RIGHT = "turn slightly left", "turn slightly right"
FACE_CAMERA = "please face the camera"     # the only advice for the PERSON, not the robot: driving cannot fix it
GOOD = "good - hold"
ALL_ADVICE = (SEARCHING, TOO_CLOSE, TURN_LEFT, TURN_RIGHT, MOVE_CLOSER, BACK_UP, BACK_UP_A_LITTLE,
              TURN_SLIGHTLY_LEFT, TURN_SLIGHTLY_RIGHT, FACE_CAMERA, GOOD)

HEAD_PARTS = {"head top"}
BOTTOM_PARTS = {"left foot", "right foot", "left hip", "right hip"}   # feet (full body) or hips (upper body)


def advice_kind(text: str) -> str:
    """The advice without its details, e.g. "good - hold (3/10)" -> "good - hold". Used by the regression test."""
    return text.split(" (")[0]


def target_height(framing_cfg) -> float:
    """h* for the current mode: target_h (full body) or target_h_upper (upper body)."""
    return framing_cfg.target_h_upper if framing_cfg.mode == "upper_body" else framing_cfg.target_h


def nearest_third(x_c: float) -> float:
    """The third line (1/3 or 2/3 of the width) closest to the body centre; a person exactly in the middle -> 2/3."""
    return THIRDS[0] if x_c < 0.5 else THIRDS[1]


def size_error(h: float, h_target: float) -> float:
    """(h - h*) / h*: -0.2 means the person is 20 % smaller than wanted (too far away)."""
    return (h - h_target) / h_target


def framing_score(size_err: float, x_err: float, n_cut: int, weights) -> float:
    """S = w_size * |size_err| + w_x * |x_err| + w_cut * n_cut. Lower is better; 0 is perfect."""
    return weights.size * abs(size_err) + weights.x * abs(x_err) + weights.cut * n_cut


def is_facing(m: Measurement, framing_cfg) -> bool:
    """Facing the camera: signed shoulder/torso ratio at least facing_min_ratio (side-on ~0, back turned < 0)."""
    return m.facing_ratio >= framing_cfg.facing_min_ratio


def is_good(size_err: float, x_err: float, n_cut: int, framing_cfg, facing: bool = True) -> bool:
    """Good framing: size and position within tolerance, nothing cut off, and the person faces the camera."""
    return (abs(size_err) < framing_cfg.good_size_tol and abs(x_err) < framing_cfg.good_x_tol and n_cut == 0
            and facing)


def advice(m: Measurement, size_err: float, x_err: float, good: bool, good_streak: int, framing_cfg,
           turn_first_threshold: float) -> str:
    """What the robot should do, as words. The FIRST matching rule wins:

    1. nobody                                     -> "searching"
    2. head top AND bottom (feet / hips) cut      -> "too close - back up"   (only part of the body fits)
    3. |x_err| > turn_first_threshold             -> "turn left" / "turn right"   (turn before driving)
    4. size clearly wrong (and h is trustworthy)  -> "move closer" / "back up"
    5. anything still cut (e.g. feet just at the edge, size fine) -> "back up a little (<parts> cut)"
    6. small x error                              -> "turn slightly left" / "turn slightly right"
    7. framing fine but turned sideways / away    -> "please face the camera"   (for the person)
    8. otherwise (good)                           -> "good - hold (k/N)"
    Rule 4 is skipped when h is unreliable: with the feet cut, h is too small, so "move closer" would be wrong.
    """
    if not m.detected:
        return SEARCHING
    cut = set(m.cut_parts)
    if cut & HEAD_PARTS and cut & BOTTOM_PARTS:
        return TOO_CLOSE
    if abs(x_err) > turn_first_threshold:
        return TURN_LEFT if x_err < 0 else TURN_RIGHT
    if m.h_reliable and abs(size_err) >= framing_cfg.good_size_tol:
        return MOVE_CLOSER if size_err < 0 else BACK_UP
    if cut:
        return f"{BACK_UP_A_LITTLE} ({', '.join(m.cut_parts)} cut)"
    if abs(x_err) >= framing_cfg.good_x_tol:
        return TURN_SLIGHTLY_LEFT if x_err < 0 else TURN_SLIGHTLY_RIGHT
    if not is_facing(m, framing_cfg):
        return FACE_CAMERA
    return f"{GOOD} ({min(good_streak, framing_cfg.good_frames)}/{framing_cfg.good_frames})"


class FramingScorer:
    """Scores frame after frame. Remembers two things between frames:

    - the locked third line: chosen ONCE (the first time a person is seen after `reset`) and kept, so a person
      near the middle does not make the target jump between 1/3 and 2/3 (and the robot swing back and forth);
    - the good-frame streak: consecutive good frames; any BAD frame sets it back to 0. A frame with nobody
      detected neither counts nor resets it: one missed detection is "no information", not "bad framing"
      (Phase 6 finding: MediaPipe misses ~3 % of frames, which kept breaking the streak). Losing the person for
      longer is the state machine's job: it calls `reset_streak()` when it enters LOST_STOP.
    Call `reset()` when a new attempt starts (the state machine does this when it starts servoing, Phase 6).
    """

    def __init__(self, framing_cfg, turn_first_threshold: float) -> None:
        self.cfg = framing_cfg
        self.turn_first_threshold = turn_first_threshold
        self.x_target: Optional[float] = None
        self.good_streak = 0

    def reset(self) -> None:
        self.x_target = None
        self.good_streak = 0

    def reset_streak(self) -> None:
        self.good_streak = 0

    def update(self, m: Measurement) -> FramingResult:
        if not m.detected:   # streak kept as it is (see the class docstring)
            x_t = self.x_target if self.x_target is not None else math.nan
            return FramingResult(score=math.inf, size_err=math.nan, x_err=math.nan, x_target=x_t,
                                 n_cut=0, good=False, good_streak=self.good_streak, advice=SEARCHING)
        if self.x_target is None:
            self.x_target = nearest_third(m.x_c) if self.cfg.x_target == "thirds" else 0.5

        size_err = size_error(m.h, target_height(self.cfg))
        x_err = m.x_c - self.x_target
        good = is_good(size_err, x_err, m.n_cut, self.cfg, is_facing(m, self.cfg))
        self.good_streak = self.good_streak + 1 if good else 0
        return FramingResult(
            score=framing_score(size_err, x_err, m.n_cut, self.cfg.weights),
            size_err=size_err, x_err=x_err, x_target=self.x_target, n_cut=m.n_cut, good=good,
            good_streak=self.good_streak,
            advice=advice(m, size_err, x_err, good, self.good_streak, self.cfg, self.turn_first_threshold))
