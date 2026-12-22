"""Shared dataclasses passed between modules.

Role in the pipeline: the common vocabulary every module speaks, so modules stay independent of each other.
Each type is added in the phase that first needs it (guide §2.2): Frame (Phase 1), Landmarks (Phase 2),
Measurement (Phase 3), FramingResult (Phase 4), Command and StateInfo (Phase 6).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Frame:
    """One camera image and when it was captured.

    image:     H x W x 3 array of uint8, in OpenCV's BGR colour order (not RGB).
    t_capture: clock time (seconds, same clock as the rest of the program) when the frame arrived.
               Used to compute frame age: if a frame is old, the robot would be reacting to the past.
    index:     frame number from the source. For live sources gaps in the numbers are frames we dropped
               on purpose because a newer one had already arrived.
    """

    image: np.ndarray
    t_capture: float
    index: int


# MediaPipe Pose landmark indices used by this project (checked against the official landmark list).
NOSE = 0
LEFT_EYE, RIGHT_EYE = 2, 5
LEFT_EAR, RIGHT_EAR = 7, 8
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_ELBOW, RIGHT_ELBOW = 13, 14
LEFT_WRIST, RIGHT_WRIST = 15, 16
LEFT_HIP, RIGHT_HIP = 23, 24
LEFT_KNEE, RIGHT_KNEE = 25, 26
LEFT_ANKLE, RIGHT_ANKLE = 27, 28
LEFT_HEEL, RIGHT_HEEL = 29, 30
LEFT_FOOT_INDEX, RIGHT_FOOT_INDEX = 31, 32
N_LANDMARKS = 33


@dataclass(frozen=True)
class Landmarks:
    """The 33 body points MediaPipe found in one frame (or none).

    points:   33 x 4 array; columns are x, y (normalised: 0..1 of image width / height, measured from the
              top-left corner; values outside 0..1 mean the model thinks the point is OUTSIDE the image),
              z (depth relative to the hips, rough) and visibility (0..1: how likely the point is visible,
              i.e. not hidden or out of frame).
    detected: False when no person was found; points is then all zeros.
    """

    points: np.ndarray
    detected: bool

    @staticmethod
    def none() -> "Landmarks":
        return Landmarks(points=np.zeros((N_LANDMARKS, 4), dtype=np.float32), detected=False)


@dataclass(frozen=True)
class Measurement:
    """The few numbers the framing score needs, taken from one frame's landmarks (Phase 3).

    All positions are normalised image coordinates (0..1), y growing DOWNWARDS.
    detected:      True only if MediaPipe found a person AND the pose makes physical sense (see
                   measure.plausibility). False means "no usable person": the robot must treat it as lost.
    reject_reason: why a detection MediaPipe reported was not accepted ("" when accepted or nobody found).
    y_top:         estimated top of the head (no landmark exists there; see measure.head_top_y).
    y_bottom:      lowest foot point (full body) or hip line (upper body).
    h:             y_bottom - y_top, the subject's height as a fraction of the image height.
    h_reliable:    False when the bottom of the body is cut or hidden: h is then only a guess (too small).
    x_c:           body centre: mean x of shoulders and hips.
    n_cut:         number of cut-off parts; cut_parts names them (for the overlay and the log).
    facing_ratio:  shoulder width / torso height in pixels, SIGNED (measure.facing_ratio): about +0.6 facing the
                   camera, near 0 turned sideways, negative with the back to the camera.
    distance_m:    rough distance to the person, filled in from Phase 5; None until then.
    """

    detected: bool
    y_top: float = 0.0
    y_bottom: float = 0.0
    h: float = 0.0
    x_c: float = 0.0
    n_cut: int = 0
    cut_parts: tuple[str, ...] = ()
    h_reliable: bool = False
    reject_reason: str = ""
    facing_ratio: float = 0.0
    distance_m: float | None = None


@dataclass(frozen=True)
class FramingResult:
    """How well the person is framed in one frame, and what to do about it (Phase 4).

    score:       weighted badness, lower is better (0 = perfect); inf when nobody is in view.
    size_err:    (h - h_target) / h_target: negative = too small (too far), positive = too big (too close).
    x_err:       x_c - x_target (fraction of the image width): negative = person LEFT of where they should be.
    x_target:    where the body centre should be: the locked third line (1/3 or 2/3) or 0.5 for "center".
    n_cut:       number of cut-off parts (from the Measurement).
    good:        size, position and cuts all within tolerance on THIS frame.
    good_streak: good frames in a row, including this one (0 after any bad frame).
    advice:      what the ROBOT should do next, in words (also shown on screen).
    """

    score: float
    size_err: float
    x_err: float
    x_target: float
    n_cut: int
    good: bool
    good_streak: int
    advice: str


@dataclass(frozen=True)
class Command:
    """A velocity command for the robot base (ROS convention, Phase 6).

    linear:  m/s, positive = forward.
    angular: rad/s, positive = counter-clockwise seen from above = TURN LEFT.
    reason:  why this command was chosen, in words (logged and shown on screen).
    """

    linear: float
    angular: float
    reason: str = ""

    @staticmethod
    def stop(reason: str) -> "Command":
        return Command(0.0, 0.0, reason)


@dataclass(frozen=True)
class StateInfo:
    """Which state the state machine is in, since when (clock time, s), and why it got there."""

    state: str
    entered_at: float
    note: str = ""
