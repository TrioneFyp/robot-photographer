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
