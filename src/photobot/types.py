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
