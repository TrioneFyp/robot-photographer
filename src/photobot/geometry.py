"""Robot camera geometry (Phase 10): where a standing person appears in the picture of a low, tilted camera.

Role in the pipeline: planning only (no per-frame use). Answers "how far away must a person stand to fit head to
feet?", "what distance gives the target size?" and "how much is the camera tilted?".

Model (side view): the camera is `cam_h` metres above the floor, its optical axis tilted UP by `pitch` radians.
A point straight ahead at distance d (along the floor) and height z is, in camera coordinates,
    forward  Zc = cos(pitch)·d + sin(pitch)·(z − cam_h)
    down     Yc = sin(pitch)·d − cos(pitch)·(z − cam_h)
and lands on image row  v = fy·Yc/Zc + cy  (pixels; 0 = top). Same model as sim.PinholeCamera.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class CameraGeometry:
    cam_h: float          # metres above the floor (lens centre)
    pitch: float          # radians, + = tilted UP
    fy: float             # focal length in pixels
    cy: float             # optical centre row in pixels
    height_px: int        # image height in pixels

    def row(self, distance: float, z: float) -> float:
        """Normalised image row (0 = top, 1 = bottom) of a point `distance` m ahead and `z` m above the floor."""
        c, s = math.cos(self.pitch), math.sin(self.pitch)
        zc = c * distance + s * (z - self.cam_h)
        yc = s * distance - c * (z - self.cam_h)
        if zc <= 0:
            return math.nan
        return (self.fy * yc / zc + self.cy) / self.height_px

    def person(self, distance: float, person_h: float, feet_z: float = 0.02) -> tuple[float, float, float]:
        """(y_top, y_bottom, h) of a standing person: head top at person_h, feet (toes / heels) at ~2 cm."""
        top, bottom = self.row(distance, person_h), self.row(distance, feet_z)
        return top, bottom, bottom - top


def tilt_from_row(v_px: float, cy: float, fy: float) -> float:
    """Camera pitch (radians, + = up) from the image row of a mark at the CAMERA'S OWN HEIGHT far ahead.
    A camera tilted up sees that mark BELOW the centre: v > cy -> positive pitch."""
    return math.atan2(v_px - cy, fy)


def fits(g: CameraGeometry, distance: float, person_h: float, margin_top: float, margin_bottom: float) -> bool:
    top, bottom, _ = g.person(distance, person_h)
    return top >= margin_top and bottom <= 1 - margin_bottom


def min_fit_distance(g: CameraGeometry, person_h: float, margin_top: float, margin_bottom: float,
                     d_max: float = 15.0, step: float = 0.01) -> Optional[float]:
    """Closest distance at which the whole person fits inside the margins (None if not even at d_max)."""
    d = 0.3
    while d <= d_max:
        if fits(g, d, person_h, margin_top, margin_bottom):
            return round(d, 2)
        d += step
    return None


def distance_for_height(g: CameraGeometry, person_h: float, target_h: float, d_min: float = 0.3,
                        d_max: float = 15.0) -> Optional[float]:
    """Distance at which the person's apparent height equals target_h (h shrinks with distance: bisection)."""
    lo, hi = d_min, d_max
    if not (g.person(lo, person_h)[2] >= target_h >= g.person(hi, person_h)[2]):
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        if g.person(mid, person_h)[2] > target_h:
            lo = mid
        else:
            hi = mid
    return round((lo + hi) / 2, 3)
