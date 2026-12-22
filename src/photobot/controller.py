"""Controller: framing errors -> wheel speeds (proportional visual servoing).

Role in the pipeline: called by the state machine while it is in SERVO. Steers by the PICTURE, like parking with
a mirror: the sideways error x_err makes the robot turn, the size error makes it drive forward or back. It never
talks to hardware, and its output still goes through the safety gate.

ROS convention: positive linear = forward; positive angular = counter-clockwise seen from above = TURN LEFT.
A person LEFT of the target (x_err < 0) -> turn left (angular > 0). Too small (size_err < 0) -> forward.
"""

from __future__ import annotations

import math

from photobot.types import Command, FramingResult, Measurement

HEAD_PARTS = {"head top"}
BOTTOM_PARTS = {"left foot", "right foot", "left hip", "right hip"}


def clamp(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


def compute(m: Measurement, r: FramingResult, control_cfg) -> Command:
    """One command from one frame's measurement and framing. Rules in order (guide 6.1, plus one addition):

    1. angular = clamp(-k_ang * x_err / 0.5, max_ang)      x_err / 0.5: error as a fraction of HALF the width
    2. linear  = clamp(-k_lin * size_err, max_lin)
    3. dead-bands: tiny errors -> 0 (no jitter around the target)
    4. |x_err| > turn_first_threshold -> linear = 0        turn first, then drive (keeps the person in view)
    5. head AND feet cut -> linear = -backup_speed         far too close
    6. h unreliable (feet hidden / below the picture) -> never forward: the true size is unknown
    7. (addition) head or feet cut but size looks fine -> back up slowly (-backup_speed / 2), matching the
       advice "back up a little"; otherwise the robot would stop with the feet cut and never reach "good".
    8. (addition, robot 2026-12-22) a non-zero command smaller than min_ang / min_lin is raised to it: the
       Kobuki's wheels do not move below ~12 mm/s, so a small P-command left the robot standing with a small
       error for ever. Zero stays zero (dead-bands decide when to stop); caps still apply afterwards.
    """
    c = control_cfg
    if not m.detected or not (math.isfinite(r.x_err) and math.isfinite(r.size_err)):
        return Command.stop("no person")

    angular = clamp(-c.k_ang * r.x_err / 0.5, c.max_ang)
    linear = clamp(-c.k_lin * r.size_err, c.max_lin)
    reasons = []
    if abs(r.x_err) < c.deadband_x:
        angular = 0.0
    if abs(r.size_err) < c.deadband_size:
        linear = 0.0
    if angular:
        reasons.append("turn left" if angular > 0 else "turn right")
    if abs(r.x_err) > c.turn_first_threshold:
        linear = 0.0
        reasons.append("turn first")

    cut = set(m.cut_parts)
    if cut & HEAD_PARTS and cut & BOTTOM_PARTS:
        linear = -c.backup_speed
        reasons.append("too close: back up")
    else:
        if not m.h_reliable and linear > 0:
            linear = 0.0
            reasons.append("feet not seen: no forward")
        if cut & (HEAD_PARTS | BOTTOM_PARTS) and linear >= 0 and abs(r.x_err) <= c.turn_first_threshold:
            linear = -c.backup_speed / 2
            reasons.append("cut: back up a little")
    if angular and abs(angular) < c.min_ang:
        angular = math.copysign(min(c.min_ang, c.max_ang), angular)
    if linear and abs(linear) < c.min_lin:
        linear = math.copysign(c.min_lin, linear)
    if linear > 0:
        reasons.append("forward")
    elif linear < 0 and not any("back up" in x for x in reasons):
        reasons.append("back")
    return Command(linear, angular, ", ".join(reasons) or "hold")
