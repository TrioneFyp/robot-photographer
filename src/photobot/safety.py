"""Safety gate: the LAST step before any command reaches the robot. It can only reduce or zero a command.

Role in the pipeline: one small, separate place to audit. Whatever the controller and state machine decide
(including bugs in them), this gate is applied afterwards, every loop, with its own checks (guide 6.3):
  1. e-stop latched                                  -> zero (until a human releases it)
  2. newest frame older than safety.stale_frame_s    -> zero (we would be reacting to the past)
  3. state LOST_STOP / CAPTURE / DONE / FAIL         -> zero
  4. person missing > safety.lost_timeout_s while tracking -> zero (belt and braces with the state machine)
  5. LiDAR on and an obstacle closer than lidar_stop_m in front -> no forward motion
  6. caps: |linear| <= max_lin, |angular| <= max_ang; NaN / infinity -> zero
It returns the safe command and the names of the rules that fired (logged and shown on screen).
"""

from __future__ import annotations

import math
from typing import Optional

from photobot.types import Command

STOPPED_STATES = {"LOST_STOP", "CAPTURE", "DONE", "FAIL"}
TRACKING_STATES = {"SERVO", "HOLD", "CAPTURE"}


class SafetyGate:
    def __init__(self, safety_cfg, control_cfg) -> None:
        self.s = safety_cfg
        self.max_lin = control_cfg.max_lin
        self.max_ang = control_cfg.max_ang
        self.estop_latched = False

    # The e-stop key toggles: first press latches (robot stops and stays stopped), second press releases.
    def toggle_estop(self) -> bool:
        self.estop_latched = not self.estop_latched
        return self.estop_latched

    def filter(self, cmd: Command, state: Optional[str], frame_age_s: float, missing_s: float,
               lidar_front_m: Optional[float] = None) -> tuple[Command, list[str]]:
        fired: list[str] = []
        lin, ang = cmd.linear, cmd.angular

        if not (math.isfinite(lin) and math.isfinite(ang)):
            lin, ang = 0.0, 0.0
            fired.append("non-finite command")
        if self.estop_latched:
            fired.append("E-STOP")
        if not math.isfinite(frame_age_s) or frame_age_s > self.s.stale_frame_s:
            fired.append(f"stale frame ({frame_age_s:.2f} s)")
        if state is None or state in STOPPED_STATES:
            fired.append(f"state {state}")
        if state in TRACKING_STATES and missing_s > self.s.lost_timeout_s:
            fired.append(f"person missing {missing_s:.2f} s")
        if fired and fired != ["non-finite command"]:
            return Command.stop("SAFETY: " + ", ".join(fired)), fired

        if self.s.lidar_enabled and lidar_front_m is not None and lidar_front_m < self.s.lidar_stop_m and lin > 0:
            lin = 0.0
            fired.append(f"obstacle {lidar_front_m:.2f} m")
        if abs(lin) > self.max_lin or abs(ang) > self.max_ang:
            lin = max(-self.max_lin, min(self.max_lin, lin))
            ang = max(-self.max_ang, min(self.max_ang, ang))
            fired.append("speed cap")
        reason = cmd.reason + (" | SAFETY: " + ", ".join(fired) if fired else "")
        return Command(lin, ang, reason), fired
