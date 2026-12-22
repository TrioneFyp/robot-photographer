"""State machine: what the robot is doing right now, and the command that goes with it.

Role in the pipeline: takes each frame's (smoothed) Measurement and the time, scores the framing, and decides
the state and the desired Command. It never talks to hardware; its command still goes through the safety gate.

States (guide 6.2):
  SEARCH     no person yet: turn on the spot (search_ang) until one is seen confirm_frames times in a row
  SERVO      person seen: steer with the controller towards good framing
  HOLD       framing good: stand still while the good-frame streak builds up
  CAPTURE    streak long enough: stand still capture.settle_s more (no motion blur), then shoot -> DONE
  LOST_STOP  person missing longer than safety.lost_timeout_s: STOP; resume if they come back within
             safety.reacquire_window_s, otherwise FAIL
  DONE       photo taken            FAIL  gave up (nobody found / person lost)

Design choice (deviation from the guide's signature): the state machine owns the FramingScorer, so it can lock
the target third line at the moment it enters SERVO from SEARCH (guide Phase 4: chosen once when SERVO starts).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

from photobot import controller
from photobot.framing import FramingScorer
from photobot.types import Command, FramingResult, Measurement, StateInfo


class State(str, Enum):
    SEARCH = "SEARCH"
    SERVO = "SERVO"
    HOLD = "HOLD"
    CAPTURE = "CAPTURE"
    DONE = "DONE"
    LOST_STOP = "LOST_STOP"
    FAIL = "FAIL"


TRACKING_STATES = {State.SERVO, State.HOLD, State.CAPTURE}                   # "lost person" applies here


@dataclass(frozen=True)
class Decision:
    command: Command          # what the state machine WANTS (before the safety gate)
    info: StateInfo
    framing: FramingResult
    shoot: bool = False       # True on exactly one update: take the photo now


class StateMachine:
    def __init__(self, cfg) -> None:
        """cfg: the whole Config (framing, control, safety and capture sections are used)."""
        self.cfg = cfg
        self.scorer = FramingScorer(cfg.framing, cfg.control.turn_first_threshold)
        self.reset()

    def reset(self) -> None:
        """Start a new attempt (after DONE / FAIL). The first update decides SEARCH or SERVO."""
        self.scorer.reset()
        self.info: Optional[StateInfo] = None
        self.seen_streak = 0                    # frames in a row with a person
        self.last_seen: Optional[float] = None  # time the person was last seen

    @property
    def state(self) -> Optional[State]:
        return State(self.info.state) if self.info else None

    def missing_s(self, now: float) -> float:
        """How long the person has been missing (0 if seen this frame; inf if never seen)."""
        return float("inf") if self.last_seen is None else now - self.last_seen

    def _enter(self, state: State, now: float, note: str) -> None:
        self.info = StateInfo(state.value, now, note)

    def update(self, m: Measurement, now: float) -> Decision:
        cfg = self.cfg
        r = self.scorer.update(m)
        if m.detected:
            self.seen_streak += 1
            self.last_seen = now
        else:
            self.seen_streak = 0

        if self.info is None:
            if m.detected:
                self._enter(State.SERVO, now, "person in view at start")
            else:
                self._enter(State.SEARCH, now, "no person at start")
        state, since = self.state, now - self.info.entered_at
        lost = not m.detected and self.missing_s(now) > cfg.safety.lost_timeout_s
        cmd, shoot = Command.stop(state.value.lower()), False

        if state is State.SEARCH:
            if self.seen_streak >= cfg.control.confirm_frames:
                self.scorer.reset()            # lock the third line NOW, on the frame servoing starts
                r = self.scorer.update(m)
                self._enter(State.SERVO, now, f"person seen {self.seen_streak} frames in a row")
                cmd = Command.stop("person found")
            elif since >= cfg.control.search_timeout_s:
                self._enter(State.FAIL, now, "no one found")
                cmd = Command.stop("no one found")
            else:
                cmd = Command(0.0, cfg.control.search_ang, "searching")

        elif state in TRACKING_STATES and lost:
            self.scorer.reset_streak()          # good frames from before the loss no longer count
            self._enter(State.LOST_STOP, now, f"person missing > {cfg.safety.lost_timeout_s} s")
            cmd = Command.stop("person lost: stop")

        elif state is State.SERVO:
            if not m.detected:
                cmd = Command.stop("person not seen this frame")
            else:
                cmd = controller.compute(m, r, cfg.control)
                # Hysteresis: stop only when the framing is good AND nothing is left to correct (errors inside
                # the controller's dead-bands, which are tighter than the "good" tolerances). Stopping right at
                # the edge of "good" let pixel noise flip good/not good and restart the streak again and again.
                if r.good and cmd.linear == 0.0 and cmd.angular == 0.0:
                    self._enter(State.HOLD, now, "framing good")
                    cmd = Command.stop("good: hold")

        elif state is State.HOLD:
            if m.detected and not r.good:
                self._enter(State.SERVO, now, "framing no longer good")
                cmd = Command.stop("framing changed: settle")
            elif m.detected and r.good_streak >= cfg.framing.good_frames:
                self._enter(State.CAPTURE, now, f"{r.good_streak} good frames")
                cmd = Command.stop("capture: settle")
            else:
                cmd = Command.stop("hold")

        elif state is State.CAPTURE:
            if m.detected and not r.good:
                self._enter(State.SERVO, now, "framing lost during settle")
                cmd = Command.stop("framing changed: settle")
            elif m.detected and since >= cfg.capture.settle_s:
                self._enter(State.DONE, now, "photo taken")
                cmd, shoot = Command.stop("photo"), True
            else:
                cmd = Command.stop("capture: settle")

        elif state is State.LOST_STOP:
            if self.seen_streak >= cfg.control.confirm_frames:
                self._enter(State.SERVO, now, "person back")      # same attempt: keep the locked third line
                cmd = Command.stop("person back")
            elif since >= cfg.safety.reacquire_window_s:
                self._enter(State.FAIL, now, "person lost")
                cmd = Command.stop("person lost")
            else:
                cmd = Command.stop("lost: stopped")

        return Decision(cmd, self.info, r, shoot)
