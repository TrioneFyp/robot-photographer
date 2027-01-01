"""Tests for photobot.state_machine: every row of the guide's table (6.2) with a fake clock and hand-made
Measurements. Laptop config (target h 0.65, 10 good frames, settle 0.5 s, lost 0.5 s, re-acquire 3 s)."""

from __future__ import annotations

import pytest

from photobot.config import load_config
from photobot.state_machine import State, StateMachine
from photobot.types import Measurement

from dataclasses import replace

_DEFAULT = load_config()
# These tests put the person on the 1/3 line, so they use the thirds rule explicitly (default is "center").
CFG = replace(_DEFAULT, framing=replace(_DEFAULT.framing, x_target="thirds"))
DT = 0.125              # 8 fps: exact in floating point
THIRD = 1 / 3
NOBODY = Measurement(detected=False)


def person(h: float = CFG.framing.target_h, x_c: float = THIRD) -> Measurement:
    """Perfectly framed by default (size on target, on the left third, facing the camera, nothing cut)."""
    return Measurement(detected=True, y_top=0.2, y_bottom=0.2 + h, h=h, x_c=x_c, h_reliable=True, facing_ratio=0.6)


FAR = person(h=0.4)     # too small -> SERVO drives forward


class Run:
    """Feeds measurements at DT intervals and remembers every Decision."""

    def __init__(self) -> None:
        self.sm, self.t, self.decisions = StateMachine(CFG), 0.0, []

    def feed(self, m: Measurement, n: int = 1):
        for _ in range(n):
            self.decisions.append(self.sm.update(m, self.t))
            self.t += DT
        return self.decisions[-1]

    @property
    def state(self) -> State:
        return self.sm.state


# person at start: SERVO
def test_start_with_person_goes_to_servo():
    r = Run()
    d = r.feed(FAR)
    assert r.state is State.SERVO and d.command.linear > 0


# nobody at start: SEARCH
def test_start_without_person_searches_turning_on_the_spot():
    r = Run()
    d = r.feed(NOBODY)
    assert r.state is State.SEARCH
    assert d.command.linear == 0 and d.command.angular == CFG.control.search_ang


# one detection is not enough
def test_search_needs_confirm_frames_in_a_row():
    r = Run()
    r.feed(NOBODY)
    r.feed(FAR, CFG.control.confirm_frames - 1)
    r.feed(NOBODY)                                    # a glitch breaks the run of detections
    r.feed(FAR, CFG.control.confirm_frames - 1)
    assert r.state is State.SEARCH
    r.feed(FAR)
    assert r.state is State.SERVO


# target line is chosen at SERVO
def test_search_locks_the_third_line_when_servo_starts():
    r = Run()
    r.feed(NOBODY)
    r.feed(person(x_c=0.7), 2)                        # first sightings on the right ...
    r.feed(person(x_c=0.45))                          # ... confirmed here, left of the middle
    assert r.state is State.SERVO and r.decisions[-1].framing.x_target == THIRD


# nobody found: FAIL
def test_search_timeout_fails():
    r = Run()
    r.feed(NOBODY, int(CFG.control.search_timeout_s / DT) + 2)
    assert r.state is State.FAIL and r.sm.info.note == "no one found"
    assert r.decisions[-1].command.angular == 0


# good framing: HOLD
def test_servo_to_hold_when_good_and_nothing_to_correct():
    r = Run()
    r.feed(FAR)
    d = r.feed(person())
    assert r.state is State.HOLD and d.command.linear == 0 and d.command.angular == 0


# keep correcting small errors
def test_servo_keeps_correcting_inside_tolerance_but_outside_dead_band():
    # size error 0.07: "good" (< 0.10) but outside the 0.03 dead-band -> keep driving (hysteresis)
    r = Run()
    d = r.feed(person(h=CFG.framing.target_h * 0.93))
    assert r.state is State.SERVO and d.command.linear > 0 and d.framing.good


# HOLD, CAPTURE, then DONE
def test_hold_to_capture_after_good_frames_then_done_after_settle():
    r = Run()
    r.feed(person(), CFG.framing.good_frames)
    assert r.state is State.CAPTURE
    n_settle = int(CFG.capture.settle_s / DT)
    r.feed(person(), n_settle - 1)
    assert r.state is State.CAPTURE and not r.decisions[-1].shoot
    d = r.feed(person())
    assert r.state is State.DONE and d.shoot
    assert sum(x.shoot for x in r.decisions) == 1    # exactly one photo
    assert all(x.command.linear == 0 and x.command.angular == 0 for x in r.decisions)


# bad framing: back to SERVO
def test_hold_back_to_servo_when_framing_breaks():
    r = Run()
    r.feed(person(), 3)
    assert r.state is State.HOLD
    d = r.feed(FAR)
    assert r.state is State.SERVO and d.command.linear == 0      # stop this frame, let it settle


# moving cancels the photo
def test_capture_back_to_servo_if_person_moves():
    r = Run()
    r.feed(person(), CFG.framing.good_frames)
    r.feed(FAR)
    assert r.state is State.SERVO


# lost person: LOST_STOP
@pytest.mark.parametrize("start_frames", [1, 3, CFG.framing.good_frames])   # SERVO, HOLD, CAPTURE
def test_person_missing_longer_than_lost_timeout_stops(start_frames):
    r = Run()
    r.feed(FAR if start_frames == 1 else person(), start_frames)
    n = int(CFG.safety.lost_timeout_s / DT)
    r.feed(NOBODY, n)                               # exactly lost_timeout: not yet
    assert r.state is not State.LOST_STOP
    d = r.feed(NOBODY)
    assert r.state is State.LOST_STOP and d.command.linear == 0 and d.command.angular == 0


# one missed frame only pauses
def test_one_missed_frame_in_servo_gives_zero_but_no_lost_stop():
    r = Run()
    r.feed(FAR)
    d = r.feed(NOBODY)
    assert r.state is State.SERVO and d.command.linear == 0


# person comes back
def test_lost_stop_back_to_servo_when_person_returns_in_time():
    r = Run()
    r.feed(person(x_c=0.45))
    r.feed(NOBODY, int(CFG.safety.lost_timeout_s / DT) + 1)
    assert r.state is State.LOST_STOP
    d = r.feed(person(x_c=0.6), CFG.control.confirm_frames)
    assert r.state is State.SERVO
    assert d.framing.x_target == THIRD               # same attempt: the third line stays locked
    assert d.framing.good_streak <= CFG.control.confirm_frames   # old good frames do not count


def test_lost_stop_ignores_a_flickering_detection():
    """A person seen for too few frames in a row (e.g. a false detection) must not start the robot again."""
    r = Run()
    r.feed(FAR)
    r.feed(NOBODY, int(CFG.safety.lost_timeout_s / DT) + 1)
    assert r.state is State.LOST_STOP
    for _ in range(2):                              # twice: the streak must restart after each gap, not add up
        for m in [FAR] * (CFG.control.confirm_frames - 1) + [NOBODY]:
            d = r.feed(m)
            assert r.state is State.LOST_STOP
            assert d.command.linear == 0 and d.command.angular == 0


# person does not come back: FAIL
def test_lost_stop_fails_after_reacquire_window():
    r = Run()
    r.feed(FAR)
    r.feed(NOBODY, int((CFG.safety.lost_timeout_s + CFG.safety.reacquire_window_s) / DT) + 3)
    assert r.state is State.FAIL and r.sm.info.note == "person lost"


# finished states do not change
def test_done_and_fail_stay_put_until_reset():
    r = Run()
    r.feed(person(), CFG.framing.good_frames + int(CFG.capture.settle_s / DT))
    assert r.state is State.DONE
    d = r.feed(FAR, 5)
    assert r.state is State.DONE and d.command.linear == 0 and not d.shoot
    r.sm.reset()
    r.feed(FAR)
    assert r.state is State.SERVO


# how long the person is missing
def test_missing_seconds():
    r = Run()
    assert r.sm.missing_s(0.0) == float("inf")
    r.feed(FAR)
    assert r.sm.missing_s(r.t + 0.5) == pytest.approx(0.5 + DT)
