"""Tests for photobot.safety (every rule, plus the property: the gate never makes a command bigger) and the
dry-run PrintSink."""

from __future__ import annotations

import io
import math

import numpy as np
import pytest

from photobot.config import load_config
from photobot.safety import SafetyGate
from photobot.sinks import PrintSink, describe
from photobot.types import Command

CFG = load_config()
FAST = Command(0.1, 0.3, "servo")


# a new safety gate
def gate(**safety) -> SafetyGate:
    from dataclasses import replace
    return SafetyGate(replace(CFG.safety, **safety), CFG.control)


# run the gate with normal values unless changed
def ok(g: SafetyGate, cmd: Command = FAST, state="SERVO", age=0.05, missing=0.0, lidar=None):
    return g.filter(cmd, state, age, missing, lidar)


# a safe command is not changed
def test_normal_command_passes_unchanged():
    out, fired = ok(gate())
    assert (out.linear, out.angular) == (0.1, 0.3) and fired == []


# e-stop on and off
def test_estop_latches_and_releases_with_a_second_press():
    g = gate()
    g.toggle_estop()
    out, fired = ok(g)
    assert out.linear == out.angular == 0 and "E-STOP" in fired
    out, _ = ok(g)                                   # stays stopped on the next loop too
    assert out.linear == out.angular == 0
    g.toggle_estop()
    assert ok(g)[0].linear == 0.1


# old frame: stop
def test_stale_frame_stops():
    out, fired = ok(gate(), age=CFG.safety.stale_frame_s + 0.01)
    assert out.linear == out.angular == 0 and fired[0].startswith("stale frame")
    assert ok(gate(), age=math.inf)[0].linear == 0  # no frame ever


# some states never move
@pytest.mark.parametrize("state", ["LOST_STOP", "CAPTURE", "DONE", "FAIL", None])
def test_stopped_states_give_zero(state):
    out, _ = ok(gate(), state=state)
    assert out.linear == out.angular == 0


# backup lost-person stop
def test_person_missing_while_tracking_stops_even_if_state_machine_did_not():
    out, fired = ok(gate(), state="SERVO", missing=CFG.safety.lost_timeout_s + 0.01)
    assert out.linear == out.angular == 0 and fired[0].startswith("person missing")


# searching may turn
def test_search_may_turn_without_a_person():
    out, _ = ok(gate(), cmd=Command(0, 0.3, "searching"), state="SEARCH", missing=math.inf)
    assert out.angular == 0.3


# obstacle blocks only forward motion
def test_lidar_blocks_forward_only():
    g = gate(lidar_enabled=True)
    assert ok(g, lidar=0.2)[0].linear == 0.0
    assert ok(g, cmd=Command(-0.05, 0.0), lidar=0.2)[0].linear == -0.05   # backing away is allowed
    assert ok(gate(lidar_enabled=False), lidar=0.2)[0].linear == 0.1     # off until Phase 8 confirms it


def test_lidar_block_still_allows_turning():
    """An obstacle in front removes the forward part only, so the robot can still turn to face the person."""
    out, fired = ok(gate(lidar_enabled=True), cmd=FAST, lidar=CFG.safety.lidar_stop_m - 0.01)
    assert out.linear == 0.0 and out.angular == FAST.angular
    assert len(fired) == 1 and fired[0].startswith("obstacle")


# limits and invalid numbers
def test_caps_and_non_finite():
    out, fired = ok(gate(), cmd=Command(5.0, -9.0))
    assert out.linear == CFG.control.max_lin and out.angular == -CFG.control.max_ang and "speed cap" in fired
    out, fired = ok(gate(), cmd=Command(math.nan, 0.2))
    assert out.linear == 0 and out.angular == 0 and "non-finite command" in fired


# the gate never adds speed
def test_property_output_never_bigger_than_input_or_caps():
    rng = np.random.default_rng(0)
    states = ["SEARCH", "SERVO", "HOLD", "CAPTURE", "LOST_STOP", "DONE", "FAIL"]
    for _ in range(2000):
        g = gate(lidar_enabled=bool(rng.integers(2)))
        if rng.random() < 0.1:
            g.toggle_estop()
        cmd = Command(float(rng.normal(0, 0.5)), float(rng.normal(0, 1.0)))
        out, _ = g.filter(cmd, states[rng.integers(len(states))], float(rng.uniform(0, 0.6)),
                          float(rng.uniform(0, 1.0)), float(rng.uniform(0, 2)))
        assert abs(out.linear) <= min(abs(cmd.linear), CFG.control.max_lin) + 1e-12
        assert abs(out.angular) <= min(abs(cmd.angular), CFG.control.max_ang) + 1e-12
        assert out.linear * cmd.linear >= 0 and out.angular * cmd.angular >= 0   # never reverses a direction


# --- PrintSink ---------------------------------------------------------------------------------------

# commands in words
def test_describe():
    assert describe(Command(0.08, 0.25)) == "turn LEFT 0.25 rad/s, FORWARD 0.08 m/s"
    assert describe(Command(-0.05, -0.1)) == "turn RIGHT 0.10 rad/s, BACK 0.05 m/s"
    assert describe(Command.stop("x")) == "STOP"


# dry run does not flood the screen
def test_print_sink_prints_changes_not_every_loop():
    t = [0.0]
    out = io.StringIO()
    sink = PrintSink(out=out, repeat_s=1.0, clock=lambda: t[0])
    for i in range(10):                      # same command 10 times in 0.9 s -> printed once
        t[0] = i * 0.1
        sink.send(Command(0.1 + 0.001 * i, 0.0, "servo"))   # speed changes a little, direction does not
    sink.send(Command(0.0, 0.2, "turn"))     # a change is printed at once
    sink.close()                             # exit always ends with STOP
    lines = out.getvalue().splitlines()
    assert len(lines) == 3 and "FORWARD" in lines[0] and "LEFT" in lines[1] and "STOP" in lines[2]
    assert all(line.startswith("[dry run]") for line in lines)
