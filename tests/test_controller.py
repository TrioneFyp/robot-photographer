"""Tests for photobot.controller: every rule and every SIGN (guide 6.5). Hand-made inputs, no robot."""

from __future__ import annotations

import math

import pytest

from photobot.config import load_config
from photobot.controller import compute
from photobot.types import FramingResult, Measurement

C = load_config().control   # k_ang 0.8, k_lin 0.9, max 0.4 rad/s / 0.12 m/s, dead-bands 0.03 / 0.03, turn-first 0.15


def M(cut=(), reliable=True) -> Measurement:
    return Measurement(detected=True, h=0.5, x_c=0.4, n_cut=len(cut), cut_parts=tuple(cut), h_reliable=reliable)


def R(size_err=0.0, x_err=0.0) -> FramingResult:
    return FramingResult(score=0, size_err=size_err, x_err=x_err, x_target=1 / 3, n_cut=0, good=False,
                         good_streak=0, advice="")


# --- signs (ROS: + linear = forward, + angular = turn LEFT) ----------------------------------------

def test_person_left_of_target_turns_left():
    assert compute(M(), R(x_err=-0.1), C).angular > 0


def test_person_right_of_target_turns_right():
    assert compute(M(), R(x_err=+0.1), C).angular < 0


def test_too_small_drives_forward_too_big_drives_back():
    assert compute(M(), R(size_err=-0.2), C).linear > 0
    assert compute(M(), R(size_err=+0.2), C).linear < 0


# --- proportional values and caps -------------------------------------------------------------------

def test_angular_is_proportional_to_x_error_over_half_width():
    # -0.8 * 0.1 / 0.5 = -0.16 rad/s
    assert compute(M(), R(x_err=0.1), C).angular == pytest.approx(-C.k_ang * 0.1 / 0.5)


def test_linear_is_proportional_to_size_error():
    assert compute(M(), R(size_err=-0.1), C).linear == pytest.approx(C.k_lin * 0.1)


def test_speeds_are_capped():
    cmd = compute(M(), R(size_err=-5.0, x_err=-0.14), C)
    assert cmd.linear == pytest.approx(C.max_lin)
    assert compute(M(), R(x_err=-0.9), C).angular == pytest.approx(C.max_ang)


# --- dead-bands, turn first, cuts -------------------------------------------------------------------

def test_dead_bands_give_exactly_zero():
    cmd = compute(M(), R(size_err=0.02, x_err=0.02), C)
    assert cmd.linear == 0.0 and cmd.angular == 0.0 and cmd.reason == "hold"


def test_turn_first_when_far_off_target():
    cmd = compute(M(), R(size_err=-0.4, x_err=0.2), C)
    assert cmd.linear == 0.0 and cmd.angular < 0
    assert "turn first" in cmd.reason


def test_head_and_feet_cut_backs_up():
    cmd = compute(M(cut=("head top", "left foot"), reliable=False), R(size_err=-0.3), C)
    assert cmd.linear == pytest.approx(-C.backup_speed)


def test_unreliable_h_never_drives_forward():
    # Feet hidden/below the picture: h looks small (size_err < 0) but the true size is unknown.
    cmd = compute(M(reliable=False), R(size_err=-0.3), C)
    assert cmd.linear <= 0.0


def test_feet_cut_with_good_size_backs_up_a_little():
    cmd = compute(M(cut=("right foot",)), R(size_err=0.0), C)
    assert cmd.linear == pytest.approx(-C.backup_speed / 2)


def test_cut_does_not_back_up_while_turning_first():
    cmd = compute(M(cut=("right foot",)), R(size_err=0.0, x_err=0.3), C)
    assert cmd.linear == 0.0 and cmd.angular < 0


def test_no_person_or_nan_means_stop():
    assert compute(Measurement(detected=False), R(), C).linear == 0.0
    cmd = compute(M(), R(size_err=math.nan), C)
    assert cmd.linear == 0.0 and cmd.angular == 0.0
