"""Tests for photobot.framing: every advice branch, the score, the good streak and the thirds lock.

Hand-made Measurements only (no camera, no MediaPipe). Uses the laptop config (target_h 0.65, tolerances
0.10 / 0.05, good_frames 10, turn_first_threshold 0.15) unless a test says otherwise.
"""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from photobot import framing as F
from photobot.config import load_config
from photobot.types import Measurement

CONFIG = load_config()
# These tests place the person on the 1/3 line, so they use the thirds rule explicitly. The default is now
# "center" (team decision 2026-12-22): see test_default_target_is_the_centre.
CFG = replace(CONFIG.framing, x_target="thirds")
TURN_FIRST = CONFIG.control.turn_first_threshold
H = CFG.target_h
THIRD = 1 / 3


FRONT_ON = 0.61   # facing ratio measured on the 3 m clip


def M(h: float = H, x_c: float = THIRD, cut: tuple[str, ...] = (), reliable: bool = True,
      facing: float = FRONT_ON) -> Measurement:
    """A detected person of height h centred at x_c, facing the camera (left third by default: perfectly framed)."""
    return Measurement(detected=True, y_top=0.2, y_bottom=0.2 + h, h=h, x_c=x_c, n_cut=len(cut), cut_parts=cut,
                       h_reliable=reliable, facing_ratio=facing)


# score a single measurement
def score_once(m: Measurement, cfg=CFG) -> "F.FramingResult":
    return F.FramingScorer(cfg, TURN_FIRST).update(m)


# --- small functions --------------------------------------------------------------------------------

# sign of the size error
def test_size_error_sign_and_value():
    assert F.size_error(0.52, 0.65) == pytest.approx(-0.2)     # 20 % too small -> too far
    assert F.size_error(0.78, 0.65) == pytest.approx(0.2)      # 20 % too big -> too close


# pick the closer third line
def test_nearest_third():
    assert F.nearest_third(0.1) == THIRD
    assert F.nearest_third(0.49) == THIRD
    assert F.nearest_third(0.5) == pytest.approx(2 / 3)
    assert F.nearest_third(0.9) == pytest.approx(2 / 3)


# score formula, worked by hand
def test_score_formula_worked_example():
    # weights size 1, x 2, cut 1:  1 * 0.2 + 2 * 0.1 + 1 * 1 = 1.4
    assert F.framing_score(-0.2, 0.1, 1, CFG.weights) == pytest.approx(1.4)
    assert F.framing_score(0.0, 0.0, 0, CFG.weights) == 0.0


# better framing, lower score
def test_score_is_lower_for_better_framing():
    assert score_once(M()).score < score_once(M(h=0.5)).score < score_once(M(h=0.4)).score


# full body and upper body targets
def test_target_height_by_mode():
    assert F.target_height(CFG) == CFG.target_h
    assert F.target_height(replace(CFG, mode="upper_body")) == CFG.target_h_upper


# --- every advice branch, in priority order ---------------------------------------------------------

# nobody: searching
def test_searching_when_nobody():
    r = score_once(Measurement(detected=False))
    assert r.advice == F.SEARCHING
    assert r.score == math.inf and not r.good and r.good_streak == 0


# head and feet cut: too close
def test_head_and_feet_cut_means_too_close():
    r = score_once(M(h=0.9, cut=("head top", "left foot", "right foot"), reliable=False))
    assert r.advice == F.TOO_CLOSE


# too close comes first
def test_too_close_wins_even_when_far_off_centre():
    r = score_once(M(h=0.9, x_c=0.05, cut=("head top", "right foot"), reliable=False))
    assert r.advice == F.TOO_CLOSE


# far to the side: turn first
@pytest.mark.parametrize("x_c, expected", [(THIRD - 0.2, F.TURN_LEFT), (THIRD + 0.2, F.TURN_RIGHT)])
def test_big_x_error_means_turn_first(x_c, expected):
    # Size is also wrong here, but turning comes first (guide: turn first, then drive).
    scorer = F.FramingScorer(CFG, TURN_FIRST)
    scorer.x_target = THIRD                                    # locked earlier
    assert scorer.update(M(h=0.4, x_c=x_c)).advice == expected


# direction of the turn advice
def test_turn_left_means_person_is_left_of_target():
    scorer = F.FramingScorer(CFG, TURN_FIRST)
    scorer.x_target = 2 / 3
    r = scorer.update(M(x_c=0.4))
    assert r.x_err < 0 and r.advice == F.TURN_LEFT


# move closer or back up
@pytest.mark.parametrize("h, expected", [(0.45, F.MOVE_CLOSER), (0.80, F.BACK_UP)])
def test_size_advice(h, expected):
    assert score_once(M(h=h)).advice == expected


# small size error is accepted
def test_size_just_inside_tolerance_is_not_size_advice():
    assert score_once(M(h=H * 1.09)).advice.startswith(F.GOOD)


# feet cut: never say move closer
def test_unreliable_h_never_says_move_closer():
    # Feet hidden/cut: h looks small, but walking closer would cut even more. Back up a little instead.
    r = score_once(M(h=0.45, cut=("left foot", "right foot"), reliable=False))
    assert r.advice == "back up a little (left foot, right foot cut)"


# something cut: back up a little
def test_cut_with_good_size_backs_up_a_little():
    r = score_once(M(cut=("right foot",), reliable=False))
    assert F.advice_kind(r.advice) == F.BACK_UP_A_LITTLE
    assert not r.good


# small side error: turn slightly
@pytest.mark.parametrize("dx, expected", [(-0.08, F.TURN_SLIGHTLY_LEFT), (0.08, F.TURN_SLIGHTLY_RIGHT)])
def test_small_x_error_turns_slightly(dx, expected):
    scorer = F.FramingScorer(CFG, TURN_FIRST)
    scorer.x_target = THIRD
    assert scorer.update(M(x_c=THIRD + dx)).advice == expected


# a well framed person
def test_good_framing():
    r = score_once(M())
    assert r.good and r.advice == "good - hold (1/10)"
    assert r.size_err == pytest.approx(0.0) and r.x_err == pytest.approx(0.0)


# all advice texts are in the list
def test_every_advice_text_is_known():
    for text in ["good - hold (3/10)", "back up a little (left foot cut)", "turn left"]:
        assert F.advice_kind(text) in F.ALL_ADVICE


# advice can be drawn by OpenCV
def test_advice_text_is_plain_ascii():
    # OpenCV's built-in fonts cannot draw characters such as an em dash.
    assert all(text.isascii() for text in F.ALL_ADVICE)


# --- good streak -----------------------------------------------------------------------------------

# good frame counting
def test_streak_counts_and_resets():
    scorer = F.FramingScorer(CFG, TURN_FIRST)
    streaks = [scorer.update(m).good_streak for m in [M(), M(), M(), M(h=0.4), M(), M()]]
    assert streaks == [1, 2, 3, 0, 1, 2]


# one missed frame keeps the count
def test_missed_detection_neither_counts_nor_resets_the_streak():
    # One missed frame is "no information", not "bad framing" (Phase 6 finding).
    scorer = F.FramingScorer(CFG, TURN_FIRST)
    scorer.update(M())
    scorer.update(M())
    r = scorer.update(Measurement(detected=False))
    assert r.good_streak == 2 and not r.good and r.advice == F.SEARCHING
    assert scorer.update(M()).good_streak == 3


# resetting the count keeps the target
def test_reset_streak_keeps_the_locked_third():
    scorer = F.FramingScorer(CFG, TURN_FIRST)
    scorer.update(M(x_c=0.35))
    scorer.reset_streak()
    r = scorer.update(M(x_c=0.35))
    assert r.good_streak == 1 and r.x_target == THIRD


# the shown counter stops at the maximum
def test_good_advice_counter_stops_at_n():
    scorer = F.FramingScorer(CFG, TURN_FIRST)
    for _ in range(CFG.good_frames + 5):
        r = scorer.update(M())
    assert r.good_streak == CFG.good_frames + 5
    assert r.advice == f"good - hold ({CFG.good_frames}/{CFG.good_frames})"


# --- thirds lock -----------------------------------------------------------------------------------

# the target line does not jump
def test_third_is_locked_on_first_sight():
    scorer = F.FramingScorer(CFG, TURN_FIRST)
    assert scorer.update(M(x_c=0.45)).x_target == THIRD
    # The person drifts past the middle: the target must NOT jump to 2/3.
    r = scorer.update(M(x_c=0.55))
    assert r.x_target == THIRD
    assert r.x_err == pytest.approx(0.55 - THIRD)


# only reset unlocks the target
def test_lock_survives_a_lost_frame_but_not_reset():
    scorer = F.FramingScorer(CFG, TURN_FIRST)
    scorer.update(M(x_c=0.45))
    scorer.update(Measurement(detected=False))
    assert scorer.update(M(x_c=0.6)).x_target == THIRD         # brief loss: same attempt, same target
    scorer.reset()
    assert scorer.update(M(x_c=0.6)).x_target == pytest.approx(2 / 3)


# center mode aims at the middle
def test_center_mode_targets_the_middle():
    r = score_once(M(x_c=0.5), replace(CFG, x_target="center"))
    assert r.x_target == 0.5 and r.good


def test_default_target_is_the_centre():
    """Team decision 2026-12-22: photos with the person centred, on the laptop and on the robot."""
    from photobot.config import DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH
    for framing in (CONFIG.framing, load_config(DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH).framing):
        r = score_once(M(x_c=0.5, h=framing.target_h), framing)
        assert framing.x_target == "center" and r.x_target == 0.5 and r.good
        off = score_once(M(x_c=THIRD, h=framing.target_h), framing)
        assert not off.good and off.x_err < 0                   # on the third line now counts as "too far left"


# --- robot config (eased framing, config/robot.yaml) -----------------------------------------------

# robot target size is accepted
def test_robot_target_size_is_good_with_robot_config():
    from photobot.config import DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH
    robot = replace(load_config(DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH).framing, x_target="thirds")
    assert score_once(M(h=robot.target_h), robot).good       # 0.45 = robot target (level camera, C2)
    assert score_once(M(h=robot.target_h), CFG).advice == F.MOVE_CLOSER   # the laptop target is 0.65


# --- facing the camera -----------------------------------------------------------------------------

# ask the person to face us
@pytest.mark.parametrize("facing", [0.0, 0.2, -0.6], ids=["side_on", "mostly_sideways", "back_turned"])
def test_well_framed_but_not_facing_asks_person_to_face_camera(facing):
    r = score_once(M(facing=facing))
    assert r.advice == F.FACE_CAMERA
    assert not r.good and r.good_streak == 0                   # no photo of someone turned away


# a slightly turned person is fine
def test_three_quarter_view_still_counts_as_facing():
    # turned ~40 deg: 0.61 * cos(40 deg) = 0.47 >= 0.35
    assert score_once(M(facing=0.47)).good


# robot moves are advised first
def test_robot_moves_come_before_face_the_camera():
    # Sideways AND too small: first fix what the robot can fix.
    assert score_once(M(h=0.45, facing=0.0)).advice == F.MOVE_CLOSER


# turning away restarts the count
def test_turning_away_breaks_the_streak():
    scorer = F.FramingScorer(CFG, TURN_FIRST)
    streaks = [scorer.update(M(facing=f)).good_streak for f in [FRONT_ON, FRONT_ON, 0.1, FRONT_ON]]
    assert streaks == [1, 2, 0, 1]
