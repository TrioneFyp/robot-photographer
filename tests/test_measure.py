"""Tests for photobot.measure: hand-made landmark arrays, no camera and no MediaPipe (guide Phase 3 step 2)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from photobot import types as T
from photobot.config import DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH, load_config
from photobot.measure import Smoother, bottom_y, centre_x, cut_parts, head_top_y, measure, plausibility
from photobot.types import N_LANDMARKS, Landmarks, Measurement

CFG = load_config().framing                      # mode full_body, margin 0.05, min_visibility 0.5
K = CFG.head_top_k
UPPER = replace(CFG, mode="upper_body")
ROBOT = load_config(DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH).framing   # eased bottom rule for the 34 cm camera
FOOT_POINTS = [T.LEFT_ANKLE, T.LEFT_HEEL, T.LEFT_FOOT_INDEX, T.RIGHT_ANKLE, T.RIGHT_HEEL, T.RIGHT_FOOT_INDEX]


def person(x: float = 0.5, nose: float = 0.25, shoulders: float = 0.35, hips: float = 0.55, feet: float = 0.85,
           vis: float = 0.9, half_width: float = 0.05) -> np.ndarray:
    """A standing person centred at x. Returns the raw 33x4 array so a test can change single points."""
    p = np.zeros((N_LANDMARKS, 4), dtype=np.float32)
    p[:, 0] = x
    p[:, 3] = vis
    p[T.NOSE, 1] = nose
    p[[T.LEFT_SHOULDER, T.RIGHT_SHOULDER], 1] = shoulders
    p[[T.LEFT_HIP, T.RIGHT_HIP], 1] = hips
    p[FOOT_POINTS, 1] = feet
    # the person's left is on the image's right when they face the camera
    for left, right in [(T.LEFT_SHOULDER, T.RIGHT_SHOULDER), (T.LEFT_HIP, T.RIGHT_HIP),
                        (T.LEFT_ANKLE, T.RIGHT_ANKLE), (T.LEFT_HEEL, T.RIGHT_HEEL),
                        (T.LEFT_FOOT_INDEX, T.RIGHT_FOOT_INDEX)]:
        p[left, 0], p[right, 0] = x + half_width, x - half_width
    return p


# make landmarks from chosen points
def lm(points: np.ndarray) -> Landmarks:
    return Landmarks(points=points, detected=True)


# --- the five cases named in the guide ------------------------------------------------------------

# a person in the middle
def test_centred_full_body():
    m = measure(lm(person()), CFG)
    assert m.detected and m.reject_reason == ""
    assert m.y_top == pytest.approx(0.25 - K * 0.10)       # 0.17 with k = 0.8
    assert m.y_bottom == pytest.approx(0.85)
    assert m.h == pytest.approx(0.85 - m.y_top)               # 0.68, about the 0.65 target
    assert m.x_c == pytest.approx(0.5)
    assert m.n_cut == 0 and m.cut_parts == ()
    assert m.h_reliable


# feet outside the picture
def test_feet_below_the_frame():
    p = person(feet=1.08)
    p[FOOT_POINTS, 3] = 0.1                                   # MediaPipe: predicted there, but not visible
    m = measure(lm(p), CFG)
    assert m.detected
    assert set(m.cut_parts) == {"left foot", "right foot"} and m.n_cut == 2
    assert not m.h_reliable                                   # the body goes on past the edge
    assert m.y_bottom == pytest.approx(1.08)                  # MediaPipe's predicted feet, used as a best guess


# head outside the picture
def test_head_above_the_frame():
    p = person(nose=0.02, shoulders=0.15, hips=0.45, feet=0.85)
    p[T.NOSE, 3] = 0.3
    m = measure(lm(p), CFG)
    assert m.detected
    assert m.y_top == pytest.approx(0.02 - K * 0.13)        # -0.084: above the picture
    assert m.cut_parts == ("head top",)
    assert m.h_reliable                                       # feet fine; only the top is cut


# person cut at the left edge
def test_person_at_left_edge():
    p = person(x=0.04, half_width=0.06)                       # right side of the body at x = -0.02
    m = measure(lm(p), CFG)
    assert m.x_c == pytest.approx(0.04)
    # nose at x = 0.04 (< 5 % margin) -> head top cut; the body's left side at x = 0.10 is fine
    assert set(m.cut_parts) == {"head top", "right shoulder", "right foot"}


# hidden feet count as cut
def test_low_visibility_ankles():
    p = person()
    p[FOOT_POINTS, 3] = 0.2                                   # e.g. legs behind a chair
    m = measure(lm(p), CFG)
    assert set(m.cut_parts) == {"left foot", "right foot"}
    assert not m.h_reliable


# upper body ends at the hips
def test_upper_body_mode_uses_hips():
    p = person(nose=0.25, shoulders=0.4, hips=0.85, feet=1.6)  # close: legs far below the picture
    p[FOOT_POINTS, 3] = 0.05
    m = measure(lm(p), UPPER)
    assert m.detected
    assert m.y_bottom == pytest.approx(0.85)
    assert m.h == pytest.approx(0.85 - (0.25 - K * 0.15))
    assert m.n_cut == 0                                       # feet are not checked in upper-body mode
    assert m.h_reliable


# hips cut in upper body mode
def test_upper_body_mode_hip_cut():
    p = person(nose=0.3, shoulders=0.55, hips=0.97, feet=1.6)
    m = measure(lm(p), UPPER)
    assert set(m.cut_parts) == {"left hip", "right hip"}   # within the 5 % margin: bad framing ...
    assert m.h_reliable                                      # ... but still inside the picture: measured fine
    p = person(nose=0.3, shoulders=0.55, hips=1.05, feet=1.6)
    assert not measure(lm(p), UPPER).h_reliable              # below the picture: h is only a lower bound


# feet near the edge are still measured
def test_feet_in_margin_are_cut_but_still_measured():
    # Phase 5 finding: on the 3 m clip the feet are at 0.985 - inside the picture, inside the bottom margin.
    # They count as "cut" for framing, but h is a real measurement (so the distance can be estimated).
    m = measure(lm(person(feet=0.985)), CFG)
    assert set(m.cut_parts) == {"left foot", "right foot"}
    assert m.h_reliable


# one foot outside: height unreliable
def test_one_foot_below_the_picture_makes_h_unreliable():
    p = person()
    p[[T.RIGHT_ANKLE, T.RIGHT_HEEL, T.RIGHT_FOOT_INDEX], 1] = 1.04   # predicted below the bottom edge
    p[[T.RIGHT_ANKLE, T.RIGHT_HEEL, T.RIGHT_FOOT_INDEX], 3] = 0.2
    assert not measure(lm(p), CFG).h_reliable


# --- details ----------------------------------------------------------------------------------------

# one hidden foot point is normal
def test_one_hidden_foot_point_is_not_a_cut():
    # Facing the camera, the heel is often hidden behind the toes: still a visible, uncut foot.
    p = person()
    p[[T.LEFT_HEEL, T.RIGHT_HEEL], 3] = 0.1
    m = measure(lm(p), CFG)
    assert m.n_cut == 0 and m.h_reliable


# lowest visible point is the bottom
def test_bottom_uses_lowest_visible_foot_point():
    p = person(feet=0.80)
    p[T.LEFT_FOOT_INDEX, 1] = 0.86                            # toes a bit lower than the ankle
    p[T.RIGHT_HEEL, 1] = 0.95
    p[T.RIGHT_HEEL, 3] = 0.1                                  # ...but this one is not visible: ignored
    y, reliable = bottom_y(lm(p), "full_body", 0.5)
    assert y == pytest.approx(0.86) and reliable


# too near the edge counts as cut
def test_inside_margin_counts_as_cut():
    # Feet at 0.97: inside the picture but within 5 % of the bottom edge -> cut (no room under the feet).
    m = measure(lm(person(feet=0.97)), CFG)
    assert set(m.cut_parts) == {"left foot", "right foot"}


# head top estimate grows with size
def test_head_top_scales_with_person_size():
    small = head_top_y(lm(person(nose=0.40, shoulders=0.45)), 0.6)   # far away: ruler 0.05
    big = head_top_y(lm(person(nose=0.20, shoulders=0.40)), 0.6)     # close: ruler 0.20
    assert 0.40 - small == pytest.approx(0.03)
    assert 0.20 - big == pytest.approx(0.12)


# body centre ignores the nose
def test_centre_x_uses_shoulders_and_hips_not_nose():
    p = person(x=0.6)
    p[T.NOSE, 0] = 0.9                                        # head tilted far to one side
    assert centre_x(lm(p)) == pytest.approx(0.6)


# no cuts for a good pose
def test_cut_parts_function_directly():
    assert cut_parts(lm(person()), "full_body", 0.6, 0.05, 0.05, 0.5) == []


# --- plausibility -----------------------------------------------------------------------------------

# no landmarks, no measurement
def test_no_person():
    assert measure(Landmarks.none(), CFG) == Measurement(detected=False)


# impossible poses are rejected
@pytest.mark.parametrize("change, reason", [
    ("shoulders_hidden", "shoulders not visible"),
    ("upside_down", "body not upright"),
    ("feet_above_hips", "feet above the hips"),
])
def test_implausible_detections_count_as_no_person(change, reason):
    if change == "shoulders_hidden":                          # e.g. only an arm close to the camera
        p = person()
        p[[T.LEFT_SHOULDER, T.RIGHT_SHOULDER], 3] = 0.2
    elif change == "upside_down":
        p = person(nose=0.9, shoulders=0.8, hips=0.6, feet=0.3)
    else:
        p = person(hips=0.6, feet=0.5)
    m = measure(lm(p), CFG)
    assert not m.detected
    assert m.reject_reason.startswith(reason)


# a very close person is accepted
def test_too_close_person_is_still_a_person():
    # The robot must be told to back up, so a very close person (head and feet cut) is NOT rejected.
    p = person(nose=-0.05, shoulders=0.2, hips=0.7, feet=1.4)
    p[T.NOSE, 3] = 0.2
    p[FOOT_POINTS, 3] = 0.05
    assert plausibility(lm(p), "full_body", 0.5) == ""
    m = measure(lm(p), CFG)
    assert m.detected and {"head top", "left foot", "right foot"} <= set(m.cut_parts)


# sitting is still a person
def test_sitting_person_is_plausible():
    # Sitting is a real person; deciding "not a good photo" is the capture rule's job, not measure's.
    assert plausibility(lm(person(hips=0.6, feet=0.68)), "full_body", 0.5) == ""


# --- smoothing --------------------------------------------------------------------------------------

# a test measurement
def M(y_top: float, y_bottom: float, x_c: float) -> Measurement:
    return Measurement(detected=True, y_top=y_top, y_bottom=y_bottom, h=y_bottom - y_top, x_c=x_c,
                       h_reliable=True)


# first value is not changed
def test_smoother_first_frame_passes_through():
    s = Smoother(0.5)
    assert s.update(M(0.2, 0.8, 0.5)) == M(0.2, 0.8, 0.5)


# smoothing formula
def test_smoother_ema_maths():
    s = Smoother(0.5)
    s.update(M(0.2, 0.8, 0.5))
    out = s.update(M(0.4, 0.8, 0.7))                          # x jumps by 0.2
    assert out.x_c == pytest.approx(0.6)                      # halfway after 1 frame
    assert out.y_top == pytest.approx(0.3)
    assert out.h == pytest.approx(out.y_bottom - out.y_top)
    out = s.update(M(0.4, 0.8, 0.7))
    assert out.x_c == pytest.approx(0.65)                     # 75 % after 2 frames


# cuts are reported at once
def test_smoother_does_not_smooth_cuts():
    s = Smoother(0.5)
    s.update(M(0.2, 0.8, 0.5))
    cut = replace(M(0.2, 0.8, 0.5), n_cut=1, cut_parts=("left foot",), h_reliable=False)
    out = s.update(cut)
    assert out.cut_parts == ("left foot",) and not out.h_reliable


# losing the person clears old values
def test_smoother_resets_when_person_lost():
    s = Smoother(0.5)
    s.update(M(0.2, 0.8, 0.1))
    assert s.update(Measurement(detected=False)) == Measurement(detected=False)
    assert s.update(M(0.2, 0.8, 0.9)).x_c == pytest.approx(0.9)   # no trace of the old 0.1


# alpha 1 means no smoothing
def test_smoother_alpha_one_is_no_smoothing():
    s = Smoother(1.0)
    s.update(M(0.2, 0.8, 0.1))
    assert s.update(M(0.3, 0.9, 0.9)) == M(0.3, 0.9, 0.9)


# invalid alpha is an error
@pytest.mark.parametrize("bad", [0.0, -0.1, 1.5])
def test_smoother_rejects_bad_alpha(bad):
    with pytest.raises(ValueError):
        Smoother(bad)


# --- robot camera framing (config/robot.yaml) ---------------------------------------------------------

def robot_view_person(h: float) -> np.ndarray:
    """A person as the mounted robot camera sees them (floor runs C2, 2026-12-22: camera ~2 deg up, calibrated):
    everything shrinks towards the row at camera height (y = 0.472), feet 20 % of h below it, head top 80 %
    above (1.7 m person, camera 0.34 m). Check against the log of sessions/c2/run02: h 0.52 -> head top 0.06,
    feet 0.586; this model gives 0.056 and 0.576."""
    horizon = 0.472
    y_top, feet = horizon - 0.8 * h, horizon + 0.2 * h
    ruler = 0.10 * h                                        # nose-to-shoulder ~ 10 % of body height
    nose = y_top + ROBOT.head_top_k * ruler
    return person(nose=nose, shoulders=nose + ruler, hips=y_top + 0.48 * h, feet=feet)


# robot settings
def test_robot_config_keeps_the_margins_and_a_smaller_target():
    assert ROBOT.margin == CFG.margin                       # head and sides keep their margin
    assert ROBOT.target_h < CFG.target_h                    # smaller person -> headroom with the level camera


# target size fits in the picture
def test_robot_person_at_target_size_is_not_cut():
    assert measure(lm(robot_view_person(ROBOT.target_h)), ROBOT).n_cut == 0


# head stays visible at all good sizes
def test_robot_head_stays_inside_across_the_whole_good_size_band():
    # "good" allows |size error| < good_size_tol, so the largest good person is target * (1 + tol).
    biggest_good = ROBOT.target_h * (1 + ROBOT.good_size_tol)
    assert measure(lm(robot_view_person(biggest_good)), ROBOT).n_cut == 0


# the old target was too large
def test_robot_old_target_size_cuts_the_head():
    # C2: at the old target h 0.55 the head top sat on the 5 % margin -> "back up a little" / hold rocking.
    assert "head top" in measure(lm(robot_view_person(0.60)), ROBOT).cut_parts


# --- facing ratio (shoulder width / torso height, pixels) -------------------------------------------

ASPECT = 640 / 480


def sideways_person(far_shoulder_vis: float = 0.9) -> np.ndarray:
    """Side-on: both shoulders (and hips) at almost the same x; the far side may be hidden."""
    p = person(half_width=0.005)
    p[[T.LEFT_SHOULDER, T.LEFT_HIP], 3] = far_shoulder_vis
    return p


# ratio when facing the camera
def test_facing_ratio_front_on():
    # half_width 0.05 -> shoulders 0.10 apart * 4/3 = 0.133 px-units; torso 0.20 -> ratio 0.667
    assert measure(lm(person()), CFG).facing_ratio == pytest.approx(0.1 * ASPECT / 0.2)


# ratio is the same near and far
def test_facing_ratio_is_independent_of_distance():
    near = measure(lm(person(nose=0.10, shoulders=0.20, hips=0.60, feet=0.94, half_width=0.10)), CFG)
    far = measure(lm(person(nose=0.40, shoulders=0.45, hips=0.55, feet=0.70, half_width=0.025)), CFG)
    assert near.facing_ratio == pytest.approx(far.facing_ratio)


# side view and back view
def test_facing_ratio_sideways_and_back_turned():
    assert abs(measure(lm(sideways_person()), CFG).facing_ratio) < CFG.facing_min_ratio
    back = person()
    back[[T.LEFT_SHOULDER, T.RIGHT_SHOULDER], 0] = back[[T.RIGHT_SHOULDER, T.LEFT_SHOULDER], 0]  # swap sides
    assert measure(lm(back), CFG).facing_ratio < 0


# side view hides one shoulder
def test_sideways_hidden_far_shoulder_is_not_cut_and_not_rejected():
    # The far shoulder is hidden BEHIND the body: the person is still there and nothing is cut off.
    m = measure(lm(sideways_person(far_shoulder_vis=0.1)), CFG)
    assert m.detected
    assert "left shoulder" not in m.cut_parts and m.n_cut == 0


# front view needs both shoulders
def test_front_on_hidden_shoulder_is_still_cut():
    p = person()
    p[T.LEFT_SHOULDER, 3] = 0.1
    assert not measure(lm(p), CFG).detected                   # facing: both shoulders must be visible


# image shape affects the ratio
def test_aspect_changes_ratio():
    wide = measure(lm(person()), CFG, aspect=16 / 9).facing_ratio
    assert wide == pytest.approx(0.1 * (16 / 9) / 0.2)
