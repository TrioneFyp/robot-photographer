"""Tests for photobot.viewfinder (display only): synthetic images, no camera, no window."""

from __future__ import annotations

import numpy as np

from photobot import types as T
from photobot.types import N_LANDMARKS, Landmarks
from photobot.viewfinder import (BAR_H, GREEN, TOP_H, YELLOW, ViewState, draw_viewfinder, flash_frames,
                                 make_thumbnail, person_box, review_frame)

H, W = 480, 640


# a plain test picture
def image(value: int = 90) -> np.ndarray:
    return np.full((H, W, 3), value, dtype=np.uint8)


# landmarks of a standing person
def standing() -> Landmarks:
    p = np.zeros((N_LANDMARKS, 4), dtype=np.float32)
    p[:, 0], p[:, 1], p[:, 3] = 0.5, 0.5, 0.9
    p[T.NOSE, 1], p[T.LEFT_ANKLE, 1], p[T.RIGHT_ANKLE, 1] = 0.2, 0.9, 0.9
    p[T.LEFT_SHOULDER, 0], p[T.RIGHT_SHOULDER, 0] = 0.55, 0.45
    return Landmarks(points=p, detected=True)


# no person, no box
def test_person_box_none_when_nobody():
    assert person_box(Landmarks.none(), W, H) is None


# box covers the whole body
def test_person_box_surrounds_the_body_with_room_for_the_head():
    x1, y1, x2, y2 = person_box(standing(), W, H)
    assert x1 < 0.45 * W and x2 > 0.55 * W
    assert y1 < 0.2 * H - 10 and y2 > 0.9 * H          # extra room above the nose for the rest of the head


# box uses only visible points
def test_person_box_ignores_invisible_points_and_stays_in_the_picture():
    lm = standing()
    lm.points[T.LEFT_WRIST] = [1.6, -0.4, 0, 0.1]      # predicted far outside, not visible
    x1, y1, x2, y2 = person_box(lm, W, H)
    assert 0 <= x1 < x2 <= W - 1 and 0 <= y1 < y2 <= H - 1
    assert x2 < 0.7 * W


WINDOW_H = TOP_H + H + BAR_H


# drawing works on a copy
def test_draw_viewfinder_does_not_change_the_input():
    img = image()
    out = draw_viewfinder(img, ViewState(hint="Please face the camera", timer_s=12.0))
    assert out.shape == (WINDOW_H, W, 3) and (img == 90).all()


# bars do not hide the picture
def test_bars_never_cover_the_picture_edges():
    # The feet at the bottom edge are what the photo rule checks: the bottom rows of the camera picture must be
    # shown unchanged (only the faint grid may cross them).
    img = image(90)
    img[-5:] = 200
    out = draw_viewfinder(img, ViewState(hint="x", progress=0.5, thumbnail=make_thumbnail(img), n_photos=1))
    bottom_rows = out[TOP_H + H - 5:TOP_H + H].astype(int)
    assert (np.abs(bottom_rows - 200) <= 60).all()


# count pixels of one colour near the shutter ring
def ring_pixels(view: np.ndarray, colour) -> int:
    ring = view[-BAR_H:, W // 2 - 40:W // 2 + 40].astype(int)
    return int((np.abs(ring - np.array(colour)).sum(axis=2) < 60).sum())


# shutter ring shows progress
def test_shutter_ring_fills_with_progress_and_turns_green_when_settling():
    empty = draw_viewfinder(image(), ViewState(hint="", progress=0.0))
    half = draw_viewfinder(image(), ViewState(hint="", progress=0.5))
    full = draw_viewfinder(image(), ViewState(hint="", progress=1.0))
    assert ring_pixels(empty, YELLOW) == 0 < ring_pixels(half, YELLOW) < ring_pixels(full, YELLOW)
    settling = draw_viewfinder(image(), ViewState(hint="", settling_left=0.3))
    assert ring_pixels(settling, GREEN) > 300


# thumbnail position
def test_thumbnail_is_drawn_bottom_left():
    thumb = make_thumbnail(np.full((H, W, 3), 250, dtype=np.uint8))
    assert thumb.shape[0] == BAR_H - 16 and abs(thumb.shape[1] / thumb.shape[0] - W / H) < 0.05
    view = draw_viewfinder(image(), ViewState(hint="", thumbnail=thumb, n_photos=1))
    corner = view[-BAR_H:, :thumb.shape[1] + 12]
    assert (corner >= 240).all(axis=2).sum() > 0.8 * thumb.shape[0] * thumb.shape[1]


# flash effect
def test_flash_goes_from_white_back_to_the_photo():
    photo = image(40)
    frames = flash_frames(photo, steps=6)
    assert (frames[0][TOP_H:TOP_H + H] == 255).all()
    assert np.array_equal(frames[-1][TOP_H:TOP_H + H], photo)
    means = [f.mean() for f in frames]
    assert means == sorted(means, reverse=True)


# review screen size
def test_review_frame_keeps_the_size():
    out = review_frame(image(), ["PHOTO SAVED", "sessions/x/photo.jpg"], good=True)
    assert out.shape == (WINDOW_H, W, 3)               # same window size as the live view: no jumping
