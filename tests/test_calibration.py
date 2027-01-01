"""Tests for photobot.calibration: synthetic chessboards with a KNOWN camera, so we can check that calibration
finds it again (guide Phase 5 step 6). No camera needed."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from photobot.calibration import (Calibration, Undistorter, board_points, calibrate, corner_spacing,
                                  estimate_distance, find_corners, load_calibration, save_calibration,
                                  with_distance)
from photobot.types import Measurement

W, H = 640, 480
TRUE_K = np.array([[520.0, 0, 322.0], [0, 518.0, 236.0], [0, 0, 1]])
TRUE_DIST = np.array([0.08, -0.15, 0.0, 0.0, 0.0])
COLS, ROWS, SQUARE_M = 9, 6, 0.025


def board_poses(n: int = 15, seed: int = 1):
    """Different board positions and tilts in front of the camera (0.5-0.8 m away), like a person waving it."""
    rng = np.random.default_rng(seed)
    centre = np.array([COLS - 1, ROWS - 1, 0]) * SQUARE_M / 2
    poses = []
    for _ in range(n):
        rvec = rng.uniform(-0.45, 0.45, 3)
        R, _ = cv2.Rodrigues(rvec)
        t = np.array([rng.uniform(-0.08, 0.08), rng.uniform(-0.06, 0.06), rng.uniform(0.5, 0.8)]) - R @ centre
        poses.append((rvec, t))
    return poses


# make fake chessboard views from a known camera
def synthetic_views(K=TRUE_K, dist=TRUE_DIST, n=15):
    obj = board_points(COLS, ROWS, SQUARE_M)
    objs, imgs = [], []
    for rvec, t in board_poses(n):
        img, _ = cv2.projectPoints(obj, rvec, t, K, dist)
        objs.append(obj)
        imgs.append(img.astype(np.float32))
    return objs, imgs


# corner positions on the board
def test_board_points_layout():
    pts = board_points(COLS, ROWS, SQUARE_M)
    assert pts.shape == (54, 3)
    assert np.allclose(pts[1], [SQUARE_M, 0, 0]) and np.allclose(pts[COLS], [0, SQUARE_M, 0])
    assert (pts[:, 2] == 0).all()                              # flat board


# calibration finds the known camera values
def test_calibration_recovers_known_camera():
    objs, imgs = synthetic_views()
    c = calibrate(objs, imgs, (W, H), square_mm=25.0, board=(COLS, ROWS))
    assert c.rms < 0.01                                        # perfect synthetic corners
    assert c.fx == pytest.approx(520, rel=0.01) and c.fy == pytest.approx(518, rel=0.01)
    assert c.K[0, 2] == pytest.approx(322, abs=3) and c.K[1, 2] == pytest.approx(236, abs=3)
    assert c.dist[0] == pytest.approx(0.08, abs=0.02)
    assert c.n_images == 15 and len(c.per_image_error) == 15


# more noise gives a bigger error
def test_noisy_corners_give_rms_about_the_noise():
    objs, imgs = synthetic_views()
    rng = np.random.default_rng(7)
    noisy = [i + rng.normal(0, 0.3, i.shape).astype(np.float32) for i in imgs]   # 0.3 px detection noise
    c = calibrate(objs, noisy, (W, H))
    assert 0.2 < c.rms < 0.5                                   # RMS reflects the corner noise
    assert c.fx == pytest.approx(520, rel=0.03)


# too few photos is an error
def test_too_few_views_fails_loudly():
    objs, imgs = synthetic_views(n=2)
    with pytest.raises(ValueError, match="at least 3"):
        calibrate(objs, imgs, (W, H))


def render_board(rvec, t, K=TRUE_K) -> np.ndarray:
    """A grey image of a printed chessboard seen by a camera with matrix K (no distortion)."""
    sq_px = 40
    board = np.full(((ROWS + 3) * sq_px, (COLS + 3) * sq_px), 255, np.uint8)   # white margin of 1 square
    for r in range(ROWS + 1):
        for c in range(COLS + 1):
            if (r + c) % 2 == 0:
                y0, x0 = (r + 1) * sq_px, (c + 1) * sq_px
                board[y0:y0 + sq_px, x0:x0 + sq_px] = 0
    # board pixel (bx, by) -> metres on the board. Inner corner (0, 0) lies between pixels 2*sq-1 and 2*sq, i.e.
    # at pixel coordinate 2*sq - 0.5 (pixel centres are at whole numbers).
    s = SQUARE_M / sq_px
    c0 = (2 * sq_px - 0.5) * s
    A = np.array([[s, 0, -c0], [0, s, -c0], [0, 0, 1]])
    R, _ = cv2.Rodrigues(rvec)
    Hm = K @ np.column_stack([R[:, 0], R[:, 1], t]) @ A      # homography: board pixels -> image pixels
    return cv2.warpPerspective(board, Hm, (W, H), borderValue=170)


# corners are found on a drawn board
def test_find_corners_on_a_rendered_board():
    rvec, t = np.array([0.2, -0.15, 0.05]), np.array([-0.1, -0.06, 0.6])
    gray = render_board(rvec, t)
    corners = find_corners(gray, COLS, ROWS)
    assert corners is not None and corners.shape == (54, 1, 2)
    expected, _ = cv2.projectPoints(board_points(COLS, ROWS, SQUARE_M), rvec, t, TRUE_K, None)
    # corners may be listed from either end of the board; compare as sets via the nearest match
    err = np.linalg.norm(expected.reshape(-1, 1, 2) - corners.reshape(1, -1, 2), axis=2).min(axis=1)
    assert err.max() < 0.5                                     # sub-pixel accurate


# a partly visible board is rejected
def test_find_corners_needs_the_full_board():
    gray = render_board(np.array([0.0, 0.0, 0.0]), np.array([0.05, -0.06, 0.35]))  # too close: board cut off
    assert find_corners(gray, COLS, ROWS, fast=True) is None
    assert find_corners(np.full((H, W), 128, np.uint8), COLS, ROWS) is None


# saved values load back the same
def test_save_and_load_round_trip(tmp_path):
    objs, imgs = synthetic_views()
    c = calibrate(objs, imgs, (W, H), square_mm=24.6, board=(COLS, ROWS))
    path = tmp_path / "calib" / "webcam.yaml"
    save_calibration(c, path, camera="webcam")
    back = load_calibration(path)
    assert np.allclose(back.K, c.K, atol=1e-3) and np.allclose(back.dist, c.dist, atol=1e-5)
    assert back.image_size == (W, H) and back.square_mm == 24.6 and back.board == (COLS, ROWS)
    assert back.rms == pytest.approx(c.rms, abs=1e-4)


# a calibration with chosen values
def make_calib(K=TRUE_K, dist=TRUE_DIST) -> Calibration:
    return Calibration(K=K, dist=dist, image_size=(W, H), rms=0.3)


# no distortion, no change
def test_undistort_with_zero_distortion_changes_nothing():
    img = np.random.default_rng(3).integers(0, 255, (H, W, 3), dtype=np.uint8)
    out = Undistorter(make_calib(dist=np.zeros(5)))(img)
    assert np.abs(out.astype(int) - img.astype(int)).mean() < 1.0


# undistortion corrects a point
def test_undistort_moves_a_distorted_point_back():
    # A point that the lens pushed outwards (k1 > 0) must come back to its straight-line position.
    ideal = np.array([[[560.0, 420.0]]])
    normalised = cv2.undistortPoints(ideal, TRUE_K, None)
    distorted, _ = cv2.projectPoints(np.dstack([normalised, np.ones((1, 1))]).reshape(1, 3),
                                     np.zeros(3), np.zeros(3), TRUE_K, TRUE_DIST)
    img = np.zeros((H, W), np.uint8)
    x, y = np.round(distorted.ravel()).astype(int)
    cv2.circle(img, (x, y), 3, 255, -1)
    out = Undistorter(make_calib())(img)
    ys, xs = np.nonzero(out > 100)
    assert abs(xs.mean() - 560) < 2 and abs(ys.mean() - 420) < 2


# wrong image size is an error
def test_undistort_rejects_wrong_frame_size():
    with pytest.raises(ValueError, match="calibration is for 640x480"):
        Undistorter(make_calib())(np.zeros((720, 1280, 3), np.uint8))


# distance from height, worked by hand
def test_distance_formula_worked_example():
    # fy 518 px, person 1.70 m, h = 0.30 of 480 px = 144 px  ->  Z = 518 * 1.70 / 144 = 6.12 m
    assert estimate_distance(0.30, 480, 518.0, 1.70) == pytest.approx(6.115, abs=0.01)
    # twice as tall in the picture -> half as far
    assert estimate_distance(0.60, 480, 518.0, 1.70) == pytest.approx(6.115 / 2, abs=0.01)


# distance agrees with the camera model
def test_distance_matches_the_pinhole_projection():
    # A 1.70 m person 3 m straight ahead appears fy * 1.70 / 3 px tall; the estimate must give 3 m back.
    h_px = 518.0 * 1.70 / 3.0
    assert estimate_distance(h_px / 480, 480, 518.0, 1.70) == pytest.approx(3.0)


# no distance when the height is unreliable
def test_with_distance_only_when_trustworthy():
    calib = make_calib()
    good = Measurement(detected=True, h=0.6, h_reliable=True)
    assert with_distance(good, calib, 1.7, 480).distance_m == pytest.approx(518 * 1.7 / 288)
    assert with_distance(replace_h(good, reliable=False), calib, 1.7, 480).distance_m is None   # feet cut
    assert with_distance(good, None, 1.7, 480).distance_m is None                               # no calibration
    assert with_distance(Measurement(detected=False), calib, 1.7, 480).distance_m is None


# copy of a measurement with a different height
def replace_h(m: Measurement, reliable: bool) -> Measurement:
    from dataclasses import replace
    return replace(m, h_reliable=reliable)


def test_find_corners_on_a_far_board_with_small_squares():
    """Regression (robot photos 2026-12-22): with ~10 px squares the old fixed 23 x 23 px refinement window let
    corners jump onto their neighbours (RMS 4.1 px). The window now follows the square size."""
    rvec, t = np.array([0.25, 0.3, 0.1]), np.array([-0.08, -0.05, 1.3])   # squares ~10 px
    gray = render_board(rvec, t)
    corners = find_corners(gray, COLS, ROWS)
    assert corners is not None
    expected, _ = cv2.projectPoints(board_points(COLS, ROWS, SQUARE_M), rvec, t, TRUE_K, None)
    err = np.linalg.norm(expected.reshape(-1, 1, 2) - corners.reshape(1, -1, 2), axis=2).min(axis=1)
    assert err.max() < 0.5
    assert corner_spacing(corners, COLS, ROWS) > 5       # no two corners on top of each other
