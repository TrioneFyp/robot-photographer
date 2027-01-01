"""Tests for photobot.geometry (Phase 10) and the simulator's use of a calibration."""

from __future__ import annotations

import math

import numpy as np
import pytest

from photobot.calibration import Calibration
from photobot.config import DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH, load_config
from photobot.geometry import CameraGeometry, distance_for_height, fits, min_fit_distance, tilt_from_row
from photobot.sim import PinholeCamera, Pose, Simulation, start_facing

CFG = load_config(DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH)
G = CameraGeometry(0.34, math.radians(18), 521.0, 240.0, 480)


# geometry and simulator agree
def test_same_model_as_the_simulator_camera():
    cam = PinholeCamera(521.0, 640, 480, 0.34, math.radians(18))
    for d, z in [(2.0, 1.7), (3.0, 0.02), (4.5, 0.9)]:
        uv, _ = cam.project(Pose(0, 0, 0), np.array([[d, 0.0, z]]))
        assert G.row(d, z) == pytest.approx(uv[0, 1])


# a point at camera height
def test_camera_height_point_and_level_camera():
    # level camera: a point at camera height is exactly on the centre row, at any distance
    level = CameraGeometry(0.34, 0.0, 500.0, 240.0, 480)
    assert level.row(3.0, 0.34) == pytest.approx(0.5)
    # tilted up 18 deg: the same point appears below the centre by fy * tan(18 deg)
    assert G.row(3.0, 0.34) * 480 == pytest.approx(240 + 521 * math.tan(math.radians(18)))


# find the tilt from an image row
def test_tilt_from_row_inverts_the_model():
    v = G.row(3.0, 0.34) * 480
    assert math.degrees(tilt_from_row(v, 240.0, 521.0)) == pytest.approx(18.0)
    assert tilt_from_row(240.0, 240.0, 521.0) == 0.0


# farther person looks smaller
def test_person_gets_smaller_and_fits_further_away():
    hs = [G.person(d, 1.70)[2] for d in (2.0, 3.0, 4.0, 5.0)]
    assert hs == sorted(hs, reverse=True)
    d_fit = min_fit_distance(G, 1.70, 0.05, 0.02)
    assert 2.5 < d_fit < 4.0
    assert fits(G, d_fit, 1.70, 0.05, 0.02) and not fits(G, d_fit - 0.05, 1.70, 0.05, 0.02)


# distance that gives the target size
def test_distance_for_target_height():
    d = distance_for_height(G, 1.70, 0.55)
    assert G.person(d, 1.70)[2] == pytest.approx(0.55, abs=1e-3)
    assert distance_for_height(G, 1.70, 5.0) is None


# simulator uses the calibration
def test_simulator_uses_calibration_focal_length_and_centre():
    K = np.array([[600.0, 0, 300.0], [0, 610.0, 250.0], [0, 0, 1]])
    calib = Calibration(K=K, dist=np.zeros(5), image_size=(640, 480), rms=0.3, n_images=15, square_mm=25.0,
                        board=(9, 6), per_image_error=[0.3] * 15, created="test")
    sim = Simulation(CFG, start_facing(3.0, 0, 0), calib=calib)
    assert sim.camera.f == 610.0 and sim.camera.cx == 300.0 and sim.camera.cy == 250.0
    assert Simulation(CFG, start_facing(3.0, 0, 0)).camera.f == CFG.sim.focal_px
