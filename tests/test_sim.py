"""Tests for photobot.sim: the whole decision chain (measure -> state machine -> controller -> safety) in the
pinhole simulator, with the ROBOT config (34 cm camera tilted up, eased framing). Guide 6.5 + exit check."""

from __future__ import annotations

import math

import numpy as np
import pytest

from photobot.config import DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH, load_config
from photobot.sim import STARTS, PinholeCamera, Pose, Simulation, start_facing

CFG = load_config(DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH)


def test_camera_puts_camera_height_row_where_the_clip_has_it():
    # A point at the camera's own height, straight ahead, appears at 0.852 of the image height (3 m clip).
    cam = PinholeCamera(CFG.sim.focal_px, 640, 480, CFG.sim.camera_height_m, math.radians(CFG.sim.camera_pitch_deg))
    uv, front = cam.project(Pose(0, 0, 0), np.array([[3.0, 0.0, CFG.sim.camera_height_m]]))
    assert front[0] and uv[0, 0] == pytest.approx(0.5) and uv[0, 1] == pytest.approx(0.852, abs=0.005)


def test_camera_left_right():
    cam = PinholeCamera(500, 640, 480, 0.34, 0.0)
    uv, _ = cam.project(Pose(0, 0, 0), np.array([[3.0, 0.5, 0.34], [3.0, -0.5, 0.34]]))   # +y = robot's left
    assert uv[0, 0] < 0.5 < uv[1, 0]


def test_robot_turns_towards_a_person_on_its_left():
    sim = Simulation(CFG, start_facing(3.6, 0, -15), noise=False)   # looking 15 deg right of the person
    turns = [sim.step().cmd.angular for _ in range(5)]
    assert all(a >= 0 for a in turns) and max(turns) > 0


@pytest.mark.parametrize("start, sign", [((2.0, 0, 0), -1), ((5.0, 0, 0), +1)])
def test_robot_backs_away_when_close_and_approaches_when_far(start, sign):
    sim = Simulation(CFG, start_facing(*start), noise=False)
    d0 = math.hypot(sim.pose.x, sim.pose.y)
    for _ in range(60):
        sim.step()
    assert sign * (d0 - math.hypot(sim.pose.x, sim.pose.y)) > 0.3     # moved the right way by > 30 cm


def test_exit_check_nine_of_ten_starts_under_30_s():
    times = []
    for i, start in enumerate(STARTS):
        r = Simulation(CFG, start_facing(*start), seed=i).run()
        times.append(r.time_s if r.success else math.inf)
    good = sum(t < 30.0 for t in times)
    assert good >= 9, f"only {good}/10 under 30 s: {[round(t, 1) for t in times]}"


def test_lost_person_stops_within_lost_timeout_and_then_fails():
    gone = 4.0
    sim = Simulation(CFG, start_facing(5.0, 0, 10), seed=3, person_gone_at=gone)
    steps = sim.run().steps
    after = [s for s in steps if s.t >= gone]
    lost = next(s for s in after if s.state == "LOST_STOP")
    assert lost.t - gone <= CFG.safety.lost_timeout_s + 2 * CFG.sim.dt_s
    # from the first frame without the person, the commanded speed is zero
    assert all(s.cmd.linear == 0 and s.cmd.angular == 0 for s in after)
    assert steps[-1].state == "FAIL"
    assert steps[-1].t - lost.t == pytest.approx(CFG.safety.reacquire_window_s, abs=2 * CFG.sim.dt_s)


def test_robot_ends_close_to_the_target_size():
    r = Simulation(CFG, start_facing(5.0, 20, 15), seed=1).run()
    assert r.success
    last = [s for s in r.steps if s.state in ("HOLD", "CAPTURE") and s.detected][-1]
    assert abs(last.h / CFG.framing.target_h - 1) < CFG.framing.good_size_tol
    assert abs(last.x_c - 2 / 3) < CFG.framing.good_x_tol or abs(last.x_c - 1 / 3) < CFG.framing.good_x_tol
