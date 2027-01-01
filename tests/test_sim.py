"""Tests for photobot.sim: the whole decision chain (measure -> state machine -> controller -> safety) in the
pinhole simulator, with the ROBOT config (34 cm camera tilted up, eased framing). Guide 6.5 + exit check."""

from __future__ import annotations

import math

import numpy as np
import pytest

from photobot.config import DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH, load_config
from photobot.sim import STARTS, PinholeCamera, Pose, Simulation, start_facing

CFG = load_config(DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH)


def test_camera_matches_the_floor_run_log():
    """Calibrated camera + measured tilt: a 1.70 m person 3.1 m away spans head top ~0.06 .. feet ~0.586,
    as logged in sessions/c2/run02 (2026-12-22, h 0.52)."""
    from photobot.calibration import load_calibration
    calib = load_calibration(CFG.resolve_path(CFG.camera.calibration_file))
    cam = PinholeCamera(calib.fy, 640, 480, CFG.sim.camera_height_m, math.radians(CFG.sim.camera_pitch_deg),
                        float(calib.K[0][2]), float(calib.K[1][2]))
    uv, front = cam.project(Pose(0, 0, 0), np.array([[3.1, 0.0, 1.70], [3.1, 0.0, 0.0]]))
    assert front.all()
    assert uv[0, 1] == pytest.approx(0.06, abs=0.02) and uv[1, 1] == pytest.approx(0.586, abs=0.02)


# left and right are not swapped
def test_camera_left_right():
    cam = PinholeCamera(500, 640, 480, 0.34, 0.0)
    uv, _ = cam.project(Pose(0, 0, 0), np.array([[3.0, 0.5, 0.34], [3.0, -0.5, 0.34]]))   # +y = robot's left
    assert uv[0, 0] < 0.5 < uv[1, 0]


# turns the right way
def test_robot_turns_towards_a_person_on_its_left():
    sim = Simulation(CFG, start_facing(3.6, 0, -15), noise=False)   # looking 15 deg right of the person
    turns = [sim.step().cmd.angular for _ in range(5)]
    assert all(a >= 0 for a in turns) and max(turns) > 0


# drives the right way
@pytest.mark.parametrize("start, sign", [((2.8, 0, 0), -1), ((5.0, 0, 0), +1)])   # 2.8 m: closest start the level camera sees
def test_robot_backs_away_when_close_and_approaches_when_far(start, sign):
    sim = Simulation(CFG, start_facing(*start), noise=False)
    d0 = math.hypot(sim.pose.x, sim.pose.y)
    for _ in range(60):
        sim.step()
    assert sign * (d0 - math.hypot(sim.pose.x, sim.pose.y)) > 0.3     # moved the right way by > 30 cm


CLOSEST_VISIBLE_M = 2.5   # level camera at 34 cm: nearer than this the head is above the picture (C2, 2026-12-22)


def test_exit_check_starts_the_camera_can_see():
    """Guide exit check (9/10 under 30 s) with the calibrated camera, the measured tilt and the wheel model.
    The real camera cannot see a person nearer than ~2.5 m (head above the picture, so no pose detection), so
    the starts at 1.6 m and 2.0 m are outside what this robot can do (DECISIONS.md, "The real camera tilt").
    Here: at least 7 of the 8 starts from 2.5 m outwards give a photo within 30 s."""
    from photobot.calibration import load_calibration
    calib = load_calibration(CFG.resolve_path(CFG.camera.calibration_file))
    times = []
    for i, start in enumerate(STARTS):
        if start[0] < CLOSEST_VISIBLE_M:
            continue
        r = Simulation(CFG, start_facing(*start), seed=i, calib=calib).run()
        times.append(r.time_s if r.success else math.inf)
    good = sum(t < 30.0 for t in times)
    assert len(times) == 8 and good >= 7, f"only {good}/{len(times)} under 30 s: {[round(t, 1) for t in times]}"


def test_too_close_to_see_fails_without_driving_at_the_person():
    """A person too close for the camera is never detected: the robot searches (turns on the spot), gives up
    with FAIL, and never drives forward or back."""
    from photobot.calibration import load_calibration
    calib = load_calibration(CFG.resolve_path(CFG.camera.calibration_file))
    for i, start in enumerate(STARTS):
        if start[0] >= CLOSEST_VISIBLE_M:
            continue
        r = Simulation(CFG, start_facing(*start), seed=i, calib=calib).run()
        assert not r.success
        assert all(s.cmd.linear == 0.0 for s in r.steps)


# lost person: stop, then fail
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


# final size is near the target
def test_robot_ends_close_to_the_target_size():
    r = Simulation(CFG, start_facing(5.0, 20, 15), seed=1).run()
    assert r.success
    last = [s for s in r.steps if s.state in ("HOLD", "CAPTURE") and s.detected][-1]
    assert abs(last.h / CFG.framing.target_h - 1) < CFG.framing.good_size_tol
    assert abs(last.x_c - 0.5) < CFG.framing.good_x_tol            # centred (framing.x_target: center)


def test_rotate_only_small_error_needs_the_minimum_turn():
    """Floor run C1 (2026-12-22): 0.06 rad/s commands did not move the wheels (dead zone ~12 mm/s), so the
    robot stood with a small error for ever. The simulator with the measured wheel model shows the same, and
    control.min_ang fixes it."""
    import dataclasses as dc
    for min_ang, should_finish in [(0.0, False), (CFG.control.min_ang, True)]:
        cfg = dc.replace(CFG, control=dc.replace(CFG.control, min_ang=min_ang, max_lin=0.0, backup_speed=0.0))
        cfg = dc.replace(cfg, sim=dc.replace(cfg.sim, max_time_s=15.0))
        from photobot.calibration import load_calibration
        calib = load_calibration(CFG.resolve_path(CFG.camera.calibration_file))
        r = Simulation(cfg, start_facing(3.5, 0, -5.0), noise=False, calib=calib).run()    # 0.064 off the centre
        assert r.success == should_finish, (min_ang, r.final_state)
