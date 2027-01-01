"""Tests for the session runner (Phase 7): app.PhotoApp + run_loop, logger and contact sheet.

The simulator (sim.py) supplies the landmarks and moves the pretend robot with the app's SAFE commands, so a
whole run - search/servo/hold/capture, photo, log, meta.json, contact sheet - is checked without a camera."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import replace

import numpy as np
import pytest

from photobot import capture as C
from photobot.app import PhotoApp, run_loop, verdict
from photobot.config import DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH, load_config
from photobot.logger import COLUMNS, RunLogger, read_log
from photobot.sim import STARTS, Simulation, start_facing
from photobot.types import Command, Frame, Landmarks

BASE = load_config(DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH)
CFG = replace(BASE, logging=replace(BASE.logging, save_overlay_video=False))
BLANK = np.full((480, 640, 3), 128, np.uint8)


# remembers every command instead of moving a robot
class FakeSink:
    def __init__(self):
        self.sent: list[Command] = []
        self.closed = False

    def send(self, cmd):
        self.sent.append(cmd)

    def close(self):
        self.closed = True


# a fake clock that the test controls
class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def drive(app: PhotoApp, sim: Simulation, clock: Clock, seconds: float) -> list:
    """Feed simulated frames to the app and move the simulated robot with the app's safe command."""
    results, dt = [], CFG.sim.dt_s
    for i in range(int(seconds / dt)):
        clock.t = sim.t
        res = app.step(Frame(BLANK, sim.t, i), sim.observe())
        results.append(res)
        p, v, w = sim.pose, res.command.linear, res.command.angular
        p.x += v * math.cos(p.theta) * dt
        p.y += v * math.sin(p.theta) * dt
        p.theta += w * dt
        sim.t += dt
        if res.run_over:
            break
    return results


# build the app with fake parts
def new_app(tmp_path, cfg=CFG, sink=None):
    clock = Clock()
    return PhotoApp(cfg, sink or FakeSink(), tmp_path / "sess", clock=clock), clock


# a good run saves all its files
def test_full_run_gives_photo_log_meta_and_contact_sheet(tmp_path):
    app, clock = new_app(tmp_path)
    app.start_run({"person": "sim", "start_position": "3.6 m straight", "lighting": "sim"})
    results = drive(app, Simulation(CFG, start_facing(*STARTS[0]), seed=0), clock, 30)
    assert results[-1].state == "DONE" and sum(r.shot is not None for r in results) == 1
    run_dir = tmp_path / "sess" / "run01"
    rows = read_log(run_dir / "log.csv")
    assert list(rows[0].keys()) == COLUMNS and len(rows) == len(results)
    assert rows[-1]["state"] == "DONE" and any(r["note"].startswith("photo run01_") for r in rows)
    meta = json.loads((run_dir / "meta.json").read_text())
    assert meta["end_state"] == "DONE" and meta["auto_pass"] is True and meta["pass"] is None
    assert meta["person"] == "sim" and meta["config"]["control"]["k_lin"] == CFG.control.k_lin
    photo = tmp_path / "sess" / meta["photo"]
    assert photo.exists() and photo.with_name(photo.stem + "_overlay.jpg").exists()
    assert "score" in photo.name and (tmp_path / "sess" / "contact_sheet.jpg").exists()
    assert app.sheet_entries()[0].verdict == "PASS?"
    app.judge(True)
    assert json.loads((run_dir / "meta.json").read_text())["pass"] is True
    assert app.sheet_entries()[0].verdict == "PASS"


# no person: the run fails
def test_nobody_in_view_fails_and_keeps_the_last_frame(tmp_path):
    app, clock = new_app(tmp_path)
    app.start_run()
    t = 0.0
    while t < CFG.control.search_timeout_s + 1:
        clock.t = t
        res = app.step(Frame(BLANK, t, int(t * 10)), Landmarks.none())
        t += 0.1
        if res.run_over:
            break
    assert res.state == "FAIL" and res.command.linear == 0 and res.command.angular == 0
    fails = list((tmp_path / "sess" / "photos").glob("run01_*_FAIL.jpg"))
    assert len(fails) == 1
    assert [e.verdict for e in app.sheet_entries()] == ["FAIL"]


# closing the program stops the robot
def test_close_sends_and_logs_a_zero_command(tmp_path):
    sink = FakeSink()
    app, clock = new_app(tmp_path, sink=sink)
    app.start_run()
    drive(app, Simulation(CFG, start_facing(5.0, 0, 10), seed=1), clock, 1.0)   # still servoing
    app.close("ctrl+c")
    assert sink.sent[-1].linear == 0 and sink.sent[-1].angular == 0 and sink.closed
    last = read_log(tmp_path / "sess" / "run01" / "log.csv")[-1]
    assert last["state"] == "EXIT" and float(last["cmd_lin_safe"]) == 0 and float(last["cmd_ang_safe"]) == 0
    meta = json.loads((tmp_path / "sess" / "run01" / "meta.json").read_text())
    assert meta["end_state"] == "FAIL" and meta["end_note"] == "ctrl+c"
    app.close()                                     # second call does nothing
    assert len([c for c in sink.sent if c.reason == "program exit"]) == 0


# run numbers keep counting up
def test_new_run_aborts_the_current_one_and_numbers_continue_across_program_starts(tmp_path):
    app, clock = new_app(tmp_path)
    app.start_run()
    drive(app, Simulation(CFG, start_facing(5.0, 0, 10), seed=1), clock, 0.5)
    app.start_run()
    meta1 = json.loads((tmp_path / "sess" / "run01" / "meta.json").read_text())
    assert meta1["end_note"].startswith("aborted")
    app.close()
    app2, _ = new_app(tmp_path)
    assert app2.next_run_number() == 3


# e-stop keeps the robot still
def test_estop_zeroes_every_command(tmp_path):
    app, clock = new_app(tmp_path)
    app.gate.toggle_estop()
    app.start_run()
    results = drive(app, Simulation(CFG, start_facing(5.0, 0, 10), seed=2), clock, 2.0)
    assert all(r.command.linear == 0 and r.command.angular == 0 for r in results)
    assert "E-STOP" in read_log(tmp_path / "sess" / "run01" / "log.csv")[5]["safety_rules"]


# the robot stops even after an error
def test_run_loop_closes_on_errors(tmp_path):
    sink = FakeSink()
    app, _ = new_app(tmp_path, sink=sink)

    class Source:
        def __init__(self):
            self.n = 0

        def read(self):
            self.n += 1
            return Frame(BLANK, float(self.n), self.n)

    class BadDetector:
        def detect(self, frame):
            if frame.index == 3:
                raise RuntimeError("camera exploded")
            return Landmarks.none()

    with pytest.raises(RuntimeError):
        run_loop(app, Source(), BadDetector(), lambda n: {}, show=False, is_file=True)
    assert sink.closed and sink.sent[-1].linear == 0 and app.closed


# the main loop works with a recorded clip
def test_run_loop_with_a_clip_like_source(tmp_path):
    app, _ = new_app(tmp_path, cfg=BASE)            # with overlay video

    class Source:
        def __init__(self):
            self.frames = [Frame(BLANK, 0.1 * i, i) for i in range(5)]

        def read(self):
            return self.frames.pop(0) if self.frames else None

    class NoOne:
        def detect(self, frame):
            return Landmarks.none()

    run_loop(app, Source(), NoOne(), lambda n: {"person": "x"}, show=False, is_file=True)
    run_dir = tmp_path / "sess" / "run01"
    assert (run_dir / "overlay.mp4").stat().st_size > 0
    assert read_log(run_dir / "log.csv")[-1]["state"] == "EXIT"


# --- logger, contact sheet, verdict --------------------------------------------------------------------

# how values are written to the CSV
def test_logger_cells_and_unknown_columns(tmp_path):
    log = RunLogger(tmp_path / "r", video_fps=10, save_video=False)
    log.log({"t": 0.123456, "h": math.nan, "cut_parts": ["head top", "left foot"], "detected": True})
    with pytest.raises(KeyError):
        log.log({"not_a_column": 1})
    log.close()
    row = next(csv.DictReader(open(tmp_path / "r" / "log.csv")))
    assert row["t"] == "0.1235" and row["h"] == "" and row["cut_parts"] == "head top+left foot"
    assert row["detected"] == "1"


# contact sheet has the right size
def test_contact_sheet_grid(tmp_path):
    import cv2
    paths = []
    for i in range(5):
        p = tmp_path / f"p{i}.jpg"
        cv2.imwrite(str(p), BLANK)
        paths.append(p)
    entries = [C.SheetEntry(p, i + 1, 10.0 + i, 0.1, "PASS") for i, p in enumerate(paths)]
    sheet = C.contact_sheet(entries, cols=4, thumb_width=320)
    assert sheet.shape == (2 * (240 + C.CAPTION_H), 4 * 320, 3)


# photo names and PASS / FAIL
def test_photo_filename_and_verdict():
    import time
    t = time.mktime((2026, 12, 22, 14, 15, 2, 0, 0, -1))
    assert C.photo_filename(3, t, 0.0812) == "run03_141502_score0.08.jpg"
    assert C.photo_filename(3, t, None, fail=True) == "run03_141502_FAIL.jpg"
    assert verdict(True, None) == "PASS?" and verdict(True, True) == "PASS"
    assert verdict(True, False) == "FAIL" and verdict(False, True) == "FAIL"


def test_draw_command_with_a_zero_speed_limit():
    """--rotate-only sets control.max_lin = 0: drawing the command arrow must not divide by zero (2026-12-22)."""
    import numpy as np
    from photobot.overlay import draw_command
    from photobot.types import Command
    img = np.zeros((480, 640, 3), np.uint8)
    draw_command(img, Command(0.0, 0.3, "turn"), 0.0, 0.4)
    draw_command(img, Command(0.1, 0.0, "fwd"), 0.0, 0.0)
    draw_command(img, Command(0.5, -2.0, "beyond the limits"), 0.12, 0.4)   # arrow stays inside the circle
