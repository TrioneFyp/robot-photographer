"""Tests for photobot.analysis and the Phase 12 scripts (plot, summary table, failure bundle), on a session made
by the real PhotoApp driven by the simulator: one successful run, one failed run (person walks away)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

from photobot import analysis as A
from photobot.app import PhotoApp
from photobot.config import DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH, load_config
from photobot.sim import STARTS, Simulation, start_facing
from photobot.types import Command, Frame

CFG = load_config(DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH)
BLANK = np.full((480, 640, 3), 128, np.uint8)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


# a fake sink that ignores commands
class Sink:
    def send(self, cmd: Command) -> None:
        pass

    def close(self) -> None:
        pass


# make a simulated run to analyse
def simulate(app: PhotoApp, sim: Simulation, clock: list, seconds: float) -> None:
    dt = CFG.sim.dt_s
    for i in range(int(seconds / dt)):
        clock[0] = sim.t
        res = app.step(Frame(BLANK, sim.t, i), sim.observe())
        p = sim.pose
        p.x += res.command.linear * math.cos(p.theta) * dt
        p.y += res.command.linear * math.sin(p.theta) * dt
        p.theta += res.command.angular * dt
        sim.t += dt
        if res.run_over:
            break


# a temporary session folder with two runs
@pytest.fixture(scope="module")
def session(tmp_path_factory) -> Path:
    clock = [0.0]
    sess = tmp_path_factory.mktemp("sessions") / "tests1"
    app = PhotoApp(CFG, Sink(), sess, clock=lambda: clock[0])
    app.start_run({"person": "sim A", "start_position": "3.6 m", "lighting": "sim"})
    simulate(app, Simulation(CFG, start_facing(*STARTS[0]), seed=0), clock, 30)
    app.start_run({"person": "sim B", "start_position": "5 m, walks away", "lighting": "sim"})
    simulate(app, Simulation(CFG, start_facing(5.0, 0, 10), seed=3, person_gone_at=2.0), clock, 30)
    app.close()
    return sess


# runs load with the right states
def test_load_and_states(session):
    runs = A.session_runs(session)
    assert [r.number for r in runs] == [1, 2]
    assert runs[0].states[-1] == "DONE" and "LOST_STOP" in runs[1].states and runs[1].states[-1] == "FAIL"
    segs = A.state_segments(runs[1].states)
    assert segs[0][0] == 0 and segs[-1][2] == "FAIL"
    assert A.state_changes(["A", "A", "B", "B", "C"]) == [2, 4]


# pass status and results table
def test_pass_status_and_table(session):
    runs = A.session_runs(session)
    assert A.pass_status(runs[0].meta) == "NOT JUDGED" and A.pass_status(runs[1].meta) == "FAIL"
    table = A.results_table(runs)
    assert "Success rate: 0/2" in table and "not judged yet" in table and "sim B" in table
    A.judge_run(runs[0].dir, True)
    table = A.results_table(A.session_runs(session))
    assert "Success rate: 1/2 runs passed (50 %)" in table and "| PASS |" in table


# find the failure point and key frames
def test_failure_row_and_key_frames(session):
    run = A.session_runs(session)[1]
    k = A.failure_row(run)
    assert run.states[k] == "LOST_STOP"
    rows = A.key_frame_rows(run)
    assert rows[0] == 0 and len(rows) <= 5 and all(i < len(run.rows) for i in rows)


# plot and failure bundle files are created
def test_plot_and_failure_bundle(session):
    import failure_bundle
    run = A.session_runs(session)[1]
    assert A.plot_run(run, run.dir / "plot.png", CFG.framing.target_h).stat().st_size > 10_000
    out = failure_bundle.make_bundle(run.dir)
    names = {p.name for p in out.iterdir()}
    assert {"plot.png", "rows.csv", "bundle.md"} <= names
    assert any(n.startswith("frame_row") for n in names)            # frames read back from overlay.mp4
    assert "Which stage went wrong" in (out / "bundle.md").read_text(encoding="utf-8")


# text to number, and number to text
def test_num_and_fmt():
    assert math.isnan(A.num("")) and A.num("0.5") == 0.5
    assert A.fmt(None) == "-" and A.fmt(math.nan) == "-" and A.fmt(2.345, ".2f") == "2.35"
