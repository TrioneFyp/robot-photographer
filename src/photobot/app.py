"""Main loop: source -> undistort -> pose -> measure -> smooth -> state machine (framing + controller) -> safety
gate -> sink, with logging, photos and the contact sheet (guide §2.1, Phase 7).

Role in the pipeline: the program itself. `scripts/run_session.py` builds the pieces and calls `run_loop`.

Two parts, so the logic can be tested without a camera:
  PhotoApp  one session: `start_run`, then `step(frame, landmarks)` once per frame, `end_run` (automatic at
            DONE / FAIL), `judge` (the human's verdict), `close` (ALWAYS sends and logs a zero command).
  run_loop  reads frames, runs the pose detector, shows the window, handles the keys:
            SPACE = e-stop toggle, n = next run, g / b = judge the last photo good / bad, q = quit.

Output folder (one per session):
  sessions/<session>/photos/run03_141502_score0.08.jpg (+ _overlay.jpg)   clean photo + debug copy
  sessions/<session>/run03/log.csv, overlay.mp4, meta.json                evidence per run (logger.py)
  sessions/<session>/contact_sheet.jpg                                    every run's photo (or FAIL frame)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from photobot import capture as C
from photobot.calibration import Undistorter, with_distance
from photobot.logger import RunLogger, config_snapshot, git_commit, read_meta, write_meta
from photobot.measure import Smoother, measure
from photobot.overlay import (draw_banner, draw_command, draw_framing, draw_measurement, draw_skeleton,
                              draw_state_border, draw_status)
from photobot.safety import SafetyGate
from photobot.sinks import describe
from photobot.state_machine import StateMachine
from photobot.types import Command, Frame, Landmarks

FINAL_STATES = {"DONE", "FAIL"}
KEYS_HELP = "SPACE e-stop | n next run | g/b judge photo | q quit"


@dataclass
class Run:
    number: int
    dir: Path
    logger: RunLogger
    info: dict                         # person, start_position, lighting (+ anything else the caller adds)
    wall_start: float
    t_start: Optional[float] = None    # frame time of the run's first frame
    photo: Optional[Path] = None
    time_to_shot: Optional[float] = None
    score_at_shot: Optional[float] = None
    n_cut_at_shot: Optional[int] = None
    end_state: Optional[str] = None
    end_note: str = ""
    frames: int = 0
    last_frame: Optional[np.ndarray] = None
    judgement: Optional[bool] = None


@dataclass
class StepResult:
    view: np.ndarray        # the debug view to show
    command: Command        # the SAFE command that was sent
    state: str
    shot: Optional[Path]    # photo saved on this frame
    run_over: bool


def verdict(auto_pass: bool, judgement: Optional[bool]) -> str:
    """PASS = photo within the time limit, nothing cut, and the human judged it well framed (guide Phase 12)."""
    if not auto_pass or judgement is False:
        return "FAIL"
    return "PASS" if judgement else "PASS?"


class PhotoApp:
    def __init__(self, cfg, sink, session_dir: Path, calib=None, clock: Callable[[], float] = time.monotonic,
                 project_root: Optional[Path] = None, source_name: str = "", sink_name: str = "",
                 armed: bool = False) -> None:
        self.cfg, self.sink, self.clock = cfg, sink, clock
        self.session_dir = Path(session_dir)
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.photos_dir = self.session_dir / "photos"
        self.calib = calib
        self.undistort = Undistorter(calib) if calib is not None else None
        self.sm = StateMachine(cfg)
        self.smoother = Smoother(cfg.framing.smoothing_alpha)
        self.gate = SafetyGate(cfg.safety, cfg.control)
        self.run: Optional[Run] = None
        self.last_run: Optional[Run] = None
        self.source_name, self.sink_name, self.armed = source_name, sink_name, armed
        self.git = git_commit(project_root) if project_root else None
        self.fps = 0.0
        self._last_frame_t: Optional[float] = None
        self.closed = False

    # ----------------------------------------------------------------------------------------------- runs

    def next_run_number(self) -> int:
        numbers = [int(p.name[3:]) for p in self.session_dir.glob("run[0-9]*") if p.is_dir() and p.name[3:].isdigit()]
        return max(numbers, default=0) + 1

    def start_run(self, info: Optional[dict] = None) -> Run:
        """New attempt: fresh state machine (SEARCH or SERVO), fresh smoothing; the e-stop latch is NOT reset."""
        if self.run is not None and self.run.end_state is None:
            self.end_run("FAIL", "aborted (new run started)")
        self.sink.send(Command.stop("new run"))
        number = self.next_run_number()
        run_dir = self.session_dir / f"run{number:02d}"
        logger = RunLogger(run_dir, video_fps=self.cfg.loop.target_hz, save_video=self.cfg.logging.save_overlay_video)
        self.sm.reset()  # TRIGGER: new run -> state machine restarts
        self.smoother.reset()
        self.run = Run(number, run_dir, logger, dict(info or {}), time.time())
        return self.run

    def end_run(self, state: str, note: str) -> None:
        run = self.run
        if run is None or run.end_state is not None:
            return
        run.end_state, run.end_note = state, note
        if run.photo is None and run.last_frame is not None:     # failed run: keep its last frame, labelled FAIL
            name = C.photo_filename(run.number, time.time(), None, fail=True)
            # TRIGGER: failed run -> save last frame as FAIL
            C.save_run_photo(self.photos_dir, name, run.last_frame, None)
        run.logger.close()
        self._write_meta(run)
        self.last_run = run
        self.update_contact_sheet()  # TRIGGER: run ended -> rebuild contact sheet

    def judge(self, good: bool) -> Optional[int]:
        """The human's verdict on the last finished run's photo (keys g / b). Returns the run number."""
        run = self.last_run
        if run is None:
            return None
        run.judgement = good
        self._write_meta(run)
        self.update_contact_sheet()
        return run.number

    def auto_pass(self, run: Run) -> bool:
        return (run.photo is not None and run.time_to_shot is not None
                and run.time_to_shot <= self.cfg.capture.timeout_s and run.n_cut_at_shot == 0)

    def _write_meta(self, run: Run) -> None:
        auto = self.auto_pass(run)
        meta = {
            "run": run.number, "session": self.session_dir.name, **run.info,
            "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(run.wall_start)),
            "source": self.source_name, "sink": self.sink_name, "armed": self.armed,
            "end_state": run.end_state, "end_note": run.end_note, "frames": run.frames,
            "photo": str(run.photo.relative_to(self.session_dir)) if run.photo else None,
            "time_to_shot_s": run.time_to_shot, "score_at_shot": run.score_at_shot,
            "n_cut_at_shot": run.n_cut_at_shot, "time_limit_s": self.cfg.capture.timeout_s,
            "auto_pass": auto, "human_judgement": run.judgement,
            "pass": None if (auto and run.judgement is None) else (auto and bool(run.judgement)),
            "git_commit": self.git, "config": config_snapshot(self.cfg),
        }
        write_meta(run.dir / "meta.json", meta)

    def sheet_entries(self) -> list[C.SheetEntry]:
        """One entry per finished run in this session folder (also runs from earlier program starts)."""
        entries = []
        for meta_path in sorted(self.session_dir.glob("run[0-9]*/meta.json")):
            meta = read_meta(meta_path)
            n = meta["run"]
            if meta.get("photo"):
                image = self.session_dir / meta["photo"]
            else:
                fails = sorted(self.photos_dir.glob(f"run{n:02d}_*_FAIL.jpg"))
                if not fails:
                    continue
                image = fails[-1]
            entries.append(C.SheetEntry(image, n, meta.get("time_to_shot_s"), meta.get("score_at_shot"),
                                        verdict(bool(meta.get("auto_pass")), meta.get("human_judgement"))))
        return entries

    def update_contact_sheet(self) -> Optional[Path]:
        entries = self.sheet_entries()
        if not entries:
            return None
        return C.save_contact_sheet(self.session_dir, entries, self.cfg.capture.contact_sheet_cols,
                                    self.cfg.capture.thumb_width)

    # ------------------------------------------------------------------------------------------- per frame

    def prepare(self, frame: Frame) -> Frame:
        """Undistort BEFORE pose detection (only with a calibration file)."""
        if self.undistort is None:
            return frame
        return Frame(self.undistort(frame.image), frame.t_capture, frame.index)

    def no_frame(self) -> None:
        """A live camera gave nothing this loop: stop (the safety gate would say 'stale frame' anyway)."""
        self.sink.send(Command.stop("no frame"))  # TRIGGER: no camera frame -> stop

    def step(self, frame: Frame, landmarks: Landmarks) -> StepResult:
        cfg, now = self.cfg, self.clock()
        H, W = frame.image.shape[:2]
        if self._last_frame_t is not None and frame.t_capture > self._last_frame_t:
            inst = 1.0 / (frame.t_capture - self._last_frame_t)
            self.fps = inst if self.fps == 0 else 0.8 * self.fps + 0.2 * inst
        self._last_frame_t = frame.t_capture

        raw = measure(landmarks, cfg.framing, W / H)  # TRIGGER: measure person
        # TRIGGER: smooth + distance
        m = with_distance(self.smoother.update(raw), self.calib, cfg.person.assumed_height_m, H)
        d = self.sm.update(m, frame.t_capture)  # TRIGGER: state machine: score, state, command
        frame_age = now - frame.t_capture
        missing = self.sm.missing_s(frame.t_capture)
        safe, fired = self.gate.filter(d.command, d.info.state, frame_age, missing)  # TRIGGER: safety gate
        self.sink.send(safe)  # TRIGGER: safe command -> wheels (or print)
        sink_rules = list(getattr(self.sink, "fired", []) or [])

        view = frame.image.copy()
        draw_skeleton(view, landmarks)
        draw_measurement(view, m)
        draw_framing(view, m, d.framing, cfg.framing)
        draw_state_border(view, d.info.state)
        run = self.run
        t_run = (frame.t_capture - run.t_start) if run is not None and run.t_start is not None else 0.0
        draw_status(view, [
            f"run {run.number:02d}  {t_run:4.1f} s  STATE {d.info.state}  {d.info.note}" if run else "no run",
            f"wants: {describe(d.command)}  [{d.command.reason}]",
            ("SAFETY: " + ", ".join(fired + sink_rules)) if (fired or sink_rules) else "safety: ok",
            f"good {d.framing.good_streak}/{cfg.framing.good_frames}  frame age {1000 * frame_age:.0f} ms  "
            f"{self.fps:.0f} fps",
            "E-STOP LATCHED (SPACE to release)" if self.gate.estop_latched else KEYS_HELP,
        ])
        draw_command(view, safe, cfg.control.max_lin, cfg.control.max_ang)

        shot = None
        if run is not None and run.end_state is None:
            if run.t_start is None:
                run.t_start, t_run = frame.t_capture, 0.0
            if d.shoot:  # TRIGGER: state machine says take photo
                name = C.photo_filename(run.number, time.time(), d.framing.score)
                shot = C.save_run_photo(self.photos_dir, name, frame.image, view)  # TRIGGER: photo saved
                run.photo, run.time_to_shot = shot, t_run
                run.score_at_shot, run.n_cut_at_shot = d.framing.score, m.n_cut
            run.logger.log({
                "t": t_run, "frame_idx": frame.index, "frame_age_ms": 1000 * frame_age, "fps": self.fps,
                "state": d.info.state, "detected": m.detected, "y_top": m.y_top, "y_bottom": m.y_bottom,
                "h": m.h, "h_reliable": m.h_reliable, "x_c": m.x_c, "x_target": d.framing.x_target,
                "size_err": d.framing.size_err, "x_err": d.framing.x_err, "n_cut": m.n_cut,
                "cut_parts": list(m.cut_parts), "score": d.framing.score, "good_streak": d.framing.good_streak,
                "cmd_lin_desired": d.command.linear, "cmd_ang_desired": d.command.angular,
                "cmd_lin_safe": safe.linear, "cmd_ang_safe": safe.angular, "safety_rules": ";".join(fired),
                "distance_m": m.distance_m, "advice": d.framing.advice, "sink_rules": ";".join(sink_rules),
                "note": d.info.note if shot is None else f"photo {shot.name}",
            })
            run.logger.video(view)
            run.frames += 1
            run.last_frame = frame.image
            if d.info.state in FINAL_STATES:  # TRIGGER: DONE / FAIL -> run ends
                self.end_run(d.info.state, d.info.note)

        run_over = run is None or run.end_state is not None
        if run is not None and run.end_state is not None:
            if run.photo is not None:
                draw_banner(view, f"PHOTO TAKEN ({run.time_to_shot:.1f} s) - g/b judge, n next run, q quit")
            else:
                draw_banner(view, f"FAIL: {run.end_note} - n next run, q quit", colour=(0, 0, 200))
        return StepResult(view, safe, d.info.state, shot, run_over)

    # ----------------------------------------------------------------------------------------------- exit

    def close(self, note: str = "program exit") -> None:
        """Every exit path ends here: zero command sent AND logged, run closed, sink closed (itself sends zero)."""
        if self.closed:
            return
        self.closed = True
        stop = Command.stop(note)
        try:
            self.sink.send(stop)  # TRIGGER: program exit -> stop
        finally:
            run = self.run
            if run is not None and run.end_state is None:
                run.logger.log({"t": (self.clock() - run.t_start) if run.t_start is not None else 0.0,
                                "state": "EXIT", "cmd_lin_safe": 0.0, "cmd_ang_safe": 0.0,
                                "cmd_lin_desired": 0.0, "cmd_ang_desired": 0.0,
                                "safety_rules": "exit", "note": f"{note}: zero command sent"})
                self.end_run("FAIL", note)
            self.sink.close()


def run_loop(app: PhotoApp, source, detector, ask_run_info: Callable[[int], dict], show: bool = True,
             window: str = "photobot (SPACE e-stop, n next run, g/b judge, q quit)", is_file: bool = False,
             max_frames: Optional[int] = None) -> None:
    """The live loop at loop.target_hz. Always ends with app.close() (zero command), also on Ctrl+C / errors."""
    period = 1.0 / app.cfg.loop.target_hz
    n = 0
    try:
        app.start_run(ask_run_info(app.next_run_number()))  # TRIGGER: first run starts
        while max_frames is None or n < max_frames:
            t0 = time.monotonic()
            frame = source.read()  # TRIGGER: new camera frame
            if frame is None:
                if is_file:
                    break                      # end of the clip
                app.no_frame()  # TRIGGER: no frame -> stop
                if show:
                    cv2.waitKey(1)
                continue
            frame = app.prepare(frame)
            res = app.step(frame, detector.detect(frame))  # TRIGGER: pose detection, then full pipeline
            n += 1
            key = -1
            if show:
                cv2.imshow(window, res.view)
                key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):  # TRIGGER: q -> quit
                break
            if key == ord(" "):  # TRIGGER: SPACE -> e-stop on / off
                print("E-STOP", "LATCHED" if app.gate.toggle_estop() else "released")
            if key in (ord("g"), ord("b")):  # TRIGGER: g / b -> judge photo
                judged = app.judge(key == ord("g"))
                if judged is not None:
                    print(f"run {judged:02d} judged {'GOOD' if key == ord('g') else 'BAD'}")
            if key == ord("n"):  # TRIGGER: n -> next run
                app.sink.send(Command.stop("waiting for the next run"))
                app.start_run(ask_run_info(app.next_run_number()))
            if res.shot is not None:
                print(f"PHOTO: {res.shot}")
            spare = period - (time.monotonic() - t0)
            if spare > 0 and not is_file:
                time.sleep(spare)
    finally:
        app.close("end of clip" if is_file else "program exit")  # TRIGGER: any exit -> stop robot
        if show:
            cv2.destroyAllWindows()


def summary(app: PhotoApp) -> str:
    lines = []
    for e in app.sheet_entries():
        t = "-" if e.time_to_shot is None else f"{e.time_to_shot:.1f} s"
        lines.append(f"run {e.run:02d}: {e.verdict:5s} time to shot {t}")
    sheet = app.session_dir / "contact_sheet.jpg"
    lines.append(f"contact sheet: {sheet}" if sheet.exists() else "no contact sheet (no finished runs)")
    return "\n".join(lines)
