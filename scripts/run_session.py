"""Run a photo session: the complete program (Phase 7). Every run is logged; photos and a contact sheet are saved.

Usage (from the project folder):
    python scripts/run_session.py --session test1                     # laptop webcam, dry run (prints commands)
    python scripts/run_session.py --session clip --file data/clips/stand_3m.mp4 --robot --no-prompt
                                                                      # replay a recorded clip, robot rules
    python scripts/run_session.py --session floor1 --robot            # robot camera (inside WSL), dry run
    python scripts/run_session.py --session floor1 --robot --sink kobuki --armed
        # DRIVES THE ROBOT. Only after the team has confirmed in the chat that the robot is on the floor in a
        # clear area (or on blocks). You also type "yes" in the terminal. SPACE in the window = e-stop.
    ... --on-blocks          # robot on a box, wheels in the air (runbook A4): the Kobuki sink's wheel-drop and
                             # cliff stops are switched off (hanging wheels are expected); everything else stays on
    ... --rotate-only        # Phase 11 step 1: no forward/back motion (max_lin = 0), turning only
    ... --k-ang 0.6 --k-lin 0.7   # try other gains without editing the config (recorded in meta.json)

Keys in the window: SPACE = e-stop (again = release), n = next run, g / b = judge the last photo good / bad,
q = quit. Before every run the terminal asks who / where / lighting (Enter keeps the previous answer).

Output: sessions/<session>/photos/, sessions/<session>/runNN/{log.csv, overlay.mp4, meta.json},
sessions/<session>/contact_sheet.jpg. Re-using a session name adds runs to it.
"""

from __future__ import annotations

import argparse
import dataclasses
import re
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))  # so `import photobot` works without installing it

from photobot.app import PhotoApp, run_loop, summary  # noqa: E402
from photobot.calibration import load_calibration  # noqa: E402
from photobot.config import DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH, load_config  # noqa: E402
from photobot.pose import PoseDetector  # noqa: E402
from photobot.sinks import make_sink  # noqa: E402
from photobot.sources import make_source  # noqa: E402

FIELDS = [("person", "Person (e.g. member A, outsider)"), ("start_position", "Start position (e.g. 3 m, 30 deg left)"),
          ("lighting", "Lighting (normal / dim / window behind)")]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--session", help="session folder name under sessions/ (default: date-time)")
    parser.add_argument("--robot", action="store_true", help="config/robot.yaml: Astra camera and robot rules")
    parser.add_argument("--file", type=Path, help="replay this video file instead of a camera")
    parser.add_argument("--sink", choices=["print", "kobuki"], default="print",
                        help="print = dry run (default); kobuki = drive the real base (needs --armed)")
    parser.add_argument("--armed", action="store_true", help="allow --sink kobuki to move the robot")
    parser.add_argument("--on-blocks", action="store_true",
                        help="with --sink kobuki: wheels in the air, so no wheel-drop / cliff stop")
    parser.add_argument("--rotate-only", action="store_true", help="no forward/back motion (control.max_lin = 0)")
    parser.add_argument("--k-ang", type=float, help="override control.k_ang for this session")
    parser.add_argument("--k-lin", type=float, help="override control.k_lin for this session")
    parser.add_argument("--no-prompt", action="store_true", help="do not ask for run details")
    parser.add_argument("--person", default="", help="run details used with --no-prompt")
    parser.add_argument("--start", default="", help="start position, used with --no-prompt")
    parser.add_argument("--lighting", default="", help="lighting, used with --no-prompt")
    parser.add_argument("--no-window", action="store_true", help="no window (clip replays, tests)")
    args = parser.parse_args()

    if args.sink == "kobuki":
        if not args.armed:
            print("--sink kobuki moves the real robot: add --armed (only after the team confirmed a clear area)")
            return 2
        if args.file is not None:
            print("--sink kobuki with --file makes no sense (the robot would react to a recording)")
            return 2
        question = ("Robot on a box with BOTH wheels in the air, nobody touching them? Type yes: " if args.on_blocks
                    else "Robot on the floor in a CLEAR area, someone ready at SPACE? Type yes: ")
        if input(question) != "yes":
            print("not confirmed: nothing sent")
            return 2

    if args.on_blocks and args.sink != "kobuki":
        print("--on-blocks only makes sense with --sink kobuki --armed")
        return 2
    cfg = load_config(DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH if args.robot else None)
    if args.on_blocks:   # test mode only: hanging wheels and "no floor" are expected on a box
        cfg = dataclasses.replace(cfg, kobuki=dataclasses.replace(cfg.kobuki, stop_on_wheel_drop=False,
                                                                  stop_on_cliff=False))
    control = cfg.control
    if args.rotate_only:
        control = dataclasses.replace(control, max_lin=0.0)    # the safety gate caps linear to 0
    if args.k_ang is not None:
        control = dataclasses.replace(control, k_ang=args.k_ang)
    if args.k_lin is not None:
        control = dataclasses.replace(control, k_lin=args.k_lin)
    cfg = dataclasses.replace(cfg, control=control)

    name = args.session or time.strftime("%Y%m%d-%H%M%S")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        print("session name: letters, digits, _ . - only")
        return 2
    session_dir = cfg.resolve_path(cfg.logging.session_dir) / name
    calib = load_calibration(cfg.resolve_path(cfg.camera.calibration_file)) if cfg.camera.calibration_file else None
    source_name = f"file:{args.file}" if args.file else cfg.camera.source

    answers = {"person": args.person, "start_position": args.start, "lighting": args.lighting}

    def ask_run_info(number: int) -> dict:
        if not args.no_prompt:
            print(f"\n--- run {number:02d} --- (Enter keeps the previous answer)")
            for key, question in FIELDS:
                reply = input(f"{question} [{answers[key]}]: ").strip()
                if reply:
                    answers[key] = reply
        return dict(answers)

    sink = make_sink(args.sink, cfg, armed=args.armed, on_blocks=args.on_blocks)
    app = PhotoApp(cfg, sink, session_dir, calib=calib, project_root=PROJECT_ROOT, source_name=source_name,
                   sink_name=args.sink, armed=args.armed)
    print(f"session {session_dir}  |  {'DRY RUN (printed only)' if args.sink == 'print' else 'ARMED: driving the Kobuki'}"
          + ("  |  ROTATE ONLY" if args.rotate_only else "")
          + ("  |  ON BLOCKS: wheel-drop and cliff stops OFF" if args.on_blocks else ""))
    try:
        source = make_source(cfg, file_path=args.file, realtime=True)
        with source, PoseDetector(cfg.pose, cfg.resolve_path(cfg.pose.model_path)) as detector:
            run_loop(app, source, detector, ask_run_info, show=not args.no_window, is_file=args.file is not None)
    except KeyboardInterrupt:
        print("\nCtrl+C: stopped")
    finally:
        app.close("program exit")      # no-op if run_loop already closed it; zero command either way
    print("\n" + summary(app))
    return 0


if __name__ == "__main__":
    sys.exit(main())
