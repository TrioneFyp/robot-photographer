"""'Be the robot' demo (Phase 6): the whole decision chain on a live camera. By default commands are PRINTED and
nothing moves; Phase 9 added `--sink kobuki --armed`, which drives the real base.

camera -> pose -> measure -> state machine (framing + controller) -> safety gate -> sink

One person holds the laptop LOW (like the robot's camera) and obeys the big arrow / the printed command
(turn left/right on the spot, step forward/back); the other person stands still. When the state reaches
DONE the program saves the photo. When the subject walks out of the picture, the screen must show LOST_STOP and
STOP within about lost_timeout_s (0.5 s).

Without --sink kobuki --armed this script can only print. (Phase 7's run_session.py replaces it.)

Usage:
    python scripts/servo_demo.py                  # laptop webcam, laptop rules, dry run
    python scripts/servo_demo.py --robot          # the robot's Astra (inside WSL), robot rules, dry run
    python scripts/servo_demo.py --file data/clips/stand_3m.mp4 --robot
    python scripts/servo_demo.py --robot --sink kobuki --armed
        # DRIVES THE ROBOT. Only after the team has confirmed in the chat: robot on the floor in a clear area
        # (or on blocks). You must also type "yes" in the terminal. SPACE in the window = e-stop.

Keys: SPACE = e-stop (press again to release), r = new attempt (after DONE / FAIL), q = quit.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))  # so `import photobot` works without installing it

import cv2  # noqa: E402

from photobot.config import DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH, load_config  # noqa: E402
from photobot.measure import Smoother, measure  # noqa: E402
from photobot.overlay import (STATE_COLOURS, draw_command, draw_framing, draw_measurement,  # noqa: E402
                              draw_skeleton, draw_status)
from photobot.pose import PoseDetector  # noqa: E402
from photobot.safety import SafetyGate  # noqa: E402
from photobot.sinks import describe, make_sink  # noqa: E402
from photobot.sources import VideoFileSource, make_source  # noqa: E402
from photobot.state_machine import StateMachine  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot", action="store_true", help="use config/robot.yaml (the robot's camera and rules)")
    parser.add_argument("--file", type=Path, help="run on this video file instead of a camera")
    parser.add_argument("--sink", choices=["print", "kobuki"], default="print",
                        help="print = dry run (default); kobuki = drive the real base (needs --armed)")
    parser.add_argument("--armed", action="store_true", help="allow --sink kobuki to move the robot")
    args = parser.parse_args()
    if args.sink == "kobuki":
        if not args.armed:
            print("--sink kobuki moves the real robot: add --armed (only after the team confirmed a clear area)")
            return 2
        if input("Robot on the floor in a CLEAR area (or on blocks), someone ready at SPACE? Type yes: ") != "yes":
            print("not confirmed: nothing sent")
            return 2

    cfg = load_config(DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH if args.robot else None)
    source = make_source(cfg, file_path=args.file, realtime=True)
    smoother = Smoother(cfg.framing.smoothing_alpha)
    sm = StateMachine(cfg)
    gate = SafetyGate(cfg.safety, cfg.control)
    sink = make_sink(args.sink, cfg, armed=args.armed)
    out_dir = cfg.resolve_path(cfg.logging.session_dir) / "servo_demo"
    window = "servo_demo - be the robot (SPACE = e-stop, r = new attempt, q = quit)"
    last_state = None

    print("DRY RUN: commands are printed only. Obey them by hand." if args.sink == "print"
          else "ARMED: driving the Kobuki. SPACE in the window = e-stop, q = quit (both stop the robot).")
    try:
        with source, PoseDetector(cfg.pose, cfg.resolve_path(cfg.pose.model_path)) as detector:
            while True:
                frame = source.read()
                if frame is None:
                    if isinstance(source, VideoFileSource):
                        break
                    continue
                landmarks = detector.detect(frame)
                aspect = frame.image.shape[1] / frame.image.shape[0]
                m = smoother.update(measure(landmarks, cfg.framing, aspect))
                now = time.monotonic()
                d = sm.update(m, frame.t_capture)
                safe, fired = gate.filter(d.command, d.info.state, frame_age_s=now - frame.t_capture,
                                          missing_s=sm.missing_s(frame.t_capture))
                sink.send(safe)

                if d.info.state != last_state:
                    print(f"--> {d.info.state}: {d.info.note}")
                    last_state = d.info.state
                if d.shoot:
                    out_dir.mkdir(parents=True, exist_ok=True)
                    path = out_dir / f"photo_{time.strftime('%Y%m%d-%H%M%S')}.jpg"
                    cv2.imwrite(str(path), frame.image)
                    print(f"PHOTO saved: {path}   (press r for a new attempt)")

                view = frame.image.copy()
                draw_skeleton(view, landmarks)
                draw_measurement(view, m)
                draw_framing(view, m, d.framing, cfg.framing)
                colour = STATE_COLOURS.get(d.info.state, (255, 255, 255))
                cv2.rectangle(view, (0, 0), (view.shape[1] - 1, view.shape[0] - 1), colour, 6)
                missing = sm.missing_s(frame.t_capture)
                draw_status(view, [
                    f"STATE {d.info.state}  ({frame.t_capture - d.info.entered_at:.1f} s)  {d.info.note}",
                    f"wants: {describe(d.command)}  [{d.command.reason}]",
                    ("SAFETY: " + ", ".join(fired)) if fired else "safety: ok",
                    f"good streak {d.framing.good_streak}/{cfg.framing.good_frames}   "
                    f"person missing {missing:.1f} s" if missing != float('inf') else "person never seen",
                    f"frame age {1000 * (now - frame.t_capture):.0f} ms" + (
                        f"   robot: {', '.join(sink.fired) or 'ok'}, battery "
                        f"{sink.base.sensors.battery_v:.1f} V" if args.sink == "kobuki" else "   (dry run)"),
                    "E-STOP LATCHED (SPACE to release)" if gate.estop_latched else "",
                ])
                draw_command(view, safe, cfg.control.max_lin, cfg.control.max_ang)
                cv2.imshow(window, view)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord(" "):
                    print("E-STOP", "LATCHED" if gate.toggle_estop() else "released")
                if key == ord("r"):
                    sm.reset()
                    smoother.reset()
                    print("new attempt")
    finally:
        sink.close()      # the last command is always STOP
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
