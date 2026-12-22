"""Kobuki base check (Phase 9): read-only by default; motion tests only with --armed --on-blocks.

Run inside WSL (Ubuntu) after `usbipd attach --wsl --busid <Kobuki busid>` in an admin PowerShell.

    python scripts/kobuki_check.py                        # READ ONLY: battery, bumpers, wheel drops, versions,
                                                          #   feedback rate. Sends NO speed command.
    python scripts/kobuki_check.py --sign-test --armed --on-blocks
        # wheels in the air: turn LEFT 0.2 rad/s for 1 s, then FORWARD 0.05 m/s for 1 s; the encoders say
        # whether each wheel turned the right way (PASS / FAIL per step)
    python scripts/kobuki_check.py --speed-test --armed --on-blocks
        # 3 s each at the controller's top turn / forward / back speeds: real wheel speed vs commanded
    python scripts/kobuki_check.py --watchdog-test --armed --on-blocks
        # spins slowly, then the program "hangs" (stops sending): measures how fast the sink's watchdog stops it
    python scripts/kobuki_check.py --spin-until-killed --armed --on-blocks
        # spins slowly for up to 30 s and prints its process id: kill it from a second terminal with
        # `kill -9 <pid>` and WATCH the wheels: does the base stop by itself when commands stop arriving?

--on-blocks: the robot stands on a box with both wheels off the ground. It turns off the wheel-drop and cliff
stops (hanging wheels and "no floor" are expected then). Ctrl+C at any time = stop.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))  # so `import photobot` works without installing it

from photobot import kobuki as K  # noqa: E402
from photobot.config import DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH, load_config  # noqa: E402
from photobot.sinks import KobukiSink  # noqa: E402
from photobot.types import Command  # noqa: E402

STOP = Command.stop("stop")


def wheels_mm(base: K.KobukiBase, before: K.BasicSensors) -> tuple[float, float]:
    now = base.sensors
    return (K.encoder_delta(before.left_encoder, now.left_encoder) * K.MM_PER_TICK,
            K.encoder_delta(before.right_encoder, now.right_encoder) * K.MM_PER_TICK)


def drive(sink: KobukiSink, cmd: Command, seconds: float, trace: list | None = None,
          fired: set | None = None) -> None:
    """Send `cmd` for `seconds`, then STOP. Optionally record (time, left, right encoder) samples and the sink's
    own safety rules that fired (to explain a wheel that did not move)."""
    t0 = time.monotonic()
    end = t0 + seconds
    while time.monotonic() < end:
        sink.send(cmd)
        if trace is not None and sink.base.sensors is not None:
            trace.append((time.monotonic() - t0, sink.base.sensors.left_encoder, sink.base.sensors.right_encoder))
        if fired is not None and time.monotonic() - t0 > 0.15:
            fired.update(sink.fired)
        time.sleep(0.02)
    sink.send(STOP)


def wheel_speeds(trace: list) -> tuple[float, float, float | None]:
    """Peak left / right wheel speed (mm/s, over 0.2 s windows) and the time the first wheel started moving."""
    peak_l = peak_r = 0.0
    start = None
    for i, (t, l, r) in enumerate(trace):
        if start is None and (l != trace[0][1] or r != trace[0][2]):
            start = t
        j = next((k for k in range(i, len(trace)) if trace[k][0] - t >= 0.2), None)
        if j is not None:
            dt = trace[j][0] - t
            peak_l = max(peak_l, abs(K.encoder_delta(l, trace[j][1])) * K.MM_PER_TICK / dt)
            peak_r = max(peak_r, abs(K.encoder_delta(r, trace[j][2])) * K.MM_PER_TICK / dt)
    return peak_l, peak_r, start


def read_only(base: K.KobukiBase, seconds: float) -> None:
    base.write(K.request_extra())                      # versions + unique ID (not a motion command)
    n0, t0 = base.n_sensor_packets, time.monotonic()
    next_print = t0
    while time.monotonic() - t0 < seconds:
        if time.monotonic() >= next_print and base.sensors:
            print(base.sensors.summary())
            next_print += 0.5
        time.sleep(0.02)
    rate = (base.n_sensor_packets - n0) / (time.monotonic() - t0)
    print(f"\nfeedback: {rate:.0f} packets/s (spec: 50), bad checksums {base.parser.bad_checksums}")
    print(f"hardware {base.hardware_version}, firmware {base.firmware_version}, unique id {base.udid}")
    s = base.sensors
    if s and s.battery_v < 14.0:
        print(f"WARNING: battery {s.battery_v:.1f} V is low (full = 16.7 V): charge before motion tests")


def sign_test(sink: KobukiSink, base: K.KobukiBase) -> bool:
    ok = True
    steps = [("turn LEFT 0.2 rad/s for 1 s", Command(0.0, 0.2, "sign test"), "left wheel BACK, right wheel FORWARD",
              lambda l, r: l < -3 and r > 3),
             ("FORWARD 0.05 m/s for 1 s", Command(0.05, 0.0, "sign test"), "both wheels FORWARD",
              lambda l, r: l > 3 and r > 3)]
    for name, cmd, expect, check in steps:
        before = base.sensors
        trace, fired = [], set()
        drive(sink, cmd, 1.0, trace, fired)
        time.sleep(0.8)                                   # let the wheels come to rest
        left, right = wheels_mm(base, before)
        passed = check(left, right)
        ok &= passed
        wheel = 1000 * max(abs(cmd.linear), abs(cmd.angular) * sink.k.wheelbase_m / 2)
        peak_l, peak_r, start = wheel_speeds(trace)
        print(f"{name}: left wheel {left:+.0f} mm, right wheel {right:+.0f} mm  (expected: {expect}) -> "
              f"{'PASS' if passed else 'FAIL'}")
        print(f"    commanded wheel speed {wheel:.0f} mm/s; peak measured L {peak_l:.0f} / R {peak_r:.0f} mm/s; "
              f"first movement after {'-' if start is None else f'{start:.2f} s'}; "
              f"sink safety rules: {', '.join(sorted(fired)) or 'none'}")
        time.sleep(0.5)
    return ok


def speed_test(sink: KobukiSink, base: K.KobukiBase) -> bool:
    """3 s at each of the controller's top speeds (control.max_ang / max_lin / backup_speed): wheel speed in the
    last second (steady state) vs commanded. Information for tuning, always 'passes' unless a wheel stays still."""
    cfg = load_config(DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH).control
    ok = True
    for name, cmd in [(f"turn LEFT {cfg.max_ang} rad/s", Command(0.0, cfg.max_ang, "speed test")),
                      (f"FORWARD {cfg.max_lin} m/s", Command(cfg.max_lin, 0.0, "speed test")),
                      (f"BACK {cfg.backup_speed} m/s", Command(-cfg.backup_speed, 0.0, "speed test"))]:
        trace, fired = [], set()
        drive(sink, cmd, 3.0, trace, fired)
        time.sleep(1.0)
        last = [x for x in trace if x[0] >= trace[-1][0] - 1.0]
        dt = last[-1][0] - last[0][0]
        vl = K.encoder_delta(last[0][1], last[-1][1]) * K.MM_PER_TICK / dt
        vr = K.encoder_delta(last[0][2], last[-1][2]) * K.MM_PER_TICK / dt
        wheel = 1000 * max(abs(cmd.linear), abs(cmd.angular) * sink.k.wheelbase_m / 2)
        _, _, start = wheel_speeds(trace)
        ok &= abs(vl) > 1 and abs(vr) > 1
        print(f"{name}: commanded wheel speed {wheel:.0f} mm/s; last second L {vl:+.0f} / R {vr:+.0f} mm/s "
              f"({100 * (abs(vl) + abs(vr)) / 2 / wheel:.0f} %); first movement after "
              f"{'-' if start is None else f'{start:.2f} s'}; sink rules: {', '.join(sorted(fired)) or 'none'}")
        time.sleep(0.5)
    return ok


def watchdog_test(sink: KobukiSink, base: K.KobukiBase) -> bool:
    end = time.monotonic() + 2.0
    while time.monotonic() < end:                         # spin slowly, sending normally
        sink.send(Command(0.0, 0.3, "watchdog test"))
        time.sleep(0.05)
    t_hang = time.monotonic()                              # ... now the "program" stops sending anything
    print("spinning; the program now stops sending commands (simulated hang) ...")
    last, t_last_move = (base.sensors.left_encoder, base.sensors.right_encoder), t_hang
    while time.monotonic() - t_last_move < 0.5 and time.monotonic() - t_hang < 5.0:
        enc = (base.sensors.left_encoder, base.sensors.right_encoder)
        if enc != last:
            last, t_last_move = enc, time.monotonic()
        time.sleep(0.01)
    stopped_after = t_last_move - t_hang
    limit = sink.k.watchdog_s + 0.3
    passed = stopped_after <= limit
    print(f"wheels stopped {stopped_after:.2f} s after the last command (watchdog {sink.k.watchdog_s} s; "
          f"pass if <= {limit:.1f} s) -> {'PASS' if passed else 'FAIL'}   [sink: {', '.join(sink.fired)}]")
    return passed


def spin_until_killed(sink: KobukiSink) -> None:
    print(f"PID {os.getpid()}: spinning LEFT at 0.2 rad/s for up to 30 s.")
    print(f"In a second Ubuntu terminal run:   kill -9 {os.getpid()}")
    print("then watch the wheels: do they stop by themselves (within ~1 s), or keep turning?")
    drive(sink, Command(0.0, 0.2, "spin until killed"), 30.0)
    print("30 s passed without being killed: stopping.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seconds", type=float, default=5.0, help="read-only mode: how long to print (s)")
    parser.add_argument("--port", help="serial port (default: kobuki.port in the config)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--sign-test", action="store_true")
    mode.add_argument("--watchdog-test", action="store_true")
    mode.add_argument("--speed-test", action="store_true",
                      help="3 s each at the controller's top speeds: how fast do the wheels really go?")
    mode.add_argument("--spin-until-killed", action="store_true")
    parser.add_argument("--armed", action="store_true", help="allow motion commands")
    parser.add_argument("--on-blocks", action="store_true", help="the wheels are off the ground")
    args = parser.parse_args()

    cfg = load_config(DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH)
    kcfg = cfg.kobuki
    motion = args.sign_test or args.watchdog_test or args.spin_until_killed or args.speed_test
    if motion and not (args.armed and args.on_blocks):
        print("Motion tests need BOTH --armed and --on-blocks (robot on a box, wheels in the air).")
        return 2
    port = args.port or kcfg.port

    try:
        base = K.KobukiBase(port, kcfg.baud).open()
    except Exception as exc:   # most often: not attached to WSL, or no permission (dialout group)
        print(f"cannot open {port}: {exc}")
        print("Check: base switched on; `usbipd attach --wsl --busid <busid>` in admin PowerShell; "
              "`groups` in Ubuntu includes dialout.")
        return 1
    try:
        t0 = time.monotonic()
        while base.sensors is None and time.monotonic() - t0 < 1.0:
            time.sleep(0.02)
        if base.sensors is None:
            print(f"opened {port} but received no data from the base in 1 s: is it switched on?")
            return 1
        print(f"connected to {port}\n{base.sensors.summary()}\n")
        if not motion:
            read_only(base, args.seconds)
            return 0

        if base.sensors.bumper:
            print(f"NOTE: bumper pressed ({K.bits(base.sensors.bumper, K.BUMPER_NAMES)}): the bumper stop will "
                  "block FORWARD motion. Move the box so nothing touches the front bumper.")
        answer = input("Robot on a box, BOTH wheels in the air, nobody touching the wheels? Type yes: ")
        if answer.strip().lower() != "yes":
            print("not confirmed: nothing sent")
            return 2
        time.sleep(0.1)                                   # sensors NOW, not from when the program connected
        print("now:", base.sensors.summary())
        if (base.sensors.wheel_drop & 0x03) != 0x03:
            print("REFUSED: the base reports a wheel touching something (wheel drop must be right+left on blocks). "
                  "Nothing sent.")
            return 2
        blocks_cfg = dataclasses.replace(kcfg, stop_on_wheel_drop=False, stop_on_cliff=False)
        sink = KobukiSink(base, blocks_cfg, armed=True, on_blocks=True)
        try:
            if args.sign_test:
                ok = sign_test(sink, base)
            elif args.watchdog_test:
                ok = watchdog_test(sink, base)
            elif args.speed_test:
                ok = speed_test(sink, base)
            else:
                spin_until_killed(sink)
                ok = True
        finally:
            sink.close()
        print("\nresult:", "PASS" if ok else "FAIL", "- paste this output into the chat")
        return 0 if ok else 1
    except KeyboardInterrupt:
        print("\nCtrl+C: stopped")
        return 1
    finally:
        if motion:                                     # read-only mode never sends a speed command, not even zero
            try:
                base.write(K.base_control(0, 0))
            except Exception:
                pass
        base.close()


if __name__ == "__main__":
    sys.exit(main())
