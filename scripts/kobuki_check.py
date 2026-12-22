"""Kobuki base check (Phase 9): read-only by default; motion tests only with --armed --on-blocks.

Run inside WSL (Ubuntu) after `usbipd attach --wsl --busid <Kobuki busid>` in an admin PowerShell.

    python scripts/kobuki_check.py                        # READ ONLY: battery, bumpers, wheel drops, versions,
                                                          #   feedback rate. Sends NO speed command.
    python scripts/kobuki_check.py --sign-test --armed --on-blocks
        # wheels in the air: turn LEFT 0.2 rad/s for 1 s, then FORWARD 0.05 m/s for 1 s; the encoders say
        # whether each wheel turned the right way (PASS / FAIL per step)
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


def drive(sink: KobukiSink, cmd: Command, seconds: float) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        sink.send(cmd)
        time.sleep(0.05)
    sink.send(STOP)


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
        drive(sink, cmd, 1.0)
        time.sleep(0.8)                                   # let the wheels come to rest
        left, right = wheels_mm(base, before)
        passed = check(left, right)
        ok &= passed
        print(f"{name}: left wheel {left:+.0f} mm, right wheel {right:+.0f} mm  (expected: {expect}) -> "
              f"{'PASS' if passed else 'FAIL'}")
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
    mode.add_argument("--spin-until-killed", action="store_true")
    parser.add_argument("--armed", action="store_true", help="allow motion commands")
    parser.add_argument("--on-blocks", action="store_true", help="the wheels are off the ground")
    args = parser.parse_args()

    cfg = load_config(DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH)
    kcfg = cfg.kobuki
    motion = args.sign_test or args.watchdog_test or args.spin_until_killed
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

        answer = input("Robot on a box, BOTH wheels in the air, nobody touching the wheels? Type yes: ")
        if answer.strip().lower() != "yes":
            print("not confirmed: nothing sent")
            return 2
        blocks_cfg = dataclasses.replace(kcfg, stop_on_wheel_drop=False, stop_on_cliff=False)
        sink = KobukiSink(base, blocks_cfg, armed=True)
        try:
            if args.sign_test:
                ok = sign_test(sink, base)
            elif args.watchdog_test:
                ok = watchdog_test(sink, base)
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
