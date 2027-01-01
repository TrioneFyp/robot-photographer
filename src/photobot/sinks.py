"""Velocity sinks: where a (safe) velocity command goes. PrintSink is the dry run and the DEFAULT.

Role in the pipeline: the only place a velocity command leaves the program.
  - PrintSink  (Phase 6): prints what the robot WOULD do; moves nothing. The default everywhere.
  - KobukiSink (Phase 9): drives the Kobuki base over its USB cable (kobuki.py). It refuses to start unless the
    program was started with --armed (CLAUDE.md safety rule 3), and it has its own last line of defence:
    watchdog, hard speed limits, bumper / cliff / wheel-drop stops, zero on exit.
Use `make_sink(name, cfg, armed)` so every program chooses a sink the same way.
"""

from __future__ import annotations

import math
import sys
import threading
import time
from typing import Callable, Optional, TextIO

from photobot.types import Command


def describe(cmd: Command) -> str:
    """A command in words, e.g. "turn LEFT 0.25 rad/s, FORWARD 0.08 m/s" (for people obeying it by hand)."""
    parts = []
    if abs(cmd.angular) > 1e-6:
        parts.append(f"turn {'LEFT' if cmd.angular > 0 else 'RIGHT'} {abs(cmd.angular):.2f} rad/s")
    if abs(cmd.linear) > 1e-6:
        parts.append(f"{'FORWARD' if cmd.linear > 0 else 'BACK'} {abs(cmd.linear):.2f} m/s")
    return ", ".join(parts) or "STOP"


class PrintSink:
    """Dry run: prints the command when its DIRECTION changes (e.g. turn left -> stop), and otherwise once every
    `repeat_s`, so the terminal stays readable at 10+ commands per second. Moves nothing."""

    def __init__(self, out: TextIO = sys.stdout, repeat_s: float = 1.0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.out, self.repeat_s, self.clock = out, repeat_s, clock
        self._last_text, self._last_t = None, -1e9
        self.last: Command = Command.stop("not started")

    def send(self, cmd: Command) -> None:
        self.last = cmd
        text = describe(cmd)
        direction = "".join(c for c in text if c.isalpha() or c == ",")   # the words without the numbers
        now = self.clock()
        if direction != self._last_text or now - self._last_t >= self.repeat_s:
            print(f"[dry run] {text:<40} ({cmd.reason})", file=self.out)
            self._last_text, self._last_t = direction, now

    def stop(self) -> None:
        """Called on exit: the last thing a sink does is a zero command."""
        self.send(Command.stop("program exit"))

    def close(self) -> None:
        self.stop()


class KobukiSink:
    """Sends commands to the Kobuki base. Defence in depth: the safety gate has already filtered the command;
    this sink checks again with what only the robot knows, on its OWN thread at `send_hz`:
      1. watchdog: no `send()` for watchdog_s (program hung / crashed loop)       -> zero
      2. no sensor data from the base for feedback_timeout_s (cable, power)    -> zero
      3. wheel drop (robot lifted)                                             -> zero
      4. bumper pressed / cliff seen                                           -> no forward motion
      5. hard limits hard_max_lin / hard_max_ang; NaN / infinity               -> clamp / zero
    `close()` always ends with several zero commands."""

    def __init__(self, base, kobuki_cfg, armed: bool, clock: Callable[[], float] = time.monotonic,
                 start_thread: bool = True, on_blocks: bool = False) -> None:
        """on_blocks: test mode for a robot on a box. The wheel-drop / cliff stops are expected to be off then
        (scripts do that), and this sink REFUSES to move unless BOTH wheels really hang in the air: a robot
        standing on a table or the floor in this mode gets zero (finding 2026-12-22: a run on a table)."""
        self.on_blocks = on_blocks
        if not armed:
            raise PermissionError("KobukiSink moves the real robot: start the program with --armed "
                                  "(and only after the team has confirmed a clear area or blocks)")
        self.base, self.k, self.clock = base, kobuki_cfg, clock
        self._lock = threading.Lock()
        self._wanted: Command = Command.stop("start")
        self._wanted_t: float = clock()
        self.output: Command = Command.stop("start")   # what was last written to the base
        self.fired: list[str] = []                     # which of the rules above changed it
        self._running = False
        self._thread: Optional[threading.Thread] = None
        if start_thread:
            self._running = True
            self._thread = threading.Thread(target=self._loop, name="kobuki-sender", daemon=True)
            self._thread.start()

    def send(self, cmd: Command) -> None:
        with self._lock:
            self._wanted, self._wanted_t = cmd, self.clock()

    def _loop(self) -> None:
        period = 1.0 / self.k.send_hz
        while self._running:
            self.tick()
            time.sleep(period)

    def decide(self) -> tuple[Command, list[str]]:
        """The command to write now, and the rules that changed it (pure apart from reading the clock)."""
        k, now = self.k, self.clock()
        with self._lock:
            cmd, t = self._wanted, self._wanted_t
        lin, ang, fired = cmd.linear, cmd.angular, []
        if not (math.isfinite(lin) and math.isfinite(ang)):
            return Command.stop("non-finite"), ["non-finite command"]
        if now - t > k.watchdog_s:
            return Command.stop("watchdog"), [f"watchdog: no command for {now - t:.2f} s"]
        if self.base.feedback_age() > k.feedback_timeout_s:
            return Command.stop("no feedback"), ["no data from the base"]
        s = self.base.sensors
        if self.on_blocks and (s is None or (s.wheel_drop & 0x03) != 0x03):
            return Command.stop("not on blocks"), ["on-blocks mode but a wheel touches something"]
        if s is not None and k.stop_on_wheel_drop and s.wheel_drop:
            return Command.stop("wheel drop"), ["wheel drop (robot lifted?)"]
        if s is not None and lin > 0 and ((k.stop_on_bumper and s.bumper) or (k.stop_on_cliff and s.cliff)):
            lin = 0.0
            fired.append("bumper" if (k.stop_on_bumper and s.bumper) else "cliff")
        if abs(lin) > k.hard_max_lin or abs(ang) > k.hard_max_ang:
            lin = max(-k.hard_max_lin, min(k.hard_max_lin, lin))
            ang = max(-k.hard_max_ang, min(k.hard_max_ang, ang))
            fired.append("hard limit")
        return Command(lin, ang, cmd.reason), fired

    def tick(self) -> None:
        from photobot.kobuki import base_control, speed_radius
        cmd, fired = self.decide()
        speed, radius = speed_radius(cmd.linear, cmd.angular, self.k.wheelbase_m)
        try:
            self.base.write(base_control(speed, radius))
        except Exception as exc:   # cable pulled: nothing more we can send; the base has stopped receiving
            fired = fired + [f"write failed: {exc}"]
        self.output, self.fired = cmd, fired

    def stop(self) -> None:
        self.send(Command.stop("stop"))

    def close(self) -> None:
        """Stop the sender thread, then send zero several times (one lost packet must not leave it moving)."""
        from photobot.kobuki import base_control
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        for _ in range(5):
            try:
                self.base.write(base_control(0, 0))
            except Exception:
                break
            time.sleep(0.02)
        self.output = Command.stop("closed")


def make_sink(name: str, cfg, armed: bool = False, on_blocks: bool = False):
    """'print' (default, dry run) or 'kobuki' (the real base; needs armed=True). Returns an object with
    send(cmd) and close(). For 'kobuki' it also opens the serial port and closes it with the sink."""
    if name == "print":
        return PrintSink()
    if name == "kobuki":
        if not armed:
            raise PermissionError("--sink kobuki needs --armed")
        from photobot.kobuki import KobukiBase
        base = KobukiBase(cfg.kobuki.port, cfg.kobuki.baud).open()
        deadline = time.monotonic() + 1.0          # wait for the first sensor packet (the base streams at 50 Hz)
        while base.sensors is None and time.monotonic() < deadline:
            time.sleep(0.02)
        if base.sensors is None:
            base.close()
            raise ConnectionError(f"no data from the Kobuki on {cfg.kobuki.port}: is it switched on and attached "
                                  "to WSL (usbipd attach)?")
        sink = KobukiSink(base, cfg.kobuki, armed=True, on_blocks=on_blocks)
        original_close = sink.close

        def close_both() -> None:
            original_close()
            base.close()

        sink.close = close_both
        return sink
    raise ValueError(f"unknown sink {name!r} (print or kobuki)")
