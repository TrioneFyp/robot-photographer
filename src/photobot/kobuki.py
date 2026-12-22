"""Kobuki base over its USB serial cable: build command packets, read the sensor stream. No ROS.

Role in the pipeline: the lowest layer under `KobukiSink` (sinks.py). The laptop rides on the robot and is plugged
into the base's USB port (an FTDI USB-serial chip, /dev/ttyUSB0 in WSL; see docs/ROBOT_SETUP.md).

The protocol (Kobuki protocol specification, kobuki.readthedocs.io/en/devel/protocol.html):
  packet   = 0xAA 0x55 | length | payload | checksum      (115200 baud, 8N1, multi-byte values low byte first)
  length   = number of payload bytes;  checksum = XOR of the length byte and every payload byte
  payload  = one or more sub-payloads:  id | sub-length | data
Commands we send:   id 1 Base Control (speed mm/s, radius mm, both signed 16-bit), id 9 Request Extra (versions),
                    id 4 Sound Sequence (beeps).
Feedback (streamed by the base every 20 ms): id 1 Basic Sensor Data (bumpers, wheel drops, cliffs, encoders,
                    battery ...), id 10 / 11 / 19 hardware / firmware version and unique ID (only on request).

Everything above `KobukiBase` is pure (bytes in, bytes out) so it is unit-tested without a robot.
"""

from __future__ import annotations

import math
import struct
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

HEADER = b"\xaa\x55"

# Command sub-payload ids
CMD_BASE_CONTROL = 1
CMD_SOUND_SEQUENCE = 4
CMD_REQUEST_EXTRA = 9
# Feedback sub-payload ids
FB_BASIC_SENSORS = 1
FB_HARDWARE_VERSION = 10
FB_FIRMWARE_VERSION = 11
FB_UDID = 19
# Request Extra flags
REQUEST_HARDWARE = 0x01
REQUEST_FIRMWARE = 0x02
REQUEST_UDID = 0x08
# Sound sequences
SOUND_ON, SOUND_OFF, SOUND_RECHARGE, SOUND_BUTTON, SOUND_ERROR = 0, 1, 2, 3, 4

# Constants from kobuki_core (diff_drive.cpp): distance between the wheels, wheel radius, radians per tick.
WHEELBASE_M = 0.23
WHEEL_RADIUS_M = 0.035
TICK_TO_RAD = 0.002436916871363930187454
MM_PER_TICK = TICK_TO_RAD * WHEEL_RADIUS_M * 1000.0      # ~0.085 mm of wheel travel per encoder tick

INT16_MIN, INT16_MAX = -32768, 32767


# ----------------------------------------------------------------------------------------------- packets

def checksum(body: bytes) -> int:
    """XOR of every byte (body = the length byte + the payload)."""
    cs = 0
    for b in body:
        cs ^= b
    return cs


def packet(*subpayloads: bytes) -> bytes:
    """Wrap sub-payloads into one complete packet: header, length, payload, checksum."""
    payload = b"".join(subpayloads)
    body = bytes([len(payload)]) + payload
    return HEADER + body + bytes([checksum(body)])


def _int16(value: float) -> int:
    """Round towards zero and clamp into a signed 16-bit field (like kobuki_core's `bound`)."""
    return max(INT16_MIN, min(INT16_MAX, int(value)))


def base_control(speed_mm_s: float, radius_mm: float) -> bytes:
    """Base Control command. radius 0 = straight; radius 1 = turn on the spot (speed = wheel speed)."""
    return packet(struct.pack("<BBhh", CMD_BASE_CONTROL, 4, _int16(speed_mm_s), _int16(radius_mm)))


def request_extra(flags: int = REQUEST_HARDWARE | REQUEST_FIRMWARE | REQUEST_UDID) -> bytes:
    """Ask the base to send its hardware / firmware version and unique ID once."""
    return packet(struct.pack("<BBH", CMD_REQUEST_EXTRA, 2, flags))


def sound_sequence(sequence: int) -> bytes:
    return packet(struct.pack("<BBB", CMD_SOUND_SEQUENCE, 1, sequence))


# --- adapted from kobuki_core, src/driver/diff_drive.cpp, DiffDrive::velocityCommands (Yujin Robot, BSD) ---
def speed_radius(linear_m_s: float, angular_rad_s: float, wheelbase_m: float = WHEELBASE_M) -> tuple[int, int]:
    """Robot velocity (ROS convention: + forward, + turn LEFT) -> Kobuki (speed mm/s, radius mm).

    The base does not take (v, w) directly. It takes a speed and the radius of the circle to drive on
    (+ radius = centre of the circle on the robot's LEFT):
      - straight:            radius 0, speed = v
      - turn on the spot:    radius 1, speed = w * wheelbase / 2   (how fast each wheel moves)
      - arc:                 radius = v / w, speed = the OUTER wheel's speed = (radius +- wheelbase/2) * w
    """
    epsilon = 0.0001
    if abs(angular_rad_s) < epsilon:                                    # straight run
        return _int16(1000.0 * linear_m_s), 0
    radius = linear_m_s * 1000.0 / angular_rad_s
    if abs(linear_m_s) < epsilon or abs(radius) <= 1.0:                 # pure rotation
        return _int16(1000.0 * wheelbase_m * angular_rad_s / 2.0), 1
    half = 1000.0 * wheelbase_m / 2.0
    speed = (radius + half) * angular_rad_s if radius > 0 else (radius - half) * angular_rad_s
    return _int16(speed), _int16(radius)
# --- end ---


# ---------------------------------------------------------------------------------------------- feedback

@dataclass(frozen=True)
class BasicSensors:
    """Basic Sensor Data (feedback id 1, 15 bytes), streamed every 20 ms."""

    timestamp_ms: int
    bumper: int           # bits: 0x01 right, 0x02 centre, 0x04 left
    wheel_drop: int       # bits: 0x01 right, 0x02 left  (wheel hanging down = robot lifted)
    cliff: int            # bits: 0x01 right, 0x02 centre, 0x04 left
    left_encoder: int     # ticks, 0..65535, wraps; increases when the wheel turns forwards
    right_encoder: int
    left_pwm: int         # signed; negative = backwards
    right_pwm: int
    button: int
    charger: int          # 0 discharging, 2/6 docking charged/charging, 18/22 adapter charged/charging
    battery_v: float      # volts (16.7 V = full)
    overcurrent: int      # bits: 0x01 left wheel, 0x02 right wheel

    @staticmethod
    def parse(data: bytes) -> "BasicSensors":
        f = struct.unpack("<HBBBHHbbBBBB", data[:15])
        return BasicSensors(f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7], f[8], f[9], f[10] / 10.0, f[11])

    def summary(self) -> str:
        return (f"battery {self.battery_v:.1f} V ({CHARGER.get(self.charger, self.charger)})  "
                f"bumper {bits(self.bumper, BUMPER_NAMES)}  wheel drop {bits(self.wheel_drop, WHEEL_NAMES)}  "
                f"cliff {bits(self.cliff, BUMPER_NAMES)}  encoders L {self.left_encoder} R {self.right_encoder}")


BUMPER_NAMES = {0x01: "right", 0x02: "centre", 0x04: "left"}
WHEEL_NAMES = {0x01: "right", 0x02: "left"}
CHARGER = {0: "discharging", 2: "docked, charged", 6: "docked, charging", 18: "adapter, charged",
           22: "adapter, charging"}


def bits(value: int, names: dict[int, str]) -> str:
    on = [name for bit, name in names.items() if value & bit]
    return "+".join(on) if on else "-"


def encoder_delta(before: int, after: int) -> int:
    """Signed tick difference of a 16-bit wrapping counter (65530 -> 5 is +11, not -65525)."""
    return (after - before + 32768) % 65536 - 32768


def version_string(data: bytes) -> str:
    """Hardware / firmware version sub-payload: patch, minor, major, unused -> 'major.minor.patch'."""
    patch, minor, major = data[0], data[1], data[2]
    return f"{major}.{minor}.{patch}"


def split_subpayloads(payload: bytes) -> dict[int, bytes]:
    """payload -> {id: data}. Stops at a malformed sub-payload (the checksum was fine, so this is rare)."""
    out, i = {}, 0
    while i + 2 <= len(payload):
        sid, n = payload[i], payload[i + 1]
        if i + 2 + n > len(payload):
            break
        out[sid] = payload[i + 2:i + 2 + n]
        i += 2 + n
    return out


class PacketParser:
    """Turns the raw byte stream into packets. Bytes arrive in random-sized chunks, can start mid-packet and can
    be corrupted, so: find the header, wait until the whole packet is there, check the checksum (bad -> skip
    one byte and search again)."""

    def __init__(self) -> None:
        self.buf = bytearray()
        self.bad_checksums = 0

    def feed(self, data: bytes) -> list[dict[int, bytes]]:
        self.buf += data
        packets = []
        while True:
            start = self.buf.find(HEADER)
            if start < 0:
                del self.buf[:-1]          # keep a last 0xAA: it may be the first half of the next header
                break
            del self.buf[:start]
            if len(self.buf) < 3:
                break
            n = self.buf[2]
            if len(self.buf) < 3 + n + 1:
                break                      # rest of the packet not here yet
            body = bytes(self.buf[2:3 + n])
            if checksum(body) != self.buf[3 + n]:
                self.bad_checksums += 1
                del self.buf[:1]
                continue
            packets.append(split_subpayloads(body[1:]))
            del self.buf[:4 + n]
        return packets


# -------------------------------------------------------------------------------------- the serial link

class KobukiBase:
    """Owns the serial port: a background thread reads the feedback stream; `write` sends command packets.

    `port_factory(port, baud)` must return an object with read(n), write(bytes) and close() (pyserial's
    Serial; tests pass a fake). pyserial is imported only here, so nothing else needs it installed."""

    def __init__(self, port: str, baud: int = 115200, port_factory: Optional[Callable] = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.port_name, self.baud, self.clock = port, baud, clock
        self._factory = port_factory
        self.parser = PacketParser()
        self.sensors: Optional[BasicSensors] = None
        self.sensors_t: float = -math.inf          # clock time of the newest Basic Sensor Data
        self.n_sensor_packets = 0
        self.hardware_version: Optional[str] = None
        self.firmware_version: Optional[str] = None
        self.udid: Optional[str] = None
        self._serial = None
        self._write_lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def open(self) -> "KobukiBase":
        if self._factory is None:
            import serial  # pyserial (DECISIONS.md, Phase 9)
            self._serial = serial.Serial(self.port_name, self.baud, timeout=0.05)
        else:
            self._serial = self._factory(self.port_name, self.baud)
        self._running = True
        self._thread = threading.Thread(target=self._read_loop, name="kobuki-reader", daemon=True)
        self._thread.start()
        return self

    def _read_loop(self) -> None:
        while self._running:
            try:
                data = self._serial.read(64)
            except Exception:      # cable pulled / port closed: stop reading; sensors_t goes stale -> sink stops
                break
            if data:
                self.handle_bytes(data)

    def handle_bytes(self, data: bytes) -> None:
        for pkt in self.parser.feed(data):
            if FB_BASIC_SENSORS in pkt and len(pkt[FB_BASIC_SENSORS]) >= 15:
                self.sensors = BasicSensors.parse(pkt[FB_BASIC_SENSORS])
                self.sensors_t = self.clock()
                self.n_sensor_packets += 1
            if FB_HARDWARE_VERSION in pkt:
                self.hardware_version = version_string(pkt[FB_HARDWARE_VERSION])
            if FB_FIRMWARE_VERSION in pkt:
                self.firmware_version = version_string(pkt[FB_FIRMWARE_VERSION])
            if FB_UDID in pkt and len(pkt[FB_UDID]) >= 12:
                self.udid = "-".join(str(u) for u in struct.unpack("<III", pkt[FB_UDID][:12]))

    def feedback_age(self) -> float:
        return self.clock() - self.sensors_t

    def write(self, data: bytes) -> None:
        with self._write_lock:
            self._serial.write(data)

    def close(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=0.5)
        if self._serial is not None:
            self._serial.close()

    def __enter__(self) -> "KobukiBase":
        return self.open()

    def __exit__(self, *exc) -> None:
        self.close()
