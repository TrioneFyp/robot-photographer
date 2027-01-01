"""Tests for photobot.kobuki (packets, velocity conversion, feedback parsing) and KobukiSink (its own safety
rules), with fake hardware. No robot or serial port needed."""

from __future__ import annotations

import math
import struct
from dataclasses import replace

import pytest

from photobot import kobuki as K
from photobot.config import load_config
from photobot.sinks import KobukiSink, make_sink
from photobot.types import Command

KCFG = load_config().kobuki


# --- packets -------------------------------------------------------------------------------------------

# exact bytes of a drive command
def test_base_control_bytes():
    # straight at 200 mm/s: AA 55 | len 6 | id 1, sub-len 4, C8 00, 00 00 | XOR(06 01 04 C8 00 00 00) = CB
    assert K.base_control(200, 0) == bytes.fromhex("AA 55 06 01 04 C8 00 00 00 CB")


# negative speeds are encoded correctly
def test_negative_values_are_signed_int16_low_byte_first():
    pkt = K.base_control(-100, -200)
    assert struct.unpack("<hh", pkt[5:9]) == (-100, -200)
    assert K.checksum(pkt[2:-1]) == pkt[-1]


# huge values are limited
def test_values_are_clamped_to_int16():
    assert struct.unpack("<hh", K.base_control(1e9, -1e9)[5:9]) == (32767, -32768)


# version request and sound commands
def test_request_extra_and_sound():
    assert K.request_extra(0x0B)[3:7] == bytes([9, 2, 0x0B, 0x00])
    assert K.sound_sequence(K.SOUND_ERROR)[3:6] == bytes([4, 1, 4])


# --- velocity -> speed / radius (ROS: + forward, + turn left) -------------------------------------------

# driving straight
def test_straight():
    assert K.speed_radius(0.1, 0.0) == (100, 0)
    assert K.speed_radius(-0.05, 0.0) == (-50, 0)


# turning on the spot
def test_turn_on_the_spot_left_and_right():
    # each wheel moves at w * b / 2 = 0.2 * 0.23 / 2 = 0.023 m/s
    assert K.speed_radius(0.0, 0.2) == (23, 1)
    assert K.speed_radius(0.0, -0.2) == (-23, 1)


# driving on a curve
def test_arcs():
    # forward + left: circle centre on the left (radius +200 mm), outer wheel speed (200 + 115) * 0.5
    assert K.speed_radius(0.1, 0.5) == (157, 200)
    assert K.speed_radius(0.1, -0.5) == (157, -200)        # forward + right
    assert K.speed_radius(-0.1, 0.5) == (-157, -200)       # backwards


# very large radius is limited
def test_very_gentle_turn_clamps_radius():
    speed, radius = K.speed_radius(0.1, 0.00011)
    assert radius == 32767 and speed > 0


# --- feedback parsing ----------------------------------------------------------------------------------

# build fake sensor data
def basic(bumper=0, wheel_drop=0, cliff=0, left=1000, right=2000, battery=167, ts=42) -> bytes:
    data = struct.pack("<HBBBHHbbBBBB", ts, bumper, wheel_drop, cliff, left, right, -5, 7, 0, 0, battery, 0)
    return bytes([K.FB_BASIC_SENSORS, 15]) + data


# wrap data into a packet
def feedback(*subs: bytes) -> bytes:
    return K.packet(*subs)


# read the sensor values
def test_basic_sensors_parse():
    s = K.BasicSensors.parse(basic(bumper=0x02, wheel_drop=0x01, left=65535)[2:])
    assert s.battery_v == pytest.approx(16.7) and s.bumper == 2 and s.wheel_drop == 1
    assert s.left_encoder == 65535 and s.left_pwm == -5 and s.timestamp_ms == 42
    assert "centre" in s.summary() and "right" in s.summary()


# parser survives bad input
def test_parser_handles_garbage_split_and_bad_checksum():
    good = feedback(basic(left=1), bytes([3, 3, 0, 0, 0]))         # basic sensors + docking IR
    bad = bytearray(feedback(basic(left=2)))
    bad[-1] ^= 0xFF
    stream = b"\x00\x13\xaa" + bytes(bad) + good + good
    p = K.PacketParser()
    out = p.feed(stream[:10]) + p.feed(stream[10:31]) + p.feed(stream[31:])
    assert len(out) == 2 and p.bad_checksums >= 1
    assert all(K.BasicSensors.parse(pk[1]).left_encoder == 1 and 3 in pk for pk in out)


# read version numbers and ID
def test_versions_and_udid():
    base = K.KobukiBase("fake")
    base.handle_bytes(feedback(bytes([10, 4, 4, 1, 1, 0]), bytes([11, 4, 0, 2, 1, 0]),
                               bytes([19, 12]) + struct.pack("<III", 1, 2, 3)))
    assert base.hardware_version == "1.1.4" and base.firmware_version == "1.2.0" and base.udid == "1-2-3"


# encoder counter wraps around
def test_encoder_delta_wraps():
    assert K.encoder_delta(65530, 5) == 11
    assert K.encoder_delta(5, 65530) == -11
    assert K.encoder_delta(100, 300) == 200


# reading works with a fake port
def test_base_reads_from_a_fake_serial_port():
    chunks = [feedback(basic(battery=150))[:7], feedback(basic(battery=150))[7:]]

    class FakeSerial:
        def __init__(self, *_):
            self.written = []

        def read(self, n):
            import time
            time.sleep(0.005)
            return chunks.pop(0) if chunks else b""

        def write(self, b):
            self.written.append(b)

        def close(self):
            pass

    with K.KobukiBase("fake", port_factory=FakeSerial) as base:
        for _ in range(200):
            if base.sensors is not None:
                break
            import time
            time.sleep(0.005)
        assert base.sensors is not None and base.sensors.battery_v == pytest.approx(15.0)
        base.write(K.base_control(0, 0))
        assert base._serial.written == [K.base_control(0, 0)]


# --- KobukiSink ----------------------------------------------------------------------------------------

# a fake robot base for the sink tests
class FakeBase:
    def __init__(self, **sensor_bits):
        self.sensors = K.BasicSensors.parse(basic(**sensor_bits)[2:])
        self.age = 0.0
        self.written: list[bytes] = []

    def feedback_age(self):
        return self.age

    def write(self, b):
        self.written.append(b)


# a fake clock that the test controls
class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


# a Kobuki sink on the fake base
def sink(base=None, **cfg):
    clock = Clock()
    return KobukiSink(base or FakeBase(), replace(KCFG, **cfg), armed=True, clock=clock, start_thread=False), clock


# the last command written, as (speed, radius)
def sent(base: FakeBase) -> tuple[int, int]:
    return struct.unpack("<hh", base.written[-1][5:9])


# no driving without --armed
def test_refuses_without_armed():
    with pytest.raises(PermissionError):
        KobukiSink(FakeBase(), KCFG, armed=False, start_thread=False)
    with pytest.raises(PermissionError):
        make_sink("kobuki", load_config(), armed=False)


# default sink only prints
def test_make_sink_default_is_print():
    assert type(make_sink("print", load_config())).__name__ == "PrintSink"


# command is converted and sent
def test_sends_the_command_as_speed_and_radius():
    s, _ = sink()
    s.send(Command(0.0, 0.2))
    s.tick()
    assert sent(s.base) == (23, 1) and s.fired == []


# watchdog stops the robot
def test_watchdog_zeroes_when_the_program_stops_sending():
    s, clock = sink()
    s.send(Command(0.1, 0.0))
    clock.t += KCFG.watchdog_s - 0.01
    s.tick()
    assert sent(s.base) == (100, 0)
    clock.t += 0.02
    s.tick()
    assert sent(s.base) == (0, 0) and s.fired[0].startswith("watchdog")


# no sensor data: stop
def test_no_feedback_from_base_stops():
    s, _ = sink()
    s.send(Command(0.1, 0.0))
    s.base.age = KCFG.feedback_timeout_s + 0.1
    s.tick()
    assert sent(s.base) == (0, 0)


# lifted robot stops
def test_wheel_drop_stops_unless_disabled_for_blocks():
    s, _ = sink(FakeBase(wheel_drop=0x03))
    s.send(Command(0.0, 0.2))
    s.tick()
    assert sent(s.base) == (0, 0)
    s, _ = sink(FakeBase(wheel_drop=0x03), stop_on_wheel_drop=False)
    s.send(Command(0.0, 0.2))
    s.tick()
    assert sent(s.base) == (23, 1)


# bumper: only backing is allowed
@pytest.mark.parametrize("sensor", [{"bumper": 0x02}, {"cliff": 0x04}])
def test_bumper_or_cliff_blocks_forward_but_allows_backing_away(sensor):
    s, _ = sink(FakeBase(**sensor))
    s.send(Command(0.1, 0.0))
    s.tick()
    assert sent(s.base) == (0, 0)
    s.send(Command(-0.05, 0.0))
    s.tick()
    assert sent(s.base) == (-50, 0)


# speed limits and invalid numbers
def test_hard_limits_and_nan():
    s, _ = sink()
    s.send(Command(1.0, 0.0))
    s.tick()
    assert sent(s.base) == (int(1000 * KCFG.hard_max_lin), 0) and "hard limit" in s.fired
    s.send(Command(math.nan, 0.0))
    s.tick()
    assert sent(s.base) == (0, 0)


# closing sends stop several times
def test_close_sends_zero_several_times():
    s, _ = sink()
    s.send(Command(0.1, 0.0))
    s.tick()
    s.close()
    assert s.base.written[-5:] == [K.base_control(0, 0)] * 5


def test_on_blocks_mode_refuses_unless_both_wheels_hang():
    """Finding 2026-12-22: an A4 run was made with the robot standing on a table. In on-blocks mode (wheel-drop
    and cliff stops off) the sink must not move a robot whose wheels touch something."""
    blocks = dict(stop_on_wheel_drop=False, stop_on_cliff=False)
    for drop, moves in [(0x00, False), (0x01, False), (0x02, False), (0x03, True)]:
        clock = Clock()
        s = KobukiSink(FakeBase(wheel_drop=drop), replace(KCFG, **blocks), armed=True, clock=clock,
                       start_thread=False, on_blocks=True)
        s.send(Command(0.0, 0.2))
        s.tick()
        assert (sent(s.base) != (0, 0)) == moves, drop
        if not moves:
            assert "touches" in s.fired[0]
