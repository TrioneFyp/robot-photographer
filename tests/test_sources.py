"""Tests for photobot.sources. No camera needed: clips are generated, live cameras are faked."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from photobot.config import DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH, load_config
from photobot.sources import LatestFrameReader, OpenNI2Source, VideoFileSource, WebcamSource, make_source

N_FRAMES = 30
FPS = 30.0


class FakeClock:
    """A clock the test controls. Calling sleep() moves time forward instead of waiting."""

    def __init__(self, t: float = 100.0) -> None:
        self.t = t
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.t += seconds


@pytest.fixture(scope="module")
def clip(tmp_path_factory) -> Path:
    """A 30-frame, 30 fps clip; frame i is a flat grey of brightness 8*i, so order can be checked."""
    path = tmp_path_factory.mktemp("clips") / "test_clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (160, 120))
    assert writer.isOpened()
    for i in range(N_FRAMES):
        writer.write(np.full((120, 160, 3), 8 * i, dtype=np.uint8))
    writer.release()
    return path


# read every frame from a source
def read_all(source) -> list:
    frames = []
    while (frame := source.read()) is not None:
        frames.append(frame)
    return frames


# --- VideoFileSource -------------------------------------------------------------------------------

# no frames are missed
def test_video_file_counts_every_frame(clip):
    with VideoFileSource(clip, realtime=False) as src:
        frames = read_all(src)
        assert src.fps == pytest.approx(FPS)
    assert len(frames) == N_FRAMES
    assert [f.index for f in frames] == list(range(N_FRAMES))


# frame order and size
def test_video_file_frames_in_order_and_correct_size(clip):
    with VideoFileSource(clip) as src:
        frames = read_all(src)
    assert frames[0].image.shape == (120, 160, 3)
    brightness = [float(f.image.mean()) for f in frames]
    # Compression changes values slightly, so allow a tolerance.
    assert brightness == pytest.approx([8 * i for i in range(N_FRAMES)], abs=6)


# time always goes forward
def test_video_file_timestamps_strictly_increase(clip):
    clock = FakeClock()
    with VideoFileSource(clip, clock=clock) as src:
        frames = read_all(src)
    times = [f.t_capture for f in frames]
    assert all(b > a for a, b in zip(times, times[1:]))  # MediaPipe VIDEO mode needs this
    assert times[1] - times[0] == pytest.approx(1 / FPS)


# early: wait
def test_video_file_realtime_waits_when_program_is_early(clip):
    clock = FakeClock()
    with VideoFileSource(clip, realtime=True, clock=clock, sleep=clock.sleep) as src:
        assert src.read().index == 0
        assert src.read().index == 1
    assert clock.sleeps == [pytest.approx(1 / FPS)]  # waited one frame period before frame 1


# late: skip frames
def test_video_file_realtime_skips_when_program_is_late(clip):
    clock = FakeClock()
    with VideoFileSource(clip, realtime=True, clock=clock, sleep=clock.sleep) as src:
        assert src.read().index == 0
        clock.t += 0.5  # the program was busy for half a second = 15 frames at 30 fps
        frame = src.read()
        assert frame.index == 15
        assert src.dropped == 14  # frames 1..14 were skipped, like a live camera would


# missing file is an error
def test_video_file_missing_raises(tmp_path):
    with pytest.raises(RuntimeError, match="not found"):
        VideoFileSource(tmp_path / "nope.mp4").open()


# --- LatestFrameReader -----------------------------------------------------------------------------

# old frames are dropped
def test_latest_frame_reader_returns_newest_and_counts_dropped():
    counter = {"n": 0}

    def fast_camera():
        time.sleep(0.002)  # a camera much faster than the reader
        counter["n"] += 1
        return np.full((4, 4, 3), counter["n"] % 256, dtype=np.uint8)

    reader = LatestFrameReader(fast_camera)
    reader.start()
    try:
        first = reader.read(timeout=1.0)
        time.sleep(0.1)  # a slow main loop
        second = reader.read(timeout=1.0)
    finally:
        reader.stop()
    assert first is not None and second is not None
    assert second.index > first.index + 1  # skipped straight to a newer frame
    assert reader.dropped == second.index - first.index - 1 + first.index
    assert second.t_capture > first.t_capture


# no repeated frames
def test_latest_frame_reader_never_returns_same_frame_twice():
    release = threading.Event()
    calls = {"n": 0}

    def one_frame_then_freeze():
        calls["n"] += 1
        if calls["n"] > 1:
            release.wait(timeout=2.0)  # camera "freezes" after the first frame
            return None
        return np.zeros((4, 4, 3), dtype=np.uint8)

    reader = LatestFrameReader(one_frame_then_freeze)
    reader.start()
    try:
        assert reader.read(timeout=1.0) is not None
        assert reader.read(timeout=0.1) is None  # no new frame -> None, so a frozen camera is noticed
    finally:
        release.set()
        reader.stop()


# --- make_source -----------------------------------------------------------------------------------

# config gives a webcam source
def test_make_source_webcam_from_config():
    cfg = load_config()
    src = make_source(cfg)
    assert isinstance(src, WebcamSource)
    assert (src.width, src.height) == (640, 480)
    # Safety: read() must never block longer than the stale-frame stop, or the loop could not send a stop.
    assert src._read_timeout_s == pytest.approx(1.0 / cfg.loop.target_hz)
    assert src._read_timeout_s < cfg.safety.stale_frame_s


# robot config gives the Astra
def test_make_source_robot_is_astra_with_safe_timeout():
    cfg = load_config(DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH)
    src = make_source(cfg)
    assert isinstance(src, OpenNI2Source)
    assert src._read_timeout_s < cfg.safety.stale_frame_s


# --- OpenNI2Source (with a fake Astra, so no camera or Linux needed) ----------------------------------

class FakeAstra:
    """Stands in for OpenNI2ColorCamera: gives `n_frames` frames, then times out (returns None) forever."""

    def __init__(self, n_frames: int) -> None:
        self.remaining = n_frames
        self.opened = self.closed = False

    def open(self) -> None:
        self.opened = True

    def read(self, timeout_ms: int = 200):
        if self.remaining <= 0:
            time.sleep(timeout_ms / 1000)  # like the real camera waiting, then giving up
            return None
        self.remaining -= 1
        time.sleep(0.005)
        return np.zeros((480, 640, 3), dtype=np.uint8), 0

    def close(self) -> None:
        self.closed = True


# stopped camera gives None
def test_openni2_source_delivers_frames_then_none_when_camera_stops():
    fake = FakeAstra(n_frames=3)
    src = OpenNI2Source(camera=fake, read_timeout_s=0.1)
    with src:
        assert fake.opened
        first = src.read()
        assert first is not None and first.image.shape == (480, 640, 3)
        time.sleep(0.1)                      # let the remaining frames arrive
        src.read()                           # newest of the rest
        assert src.read() is None            # camera stopped -> None within the timeout, not a hang
    assert fake.closed


# open errors are reported
def test_openni2_source_open_failure_is_reported():
    class BrokenAstra(FakeAstra):
        def open(self):
            raise OSError("libOpenNI2.so not found")

    with pytest.raises(RuntimeError, match="cannot open the Astra"):
        OpenNI2Source(camera=BrokenAstra(0)).open()


# a file path gives a video source
def test_make_source_file(clip):
    assert isinstance(make_source(load_config(), file_path=clip), VideoFileSource)


# read needs open first
def test_read_before_open_raises(clip):
    with pytest.raises(RuntimeError, match="before open"):
        VideoFileSource(clip).read()
