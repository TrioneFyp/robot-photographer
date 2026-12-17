"""Frame sources: one interface for "give me the newest frame", whatever the camera is.

Role in the pipeline: step 1. Every later module asks a FrameSource for frames and never touches a camera
directly, so swapping the laptop webcam for the robot camera (Phase 9) is a one-line config change.

- FrameSource        the interface: open(), read() -> Frame | None, close().
- LatestFrameReader  background thread that keeps ONLY the newest frame of a live camera (see its docstring).
- LiveSource         shared base for live cameras: device + LatestFrameReader.
- WebcamSource       laptop / USB camera through OpenCV.
- OpenNI2Source      the robot's Orbbec Astra through OpenNI2 (Linux / WSL only).
- VideoFileSource    replays a recorded clip, either as fast as possible or in real time.
- make_source        builds the source named in config (camera.source).
"""

from __future__ import annotations

import abc
import math
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from photobot.config import Config
from photobot.openni2_camera import OpenNI2ColorCamera
from photobot.types import Frame

Clock = Callable[[], float]


class FrameSource(abc.ABC):
    """Anything that produces frames. Use as a context manager: `with source: frame = source.read()`."""

    @abc.abstractmethod
    def open(self) -> None:
        """Start the source. Raises RuntimeError if it cannot be opened."""

    @abc.abstractmethod
    def read(self) -> Optional[Frame]:
        """Return the newest frame not returned before, or None if there is none (yet, or any more)."""

    @abc.abstractmethod
    def close(self) -> None:
        """Release the camera / file. Safe to call twice."""

    def __enter__(self) -> "FrameSource":
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class LatestFrameReader:
    """Reads a live camera in a background thread and keeps only the newest frame.

    Why: cameras and network streams queue frames up. If the main loop is slower than the camera (pose
    detection takes ~50-100 ms) and reads frames one by one from that queue, it falls further and further
    behind: the robot would steer using where the person WAS a second ago. Instead this thread reads as fast
    as the camera delivers and overwrites a single slot; the main loop always gets the newest image, and older
    ones are dropped (counted in `dropped`).

    `grab` is any function that blocks until the next image arrives and returns it (or None on a failed read).
    """

    def __init__(self, grab: Callable[[], Optional[np.ndarray]], clock: Clock = time.monotonic,
                 name: str = "frame-reader") -> None:
        self._grab = grab
        self._clock = clock
        self._name = name
        self._cond = threading.Condition()
        self._latest: Optional[Frame] = None
        self._last_returned_index = -1
        self._next_index = 0
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self.dropped = 0          # frames overwritten before anyone read them
        self.failed_reads = 0     # grab() calls that returned no image

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._run, name=self._name, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while self._running:
            image = self._grab()
            t_capture = self._clock()  # stamped on arrival; the real exposure happened slightly earlier
            if image is None:
                self.failed_reads += 1
                time.sleep(0.01)  # avoid a busy loop if the camera has gone away
                continue
            with self._cond:
                self._latest = Frame(image=image, t_capture=t_capture, index=self._next_index)
                self._next_index += 1
                self._cond.notify_all()

    def read(self, timeout: float = 1.0) -> Optional[Frame]:
        """Wait up to `timeout` s for a frame newer than the last one returned; None if none arrives.

        Returning None (rather than the old frame again) lets the safety gate notice a frozen camera.
        """
        with self._cond:
            has_new = self._cond.wait_for(
                lambda: self._latest is not None and self._latest.index > self._last_returned_index,
                timeout=timeout,
            )
            if not has_new:
                return None
            frame = self._latest
            self.dropped += frame.index - self._last_returned_index - 1
            self._last_returned_index = frame.index
            return frame

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


class LiveSource(FrameSource):
    """Base for live cameras: subclasses open/close the device and grab one image; this class runs the
    LatestFrameReader so every live camera gets the same newest-frame-only behaviour."""

    def __init__(self, clock: Clock = time.monotonic, read_timeout_s: float = 0.1) -> None:
        # read_timeout_s must stay SHORTER than safety.stale_frame_s: while read() waits, the main loop cannot
        # send a stop command. make_source sets it to one loop period (1 / loop.target_hz).
        self._clock = clock
        self._read_timeout_s = read_timeout_s
        self._reader: Optional[LatestFrameReader] = None

    @abc.abstractmethod
    def _open_device(self) -> None:
        """Open the camera (raise RuntimeError if impossible)."""

    @abc.abstractmethod
    def _grab(self) -> Optional[np.ndarray]:
        """Wait for the next image from the device; None if none came (called by the reader thread only)."""

    @abc.abstractmethod
    def _close_device(self) -> None:
        """Release the camera."""

    def open(self) -> None:
        self._open_device()
        self._reader = LatestFrameReader(self._grab, clock=self._clock, name=type(self).__name__)
        self._reader.start()

    def read(self) -> Optional[Frame]:
        if self._reader is None:
            raise RuntimeError(f"{type(self).__name__}.read() called before open()")
        return self._reader.read(timeout=self._read_timeout_s)

    @property
    def dropped(self) -> int:
        return self._reader.dropped if self._reader else 0

    def close(self) -> None:
        # Stop the thread BEFORE releasing the camera, so the thread never reads a released camera.
        if self._reader is not None:
            self._reader.stop()
            self._reader = None
        self._close_device()


class WebcamSource(LiveSource):
    """Laptop or USB webcam via OpenCV."""

    def __init__(self, index: int = 0, width: int = 640, height: int = 480,
                 clock: Clock = time.monotonic, read_timeout_s: float = 0.1) -> None:
        super().__init__(clock, read_timeout_s)
        self.index = index
        self.width = width
        self.height = height
        self._cap: Optional[cv2.VideoCapture] = None

    def _open_device(self) -> None:
        cap = cv2.VideoCapture(self.index)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open webcam index {self.index} (run scripts/check_env.py)")
        # A request, not a guarantee: the driver picks the nearest size it supports.
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap = cap

    def _grab(self) -> Optional[np.ndarray]:
        ok, image = self._cap.read()
        return image if ok else None

    def _close_device(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class OpenNI2Source(LiveSource):
    """The robot's Orbbec Astra colour camera through OpenNI2 (Linux / WSL only; see openni2_camera.py).

    The Astra offers 640x480 colour only at 30 fps, so fps is fixed. Mirroring is switched off by the camera
    class (true view). `camera` can be replaced by a fake in tests.
    """

    FPS = 30
    GRAB_TIMEOUT_MS = 200  # the reader thread gives up after this, so a frozen camera is noticed, not waited on

    def __init__(self, width: int = 640, height: int = 480, clock: Clock = time.monotonic,
                 read_timeout_s: float = 0.1, camera: Optional[OpenNI2ColorCamera] = None) -> None:
        super().__init__(clock, read_timeout_s)
        self.width = width
        self.height = height
        self._camera = camera if camera is not None else OpenNI2ColorCamera(width, height, self.FPS)

    def _open_device(self) -> None:
        try:
            self._camera.open()
        except Exception as exc:
            raise RuntimeError(f"cannot open the Astra through OpenNI2: {exc}") from exc

    def _grab(self) -> Optional[np.ndarray]:
        result = self._camera.read(timeout_ms=self.GRAB_TIMEOUT_MS)
        return None if result is None else result[0]

    def _close_device(self) -> None:
        self._camera.close()


class VideoFileSource(FrameSource):
    """Replays a recorded clip.

    realtime=False: every frame, as fast as the program can take them (for tests and offline analysis).
    realtime=True : behaves like a live camera at the clip's frame rate: waits if the program is early, and
                    SKIPS frames if the program is late, exactly as LatestFrameReader does for a real camera.

    t_capture is the frame's position in the clip (index / fps) measured from when open() was called, so it
    always increases, which MediaPipe's VIDEO mode requires.
    """

    def __init__(self, path: Path | str, realtime: bool = False, clock: Clock = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.path = Path(path)
        self.realtime = realtime
        self._clock = clock
        self._sleep = sleep
        self._cap: Optional[cv2.VideoCapture] = None
        self._next_index = 0
        self._t_open = 0.0
        self.fps = 0.0
        self.frame_count = 0     # as reported by the file header; may be approximate for some codecs
        self.dropped = 0

    def open(self) -> None:
        if not self.path.is_file():
            raise RuntimeError(f"video file not found: {self.path}")
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise RuntimeError(f"cannot open video file: {self.path}")
        self._cap = cap
        fps = cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and fps > 0 else 30.0  # some files lack fps; 30 is the common default
        self.frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._next_index = 0
        self._t_open = self._clock()

    def read(self) -> Optional[Frame]:
        if self._cap is None:
            raise RuntimeError("VideoFileSource.read() called before open()")

        if self.realtime:
            # Which frame "should" be on screen now? Skip any we are too late for; wait if we are early.
            due_index = math.floor((self._clock() - self._t_open) * self.fps)
            while self._next_index < due_index:
                if not self._cap.grab():  # grab() skips a frame without decoding it (cheap)
                    return None
                self._next_index += 1
                self.dropped += 1
            wait = self._t_open + self._next_index / self.fps - self._clock()
            if wait > 0:
                self._sleep(wait)

        ok, image = self._cap.read()
        if not ok:
            return None  # end of clip
        frame = Frame(image=image, t_capture=self._t_open + self._next_index / self.fps, index=self._next_index)
        self._next_index += 1
        return frame

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


def make_source(cfg: Config, file_path: Path | str | None = None, realtime: bool = True,
                clock: Clock = time.monotonic) -> FrameSource:
    """Build the source named in cfg.camera.source. A file source needs `file_path`."""
    source = cfg.camera.source
    if file_path is not None or source == "file":
        if file_path is None:
            raise ValueError("camera.source is 'file' but no file path was given (use --file)")
        return VideoFileSource(file_path, realtime=realtime, clock=clock)
    # Live sources wait at most one loop period for a frame, so a frozen camera never freezes the control loop.
    read_timeout_s = 1.0 / cfg.loop.target_hz
    if source == "webcam":
        return WebcamSource(cfg.camera.webcam_index, cfg.camera.width, cfg.camera.height, clock=clock,
                            read_timeout_s=read_timeout_s)
    if source == "openni2":
        return OpenNI2Source(cfg.camera.width, cfg.camera.height, clock=clock, read_timeout_s=read_timeout_s)
    raise NotImplementedError(f"camera.source '{source}' is not implemented")
