"""Minimal OpenNI2 reader for the Orbbec Astra, using Python's built-in ctypes (Linux / WSL only).

Role in the pipeline: gets colour frames from the robot's Astra camera. The plain Astra (USB 2bc5:0401) has no
webcam (UVC) interface, so OpenCV cannot open it; its colour stream is only available through Orbbec's OpenNI2
driver (installed by scripts/wsl/setup_astra.sh into ~/orbbec_openni2).

Why our own wrapper instead of the `primesense` package: primesense (2013, written for OpenNI 2.2) crashed with
heap corruption on stream creation against Orbbec's OpenNI2 build, while these direct calls worked first time
(colour 640x480 @ ~30 fps). See docs/DECISIONS.md. We only need ~8 C functions, so a small wrapper is simpler
to explain than debugging an unmaintained package.

C API reference: OpenNI2 `OniCAPI.h` / `OniCTypes.h` (function names and struct layouts used below).
"""

from __future__ import annotations

import ctypes as C
from pathlib import Path
from typing import Optional

import numpy as np

DEFAULT_OPENNI2_DIR = Path.home() / "orbbec_openni2"

# Constants from OniCTypes.h / OniEnums.h
SENSOR_IR, SENSOR_COLOR, SENSOR_DEPTH = 1, 2, 3
PIXEL_FORMAT_RGB888 = 200
STREAM_PROPERTY_VIDEO_MODE = 3
STREAM_PROPERTY_MIRRORING = 7
STATUS_OK, STATUS_TIME_OUT = 0, 102


class OniVersion(C.Structure):
    _fields_ = [("major", C.c_int), ("minor", C.c_int), ("maintenance", C.c_int), ("build", C.c_int)]


class OniVideoMode(C.Structure):
    _fields_ = [("pixelFormat", C.c_int), ("resolutionX", C.c_int), ("resolutionY", C.c_int), ("fps", C.c_int)]


class OniFrameHead(C.Structure):
    """The leading fields of the C struct OniFrame (we only read these; the library owns the memory)."""
    _fields_ = [("dataSize", C.c_int), ("data", C.c_void_p), ("sensorType", C.c_int),
                ("timestamp", C.c_uint64), ("frameIndex", C.c_int), ("width", C.c_int), ("height", C.c_int)]


class OpenNI2Error(RuntimeError):
    pass


class OpenNI2ColorCamera:
    """Opens the first OpenNI2 device and streams RGB colour frames.

    Usage:
        cam = OpenNI2ColorCamera(width=640, height=480, fps=30)
        cam.open()                      # also switches mirroring OFF (true view)
        result = cam.read()             # (image_bgr, device_timestamp_us), or None on timeout
        cam.close()
    """

    def __init__(self, width: int = 640, height: int = 480, fps: int = 30,
                 openni2_dir: Path | str = DEFAULT_OPENNI2_DIR) -> None:
        self.width, self.height, self.fps = width, height, fps
        self.openni2_dir = Path(openni2_dir)
        self._lib: Optional[C.CDLL] = None
        self._device = C.c_void_p()
        self._stream = C.c_void_p()
        self.version = ""

    # -- helpers --------------------------------------------------------------------------------------
    def _check(self, what: str, status: int) -> None:
        if status != STATUS_OK:
            detail = self._lib.oniGetExtendedError().decode(errors="replace")
            raise OpenNI2Error(f"{what} failed (status {status}): {detail}")

    # -- lifecycle ------------------------------------------------------------------------------------
    def open(self) -> None:
        lib_path = self.openni2_dir / "libOpenNI2.so"
        if not lib_path.is_file():
            raise OpenNI2Error(f"{lib_path} not found; run scripts/wsl/setup_astra.sh first")
        lib = C.CDLL(str(lib_path))
        lib.oniGetVersion.restype = OniVersion
        lib.oniGetExtendedError.restype = C.c_char_p
        self._lib = lib

        v = lib.oniGetVersion()
        self.version = f"{v.major}.{v.minor}.{v.maintenance}.{v.build}"
        self._check("oniInitialize", lib.oniInitialize(v.major * 1000 + v.minor))
        self._check("oniDeviceOpen (is the Astra attached to WSL?)", lib.oniDeviceOpen(None, C.byref(self._device)))
        self._check("oniDeviceCreateStream", lib.oniDeviceCreateStream(self._device, SENSOR_COLOR, C.byref(self._stream)))

        mode = OniVideoMode(PIXEL_FORMAT_RGB888, self.width, self.height, self.fps)
        self._check("set video mode", lib.oniStreamSetProperty(
            self._stream, STREAM_PROPERTY_VIDEO_MODE, C.byref(mode), C.sizeof(mode)))
        self._check("oniStreamStart", lib.oniStreamStart(self._stream))
        # The Astra mirrors its image by default (like a selfie camera). The robot needs the true view: a person
        # on the robot's left must appear on the left of the image, or it would turn the wrong way.
        # Checked 2026-12-17: with mirroring off, the lab's yellow door is on the left, as seen from behind the robot.
        self.mirroring = False

    def read(self, timeout_ms: int = 200) -> Optional[tuple[np.ndarray, int]]:
        """Wait up to `timeout_ms` for the next frame.

        Returns (BGR image copy, device timestamp in microseconds), or None if no frame arrived in time.
        The timeout matters for safety: without it a frozen or unplugged camera would block forever and the
        program could never notice that frames stopped (the stale-frame stop depends on that).
        """
        streams = (C.c_void_p * 1)(self._stream)
        ready = C.c_int(-1)
        status = self._lib.oniWaitForAnyStream(streams, 1, C.byref(ready), int(timeout_ms))
        if status == STATUS_TIME_OUT:
            return None
        self._check("oniWaitForAnyStream", status)

        frame = C.POINTER(OniFrameHead)()
        self._check("oniStreamReadFrame", self._lib.oniStreamReadFrame(self._stream, C.byref(frame)))
        try:
            f = frame.contents
            if f.dataSize != f.width * f.height * 3:
                raise OpenNI2Error(f"unexpected frame size {f.dataSize} for {f.width}x{f.height} RGB")
            rgb = np.ctypeslib.as_array(C.cast(f.data, C.POINTER(C.c_uint8)), shape=(f.height, f.width, 3))
            # Copy out before releasing: the library reuses this memory. OpenNI gives RGB, OpenCV expects BGR.
            bgr = rgb[:, :, ::-1].copy()
            return bgr, int(f.timestamp)
        finally:
            self._lib.oniFrameRelease(frame)

    @property
    def mirroring(self) -> bool:
        value, size = C.c_int(0), C.c_int(C.sizeof(C.c_int))
        self._check("get mirroring", self._lib.oniStreamGetProperty(
            self._stream, STREAM_PROPERTY_MIRRORING, C.byref(value), C.byref(size)))
        return bool(value.value)

    @mirroring.setter
    def mirroring(self, enabled: bool) -> None:
        value = C.c_int(1 if enabled else 0)
        self._check("set mirroring", self._lib.oniStreamSetProperty(
            self._stream, STREAM_PROPERTY_MIRRORING, C.byref(value), C.sizeof(value)))

    def close(self) -> None:
        lib = self._lib
        if lib is None:
            return
        if self._stream:
            lib.oniStreamStop(self._stream)
            lib.oniStreamDestroy(self._stream)
            self._stream = C.c_void_p()
        if self._device:
            lib.oniDeviceClose(self._device)
            self._device = C.c_void_p()
        lib.oniShutdown()
        self._lib = None
