"""PoseDetector: a thin wrapper around the MediaPipe Pose Landmarker (Tasks API, VIDEO mode).

Role in the pipeline: step 3 — turn a camera image into 33 body landmarks, or "no person".

How MediaPipe Pose works (two networks): a *detector* first finds where the person is; a *landmark model* then
places 33 points inside that region. In VIDEO mode MediaPipe re-uses the previous frame's person position and
skips the detector while tracking is good, which is why it is faster than treating every frame as a new photo.
VIDEO mode demands strictly increasing integer timestamps in milliseconds; detect() guarantees that.
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from photobot.config import PoseConfig
from photobot.types import N_LANDMARKS, Frame, Landmarks


class PoseDetector:
    """Usage: `with PoseDetector(cfg.pose, model_path) as det: landmarks = det.detect(frame)`."""

    def __init__(self, pose_cfg: PoseConfig, model_path: Path) -> None:
        if not Path(model_path).is_file():
            raise FileNotFoundError(f"pose model not found: {model_path} (run scripts/download_model.py)")
        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,  # the photographer follows one person
            min_pose_detection_confidence=pose_cfg.min_detection_confidence,
            min_pose_presence_confidence=pose_cfg.min_presence_confidence,
            min_tracking_confidence=pose_cfg.min_tracking_confidence,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self._last_ts_ms = -1
        self.last_inference_ms = 0.0  # time the last detect() spent inside MediaPipe

    def next_timestamp_ms(self, t_capture: float) -> int:
        """Capture time (s) -> integer ms, forced to be strictly increasing (VIDEO mode requires it)."""
        ts = int(round(t_capture * 1000.0))
        if ts <= self._last_ts_ms:  # two frames in the same millisecond, or a clock step backwards
            ts = self._last_ts_ms + 1
        self._last_ts_ms = ts
        return ts

    def detect(self, frame: Frame) -> Landmarks:
        # OpenCV images are BGR; MediaPipe expects RGB.
        rgb = cv2.cvtColor(frame.image, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = self.next_timestamp_ms(frame.t_capture)

        t0 = time.perf_counter()
        result = self._landmarker.detect_for_video(image, ts)
        self.last_inference_ms = (time.perf_counter() - t0) * 1000.0

        if not result.pose_landmarks:
            return Landmarks.none()
        person = result.pose_landmarks[0]
        points = np.array([[p.x, p.y, p.z, p.visibility] for p in person], dtype=np.float32)
        assert points.shape == (N_LANDMARKS, 4)
        return Landmarks(points=points, detected=True)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "PoseDetector":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
