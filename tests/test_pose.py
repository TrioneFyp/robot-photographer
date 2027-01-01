"""Tests for photobot.pose and photobot.overlay.

Tests that need the MediaPipe model skip if it is missing. The "person" test uses the locally recorded clip
data/clips/stand_3m.mp4 (not in git, team decision), so it skips on machines that do not have it.
"""

from __future__ import annotations

import numpy as np
import pytest

from photobot.config import load_config
from photobot.overlay import draw_skeleton, visibility_colour
from photobot.types import N_LANDMARKS, Frame, Landmarks

CFG = load_config()
MODEL = CFG.resolve_path(CFG.pose.model_path)
CLIP = CFG.resolve_path("data/clips/stand_3m.mp4")
needs_model = pytest.mark.skipif(not MODEL.is_file(), reason="pose model not downloaded")


# load the real pose model once
@pytest.fixture
def detector():
    from photobot.pose import PoseDetector
    with PoseDetector(CFG.pose, MODEL) as det:
        yield det


# empty picture: nobody
@needs_model
def test_blank_image_has_no_person(detector):
    frame = Frame(image=np.full((480, 640, 3), 128, dtype=np.uint8), t_capture=1.0, index=0)
    result = detector.detect(frame)
    assert result.detected is False
    assert result.points.shape == (N_LANDMARKS, 4)


# the model finds the person in the clip
@needs_model
@pytest.mark.skipif(not CLIP.is_file(), reason="local clip data/clips/stand_3m.mp4 not present")
def test_person_in_recorded_clip_is_found(detector):
    from photobot.sources import VideoFileSource
    with VideoFileSource(CLIP) as src:
        frames = [src.read() for _ in range(30)]
    results = [detector.detect(f) for f in frames]
    assert sum(r.detected for r in results) >= 28  # 295/295 when measured; allow a little slack
    last = results[-1]
    assert last.points.shape == (N_LANDMARKS, 4)
    assert 0.0 <= last.points[0, 0] <= 1.0  # nose x inside the image


# timestamps always go up
@needs_model
def test_timestamps_strictly_increase_even_for_equal_capture_times(detector):
    stamps = [detector.next_timestamp_ms(t) for t in (1.0, 1.0, 1.0004, 0.9, 2.0)]
    assert stamps == [1000, 1001, 1002, 1003, 2000]


# colour shows visibility
def test_visibility_colour_goes_red_to_green():
    assert visibility_colour(0.0) == (0, 0, 255)      # BGR red
    assert visibility_colour(0.5) == (0, 255, 255)    # yellow
    assert visibility_colour(1.0) == (0, 255, 0)      # green


# drawing does not crash
def test_draw_skeleton_handles_points_outside_image_and_no_person():
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    draw_skeleton(image, Landmarks.none())             # no person: draws nothing
    assert image.sum() == 0
    pts = np.zeros((N_LANDMARKS, 4), dtype=np.float32)
    pts[:, 0], pts[:, 1], pts[:, 3] = 0.5, np.linspace(-0.2, 1.3, N_LANDMARKS), 1.0  # some off-image
    draw_skeleton(image, Landmarks(points=pts, detected=True))
    assert image.sum() > 0
