"""Tests for photobot.capture: the photo trigger rule and saving. Synthetic poses + fake times; no camera."""

from __future__ import annotations

import json

import numpy as np
import pytest

from photobot import types as T
from photobot.capture import (PhotoTrigger, Status, body_score, facing_camera, new_session_dir, save_photo,
                              standing_upright, whole_body_visible)
from photobot.config import load_config
from photobot.types import N_LANDMARKS, Landmarks

MIN_VIS = 0.5
FPS = 8.0  # frames every 0.125 s: exact in binary floating point, so "0.5 s later" is exactly 4 frames


RATIO, HEAD_K = 1.0, 0.6  # min_leg_torso_ratio, head_top_k (fixed here so these tests do not move with tuning)
FACING_MIN, ASPECT = 0.35, 640 / 480


def pose(nose_y: float = 0.3, shoulder_y: float = 0.4, hip_y: float = 0.6, feet_y: float = 0.9,
         ankle_vis: float = 0.9, shoulder_half_width: float = 0.05) -> Landmarks:
    """A person in the middle of the picture; by default standing (legs 0.3 tall, torso 0.2 -> ratio 1.5)."""
    pts = np.zeros((N_LANDMARKS, 4), dtype=np.float32)
    pts[:, 0] = 0.5
    # facing the camera: the person's left shoulder/hip on the image's right (0 width = side-on)
    pts[[T.LEFT_SHOULDER, T.LEFT_HIP], 0] = 0.5 + shoulder_half_width
    pts[[T.RIGHT_SHOULDER, T.RIGHT_HIP], 0] = 0.5 - shoulder_half_width
    pts[:, 3] = 0.9
    pts[T.NOSE, 1] = nose_y
    pts[[T.LEFT_SHOULDER, T.RIGHT_SHOULDER], 1] = shoulder_y
    pts[[T.LEFT_HIP, T.RIGHT_HIP], 1] = hip_y
    pts[[T.LEFT_ANKLE, T.RIGHT_ANKLE], 1] = feet_y
    pts[[T.LEFT_ANKLE, T.RIGHT_ANKLE], 3] = ankle_vis
    return Landmarks(points=pts, detected=True)


GOOD, FEET_CUT, NOBODY = pose(), pose(feet_y=1.05), Landmarks.none()
SITTING = pose(hip_y=0.6, feet_y=0.68)                                    # legs 0.08 vs torso 0.2
# Roughly live test 1 (sitting on the floor close to the camera, hugging the knees): all points inside the
# picture and visible, but hips 0.77 and ankles 0.82 -> legs far shorter than the torso.
CLOSE_UP_SITTING = pose(nose_y=0.12, shoulder_y=0.25, hip_y=0.77, feet_y=0.82)
HEAD_CUT = pose(nose_y=0.05, shoulder_y=0.2, hip_y=0.45, feet_y=0.9)       # head top 0.05 - 0.6*0.15 < 0
UPSIDE_DOWN = pose(nose_y=0.9, shoulder_y=0.8, hip_y=0.6, feet_y=0.3)


# a photo trigger with test settings
def make_trigger(**kw) -> PhotoTrigger:
    args = dict(good_frames=10, settle_s=0.5, timeout_s=30.0, min_visibility=MIN_VIS,
                min_leg_torso_ratio=RATIO, head_top_k=HEAD_K, facing_min_ratio=FACING_MIN, aspect=ASPECT)
    args.update(kw)
    return PhotoTrigger(**args)


# feed frames to the trigger and collect the results
def run(trigger: PhotoTrigger, poses: list, t0: float = 100.0) -> list[Status]:
    return [trigger.update(p, t0 + i / FPS) for i, p in enumerate(poses)]


# --- whole_body_visible / body_score ----------------------------------------------------------------

# is the whole body in the picture
def test_whole_body_visible_cases():
    assert whole_body_visible(GOOD, MIN_VIS)
    assert not whole_body_visible(FEET_CUT, MIN_VIS)                     # feet below the picture
    assert not whole_body_visible(pose(ankle_vis=0.3), MIN_VIS)          # feet hidden
    assert not whole_body_visible(NOBODY, MIN_VIS)


# a standing person is accepted
def test_standing_upright_accepts_standing_person():
    assert standing_upright(GOOD, RATIO, HEAD_K)


# other poses are rejected
@pytest.mark.parametrize("bad", [SITTING, CLOSE_UP_SITTING, HEAD_CUT, UPSIDE_DOWN, NOBODY],
                         ids=["sitting", "close_up_sitting", "head_cut", "upside_down", "nobody"])
def test_standing_upright_rejects(bad):
    assert not standing_upright(bad, RATIO, HEAD_K)


# close-up sitting is not a good frame
def test_close_up_sitting_passes_old_check_but_not_new_one():
    # This is exactly the live-test-1 failure: the old rule alone said "good".
    assert whole_body_visible(CLOSE_UP_SITTING, MIN_VIS)
    assert not make_trigger().is_good(CLOSE_UP_SITTING)


# sitting only ends in a timeout
def test_sitting_person_never_gets_a_good_photo_only_timeout():
    statuses = run(make_trigger(), [SITTING] * 300)
    assert Status.SHOOT not in statuses and Status.TIMEOUT in statuses


# fuller body gets a higher score
def test_body_score_prefers_more_complete_body():
    assert body_score(GOOD, MIN_VIS) > body_score(FEET_CUT, MIN_VIS) > body_score(NOBODY, MIN_VIS)
    assert body_score(NOBODY, MIN_VIS) == -1.0


# --- PhotoTrigger -----------------------------------------------------------------------------------

# the timer does not start without a person
def test_waits_forever_without_a_person():
    trig = make_trigger()
    statuses = run(trig, [NOBODY] * 1000)                                # 125 s of nobody
    assert set(statuses) == {Status.WAITING}
    assert trig.time_left(200.0) is None


# good frames, short wait, then photo
def test_shoots_after_good_streak_plus_settle():
    trig = make_trigger()
    statuses = run(trig, [GOOD] * 20)
    # frames 1-9 tracking, frame 10 (index 9) streak complete -> settling, 0.5 s = 4 frames later -> shoot
    assert statuses[:9] == [Status.TRACKING] * 9
    assert statuses[9:13] == [Status.SETTLING] * 4
    assert statuses[13] == Status.SHOOT
    assert statuses[14:] == [Status.SHOOT] * 6                           # decision is final


# one bad frame restarts the count
def test_bad_frame_resets_streak_and_settle():
    trig = make_trigger()
    statuses = run(trig, [GOOD] * 12 + [FEET_CUT] + [GOOD] * 15)
    assert Status.SETTLING in statuses[:12]
    assert statuses[12] == Status.TRACKING                               # feet cut: streak reset
    # after the reset it needs a full new streak (10 frames) + settle (4 frames): shot at index 13 + 9 + 4
    assert statuses.index(Status.SHOOT) == 13 + 9 + 4


# timeout after 30 seconds
def test_timeout_30_s_after_first_detection():
    trig = make_trigger()
    poses = [NOBODY] * 40 + [FEET_CUT] * 400                             # person appears at t = 105 s
    statuses = run(trig, poses)
    first_timeout = statuses.index(Status.TIMEOUT)
    assert 100.0 + first_timeout / FPS == 105.0 + 30.0
    assert Status.SHOOT not in statuses
    assert trig.time_left(135.0) == 0.0


# good photo wins over timeout
def test_good_photo_on_the_timeout_frame_still_counts_as_good():
    trig = make_trigger(timeout_s=13 / FPS)                              # shot is due at exactly 1.625 s
    statuses = run(trig, [GOOD] * 20)
    assert Status.SHOOT in statuses and Status.TIMEOUT not in statuses


# --- saving -----------------------------------------------------------------------------------------

# photo files are written
def test_save_photo_writes_files_and_result(tmp_path):
    img = np.full((48, 64, 3), 200, dtype=np.uint8)
    session = new_session_dir(tmp_path)
    photo = save_photo(session, img, img, {"seconds_detection_to_photo": 1.5}, timeout=False)
    assert photo.name == "photo.jpg" and photo.is_file()
    assert (session / "photo_overlay.jpg").is_file()
    result = json.loads((session / "result.json").read_text(encoding="utf-8"))
    assert result["mode"] == "good" and result["seconds_detection_to_photo"] == 1.5

    session2 = new_session_dir(tmp_path)                                 # same second -> new folder
    assert session2 != session
    assert save_photo(session2, img, img, {}, timeout=True).name == "photo_timeout.jpg"


# check the config values
def test_config_has_30_s_timeout_and_standing_ratio():
    cfg = load_config()
    assert cfg.capture.timeout_s == 30.0
    assert cfg.framing.min_leg_torso_ratio == 1.0


# --- end to end on the local clip (skips without it) -----------------------------------------------

CFG = load_config()
CLIP = CFG.resolve_path("data/clips/stand_3m.mp4")
MODEL = CFG.resolve_path(CFG.pose.model_path)


# recorded clip gives a photo fast
@pytest.mark.skipif(not (CLIP.is_file() and MODEL.is_file()), reason="local clip or model missing")
def test_clip_of_person_standing_gives_a_good_photo_quickly():
    from photobot.pose import PoseDetector
    from photobot.sources import VideoFileSource

    trig = PhotoTrigger.from_config(CFG)
    status = Status.WAITING
    with VideoFileSource(CLIP) as src, PoseDetector(CFG.pose, MODEL) as det:
        while status not in (Status.SHOOT, Status.TIMEOUT) and (frame := src.read()) is not None:
            status = trig.update(det.detect(frame), frame.t_capture)
            t_last = frame.t_capture
    assert status == Status.SHOOT
    assert t_last - trig.t_first_detection < 3.0                         # ~10 frames at 29.5 fps + 0.5 s


# --- facing the camera (team request 2026-12-22) -----------------------------------------------------

SIDE_ON = pose(shoulder_half_width=0.0)
BACK_TURNED = pose(shoulder_half_width=-0.05)


# facing or not facing the camera
def test_facing_camera_cases():
    assert facing_camera(GOOD, FACING_MIN, ASPECT)            # 0.10 * 4/3 / 0.2 = 0.67
    assert not facing_camera(SIDE_ON, FACING_MIN, ASPECT)
    assert not facing_camera(BACK_TURNED, FACING_MIN, ASPECT)
    assert not facing_camera(NOBODY, FACING_MIN, ASPECT)


# no photo of a side view
def test_side_on_person_is_not_photographed():
    trig = make_trigger()
    statuses = run(trig, [SIDE_ON] * 40)                      # 5 s standing perfectly, but side-on
    assert Status.SHOOT not in statuses and trig.streak == 0


# counting starts when the person turns to us
def test_turning_to_face_camera_starts_the_count():
    trig = make_trigger()
    statuses = run(trig, [SIDE_ON] * 8 + [GOOD] * 20)
    assert statuses[8] is Status.TRACKING and trig.streak > 0
    assert Status.SHOOT in statuses


# settings come from the config
def test_from_config_uses_facing_settings():
    trig = PhotoTrigger.from_config(CFG)
    assert trig.facing_min_ratio == CFG.framing.facing_min_ratio
    assert trig.aspect == CFG.camera.width / CFG.camera.height
