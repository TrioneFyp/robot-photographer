"""Regression test on human-labelled frames (guide Phase 4 step 3): the program's advice must agree with the
human's label on at least 90 % of the images in data/labeled_frames/.

The images are not in git (team decision), so this test skips where they are absent. Also tests the label
file helpers with a temporary folder (always runs).
"""

from __future__ import annotations

import pytest

from photobot.config import load_config
from photobot.labeled import LABELS_FILE, Check, camera_of, evaluate, read_labels, write_label

CFG = load_config()
FOLDER = CFG.resolve_path("data/labeled_frames")
MODEL = CFG.resolve_path(CFG.pose.model_path)
MIN_AGREEMENT = 0.90


# labels are saved and read back
def test_label_file_round_trip(tmp_path):
    write_label(tmp_path, "webcam_1.jpg", "turn left")
    write_label(tmp_path, "robot_2.jpg", "good - hold")
    write_label(tmp_path, "webcam_1.jpg", "move closer")          # correcting a label replaces it
    assert read_labels(tmp_path) == {"robot_2.jpg": "good - hold", "webcam_1.jpg": "move closer"}


# unknown label is an error
def test_unknown_advice_in_labels_fails_loudly(tmp_path):
    (tmp_path / LABELS_FILE).write_text("filename,expected_advice\nwebcam_1.jpg,turn around\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown advice"):
        read_labels(tmp_path)


# camera name from the file name
def test_camera_from_file_name():
    assert camera_of("robot_20261222-101010_5.jpg") == "robot"
    assert camera_of("webcam_20261222-101010_5.jpg") == "webcam"
    with pytest.raises(ValueError):
        camera_of("photo.jpg")


# extra details in advice are ignored
def test_check_compares_advice_kind_only():
    assert Check("a.jpg", "good - hold", "good - hold (1/10)").ok
    assert Check("a.jpg", "back up a little", "back up a little (left foot cut)").ok
    assert not Check("a.jpg", "turn left", "turn right").ok


# program advice matches the human labels
@pytest.mark.skipif(not MODEL.is_file(), reason="pose model not downloaded")
@pytest.mark.skipif(not read_labels(FOLDER), reason="no labelled frames in data/labeled_frames (not in git)")
def test_labelled_frames_agree():
    checks = evaluate(FOLDER)
    assert checks, "labels.csv lists no image that exists"
    wrong = [c for c in checks if not c.ok]
    agreement = 1 - len(wrong) / len(checks)
    report = "\n".join(f"  {c.filename}: expected {c.expected!r}, program said {c.got!r}" for c in wrong)
    print(f"\nregression: {len(checks) - len(wrong)}/{len(checks)} agree ({agreement:.0%})\n{report}")
    assert agreement >= MIN_AGREEMENT, f"only {agreement:.0%} agree (need {MIN_AGREEMENT:.0%}):\n{report}"
