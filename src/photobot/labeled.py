"""Regression set: still images labelled by a human with the advice the robot SHOULD give.

Role in the pipeline: test evidence, not part of the robot loop. Each image goes through the real pipeline
(MediaPipe pose -> measure -> framing) and the program's advice is compared with the human's label. Used by
tests/test_regression.py and scripts/label_frames.py.

Files (data/labeled_frames/):
    <camera>_<date-time>_<index>.jpg   saved with `framing_demo.py --save-dir data/labeled_frames`, key `s`;
                                       camera = "webcam" (laptop rules) or "robot" (config/robot.yaml rules)
    labels.csv                         filename, expected_advice   (written by scripts/label_frames.py)
Images are not committed to git (team decision: no pictures of team members in the repository).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import cv2

from photobot.config import DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH, load_config
from photobot.framing import ALL_ADVICE, FramingScorer, advice_kind
from photobot.measure import measure
from photobot.pose import PoseDetector
from photobot.types import Frame

LABELS_FILE = "labels.csv"
FIELDS = ("filename", "expected_advice")


@dataclass(frozen=True)
class Check:
    filename: str
    expected: str
    got: str        # the program's full advice text

    @property
    def ok(self) -> bool:
        return advice_kind(self.got) == self.expected


def camera_of(filename: str) -> str:
    """"robot" or "webcam", from the file-name prefix written by framing_demo.py."""
    prefix = filename.split("_", 1)[0]
    if prefix not in ("robot", "webcam"):
        raise ValueError(f"{filename}: name must start with robot_ or webcam_ (saved by framing_demo.py)")
    return prefix


def read_labels(folder: Path) -> dict[str, str]:
    """filename -> expected advice. Empty if there is no labels.csv. Fails loudly on unknown advice."""
    path = Path(folder) / LABELS_FILE
    if not path.is_file():
        return {}
    labels = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["expected_advice"] not in ALL_ADVICE:
                raise ValueError(f"{path}: {row['filename']}: unknown advice {row['expected_advice']!r}")
            labels[row["filename"]] = row["expected_advice"]
    return labels


def write_label(folder: Path, filename: str, expected: str) -> None:
    """Add (or replace) one label in labels.csv."""
    labels = read_labels(folder)
    labels[filename] = expected
    with (Path(folder) / LABELS_FILE).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for name in sorted(labels):
            w.writerow([name, labels[name]])


def program_advice(image_path: Path, cfg) -> str:
    """Run one still image through pose -> measure -> framing, as on the first frame of an attempt.

    A fresh detector per image: MediaPipe's VIDEO mode tracks the person from frame to frame, and unrelated
    images must not influence each other. No smoothing (a single frame) and a fresh third-line choice.
    """
    image = cv2.imread(str(image_path))
    if image is None:
        raise OSError(f"cannot read {image_path}")
    with PoseDetector(cfg.pose, cfg.resolve_path(cfg.pose.model_path)) as detector:
        landmarks = detector.detect(Frame(image=image, t_capture=0.0, index=0))
    m = measure(landmarks, cfg.framing, aspect=image.shape[1] / image.shape[0])
    return FramingScorer(cfg.framing, cfg.control.turn_first_threshold).update(m).advice


def evaluate(folder: Path) -> list[Check]:
    """Check every labelled image that exists. Returns one Check per image."""
    folder = Path(folder)
    configs = {"webcam": load_config(), "robot": load_config(DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH)}
    checks = []
    for name, expected in sorted(read_labels(folder).items()):
        path = folder / name
        if path.is_file():
            checks.append(Check(name, expected, program_advice(path, configs[camera_of(name)])))
    return checks
