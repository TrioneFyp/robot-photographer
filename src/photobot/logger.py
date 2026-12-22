"""Logger: per-frame CSV of every measurement, state and command, plus the overlay video and meta.json.

Role in the pipeline: the evidence for testing, tuning and the failure analysis (Phases 11-12). One folder per
run: sessions/<session>/run<NN>/ with
  log.csv      one row per loop: what was seen, measured, decided and sent (columns: COLUMNS)
  overlay.mp4  the debug view, frame by frame (logging.save_overlay_video)
  meta.json    who / where / lighting, result, the full config used and the git commit (written by app.py)
"""

from __future__ import annotations

import csv
import dataclasses
import json
import math
import subprocess
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

# The guide's columns (Phase 7), then three of ours: the advice shown, the robot sink's own rules, a free note.
COLUMNS = ["t", "frame_idx", "frame_age_ms", "fps", "state", "detected", "y_top", "y_bottom", "h", "h_reliable",
           "x_c", "x_target", "size_err", "x_err", "n_cut", "cut_parts", "score", "good_streak",
           "cmd_lin_desired", "cmd_ang_desired", "cmd_lin_safe", "cmd_ang_safe", "safety_rules", "distance_m",
           "advice", "sink_rules", "note"]


def _cell(value: Any) -> Any:
    """CSV-friendly value: floats rounded to 4 decimals, NaN / inf / None as empty, lists joined with '+'."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, float):
        return "" if not math.isfinite(value) else round(value, 4)
    if isinstance(value, (list, tuple)):
        return "+".join(str(v) for v in value)
    return value


class RunLogger:
    def __init__(self, run_dir: Path, video_fps: float, save_video: bool = True) -> None:
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._file = open(self.dir / "log.csv", "w", newline="", encoding="utf-8")
        self._csv = csv.DictWriter(self._file, fieldnames=COLUMNS)
        self._csv.writeheader()
        self.rows = 0
        self.video_fps, self.save_video = video_fps, save_video
        self._video: Optional[cv2.VideoWriter] = None

    def log(self, row: dict) -> None:
        unknown = set(row) - set(COLUMNS)
        if unknown:
            raise KeyError(f"not a log column: {sorted(unknown)}")
        self._csv.writerow({k: _cell(row.get(k)) for k in COLUMNS})
        self._file.flush()          # a crash must not lose the rows before it
        self.rows += 1

    def video(self, image_bgr: np.ndarray) -> None:
        if not self.save_video:
            return
        if self._video is None:
            h, w = image_bgr.shape[:2]
            self._video = cv2.VideoWriter(str(self.dir / "overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                          self.video_fps, (w, h))
        self._video.write(image_bgr)

    def close(self) -> None:
        if self._video is not None:
            self._video.release()
            self._video = None
        if not self._file.closed:
            self._file.close()


def read_log(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_meta(path: Path, meta: dict) -> None:
    Path(path).write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")


def read_meta(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def config_snapshot(cfg) -> dict:
    """The whole config as a plain dict (so every run records exactly which values it used)."""
    return dataclasses.asdict(cfg) if dataclasses.is_dataclass(cfg) else dict(cfg)


def git_commit(root: Path) -> Optional[str]:
    """Short hash of the code version (+ '-dirty' if there are uncommitted changes); None without git."""
    try:
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True,
                           timeout=5).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root,
                               capture_output=True, text=True, timeout=5).stdout.strip()
        return (h + ("-dirty" if dirty else "")) or None
    except (OSError, subprocess.SubprocessError):
        return None
