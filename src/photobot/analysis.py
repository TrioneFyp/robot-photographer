"""Analysis of recorded runs (Phases 11-12): load a run, plot it, summarise a test session, build failure bundles.

Role in the pipeline: after the robot has run. Reads only what app.py wrote: runNN/log.csv, runNN/meta.json,
runNN/overlay.mp4 (one video frame per log row, except the final EXIT row).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from photobot.logger import read_log, read_meta, write_meta

STATE_COLOURS = {"SEARCH": "#d9d9d9", "SERVO": "#cfe2f3", "HOLD": "#d9ead3", "CAPTURE": "#b6d7a8",
                 "LOST_STOP": "#f4cccc", "DONE": "#93c47d", "FAIL": "#e06666", "EXIT": "#999999"}


def num(value: str) -> float:
    """CSV cell -> float (empty -> NaN)."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


@dataclass
class RunData:
    dir: Path
    meta: dict
    rows: list[dict[str, str]]

    @property
    def number(self) -> int:
        return int(self.meta["run"])

    def column(self, name: str) -> np.ndarray:
        return np.array([num(r[name]) for r in self.rows])

    @property
    def states(self) -> list[str]:
        return [r["state"] for r in self.rows]


def load_run(run_dir: Path) -> RunData:
    run_dir = Path(run_dir)
    return RunData(run_dir, read_meta(run_dir / "meta.json"), read_log(run_dir / "log.csv"))


def session_runs(session_dir: Path) -> list[RunData]:
    return [load_run(p.parent) for p in sorted(Path(session_dir).glob("run[0-9]*/meta.json"))]


def state_segments(states: list[str]) -> list[tuple[int, int, str]]:
    """[(first_row, last_row, state), ...] for consecutive rows in the same state."""
    segs, start = [], 0
    for i in range(1, len(states) + 1):
        if i == len(states) or states[i] != states[start]:
            segs.append((start, i - 1, states[start]))
            start = i
    return segs


def state_changes(states: list[str]) -> list[int]:
    """Row indices where the state changes (the first row of every segment after the first)."""
    return [seg[0] for seg in state_segments(states)[1:]]


def pass_status(meta: dict) -> str:
    """PASS / FAIL / NOT JUDGED (automatic checks passed, waiting for the human's judgement)."""
    if not meta.get("auto_pass"):
        return "FAIL"
    j = meta.get("human_judgement")
    return "NOT JUDGED" if j is None else ("PASS" if j else "FAIL")


def judge_run(run_dir: Path, good: bool) -> None:
    meta = read_meta(Path(run_dir) / "meta.json")
    meta["human_judgement"] = good
    meta["pass"] = bool(meta.get("auto_pass")) and good
    write_meta(Path(run_dir) / "meta.json", meta)


def fmt(x: Optional[float], spec: str = ".1f", none: str = "-") -> str:
    return none if x is None or (isinstance(x, float) and not math.isfinite(x)) else format(x, spec)


def results_table(runs: list[RunData]) -> str:
    """Markdown table for docs/TEST_RESULTS.md, plus the success rate."""
    lines = ["| Session | Run | Person | Start | Lighting | End | Time to shot (s) | Score | Cut | Judged | Result | Note |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        m = r.meta
        j = m.get("human_judgement")
        cells = [m.get("session", ""), f"{r.number:02d}", m.get("person", ""), m.get("start_position", ""),
                 m.get("lighting", ""), m.get("end_state", ""), fmt(m.get("time_to_shot_s")),
                 fmt(m.get("score_at_shot"), ".2f"), fmt(m.get("n_cut_at_shot"), "d"),
                 "-" if j is None else ("good" if j else "bad"), pass_status(m), m.get("end_note", "")]
        lines.append("| " + " | ".join(str(c).replace("|", "/") for c in cells) + " |")
    statuses = [pass_status(r.meta) for r in runs]
    n_pass, n_judged = statuses.count("PASS"), len(statuses) - statuses.count("NOT JUDGED")
    rate = f"{n_pass}/{len(runs)} runs passed ({100 * n_pass / len(runs):.0f} %)" if runs else "no runs"
    times = [r.meta["time_to_shot_s"] for r in runs if r.meta.get("time_to_shot_s") is not None]
    extra = f"; median time to shot {np.median(times):.1f} s" if times else ""
    unjudged = len(runs) - n_judged
    warn = f"\n\n**{unjudged} run(s) not judged yet** — they count as not passed." if unjudged else ""
    return "\n".join(lines) + f"\n\n**Success rate: {rate}{extra}.**{warn}\n"


def failure_row(run: RunData) -> int:
    """The row where things went wrong: the first LOST_STOP / FAIL / EXIT row, else the last state change."""
    for i, s in enumerate(run.states):
        if s in ("LOST_STOP", "FAIL", "EXIT"):
            return i
    changes = state_changes(run.states)
    return changes[-1] if changes else len(run.rows) - 1


def key_frame_rows(run: RunData, max_frames: int = 5) -> list[int]:
    """Rows to show in a failure bundle: the first row, the state changes (the last ones first), the last row."""
    changes = state_changes(run.states)
    last = len(run.rows) - 1
    if run.states and run.states[-1] == "EXIT":
        last -= 1                                      # the EXIT row has no video frame
    picks = sorted(set([0] + changes[-(max_frames - 2):] + [max(last, 0)]))
    return [i for i in picks if i <= max(last, 0)][:max_frames]


def read_video_frames(video: Path, indices: list[int]) -> dict[int, np.ndarray]:
    import cv2
    cap = cv2.VideoCapture(str(video))
    frames, i, wanted = {}, 0, set(indices)
    while wanted - frames.keys():
        ok, img = cap.read()
        if not ok:
            break
        if i in wanted:
            frames[i] = img
        i += 1
    cap.release()
    return frames


def plot_run(run: RunData, path: Path, target_h: Optional[float] = None) -> Path:
    """Score, h, x error and commands vs time, background shaded by state, safety activations marked."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = run.column("t")
    fig, axes = plt.subplots(4, 1, figsize=(9, 9), sharex=True)
    for ax in axes:
        for a, b, s in state_segments(run.states):
            end = t[b + 1] if b + 1 < len(t) else t[b] + 0.1
            ax.axvspan(t[a], end, color=STATE_COLOURS.get(s, "#ffffff"), lw=0)
    score = np.clip(run.column("score"), 0, 3)
    axes[0].plot(t, score, "k")
    axes[0].set_ylabel("score\n(lower = better)")
    axes[1].plot(t, run.column("h"), "b", label="h")
    if target_h:
        axes[1].axhline(target_h, color="b", ls="--", lw=1, label="target")
    axes[1].set_ylabel("height h")
    axes[1].legend(loc="upper right", fontsize=8)
    axes[2].plot(t, run.column("x_err"), "m")
    axes[2].axhline(0, color="m", ls="--", lw=1)
    axes[2].set_ylabel("x error")
    axes[3].plot(t, run.column("cmd_lin_desired"), "g--", lw=1, label="linear wanted")
    axes[3].plot(t, run.column("cmd_lin_safe"), "g", label="linear sent (m/s)")
    axes[3].plot(t, run.column("cmd_ang_desired"), "r--", lw=1, label="angular wanted")
    axes[3].plot(t, run.column("cmd_ang_safe"), "r", label="angular sent (rad/s)")
    fired = [t[i] for i, r in enumerate(run.rows) if r.get("safety_rules") or r.get("sink_rules")]
    if fired:
        axes[3].plot(fired, [0] * len(fired), "kx", ms=5, label="safety rule fired")
    axes[3].set_ylabel("commands")
    axes[3].set_xlabel("time in run (s)")
    axes[3].legend(loc="upper right", fontsize=7, ncol=2)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in STATE_COLOURS.values()]
    fig.legend(handles, STATE_COLOURS.keys(), loc="lower center", ncol=8, fontsize=8)
    m = run.meta
    fig.suptitle(f"{m.get('session', '')} run {run.number:02d}: {m.get('end_state')} "
                 f"{'(' + m.get('end_note', '') + ')' if m.get('end_note') else ''}  "
                 f"time to shot {fmt(m.get('time_to_shot_s'))} s")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    path = Path(path)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
