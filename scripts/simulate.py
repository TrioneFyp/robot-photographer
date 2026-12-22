"""Run the pinhole simulator (no robot, no camera): 10 start positions, a results table and plots for the report.

Usage:
    python scripts/simulate.py                    # all 10 starts -> table + plots in sessions/sim_<date-time>/
    python scripts/simulate.py --start 1          # one start, plot of score / size / position over time
    python scripts/simulate.py --start 1 --lost-at 6     # the person walks away at t = 6 s (LOST_STOP demo)
    python scripts/simulate.py --seeds 5          # repeat every start with 5 noise seeds

Uses the ROBOT config (default.yaml + robot.yaml) and the `sim` section: 34 cm camera tilted up 18 deg,
datasheet focal length, 1.5 px landmark noise, 5 % dropped detections, commands 0.1 s late.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))  # so `import photobot` works without installing it

import matplotlib  # noqa: E402

matplotlib.use("Agg")   # files only, no window
import matplotlib.pyplot as plt  # noqa: E402

from photobot.calibration import load_calibration  # noqa: E402
from photobot.config import DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH, load_config  # noqa: E402
from photobot.sim import STARTS, SimResult, Simulation, start_facing  # noqa: E402

STATE_COLOURS = {"SEARCH": "#d9d9d9", "SERVO": "#cfe2f3", "HOLD": "#d9ead3", "CAPTURE": "#b6d7a8",
                 "LOST_STOP": "#f4cccc", "DONE": "#93c47d", "FAIL": "#e06666"}


def plot_run(r: SimResult, title: str, path: Path, target_h: float) -> None:
    """Score, size and position over time, with the state shaded behind (guide: plot for the report)."""
    t = [s.t for s in r.steps]
    fig, axes = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
    for ax in axes:                                   # state shading
        start = 0
        for i in range(1, len(r.steps) + 1):
            if i == len(r.steps) or r.steps[i].state != r.steps[start].state:
                ax.axvspan(t[start], t[i - 1] + 0.1, color=STATE_COLOURS[r.steps[start].state], lw=0)
                start = i
    score = [min(s.score, 3.0) if s.detected else math.nan for s in r.steps]
    axes[0].plot(t, score, "k")
    axes[0].set_ylabel("framing score\n(lower = better)")
    axes[1].plot(t, [s.h if s.detected else math.nan for s in r.steps], "b", label="h")
    axes[1].axhline(target_h, color="b", ls="--", lw=1, label="target")
    axes[1].set_ylabel("height h")
    axes[1].legend(loc="upper right", fontsize=8)
    axes[2].plot(t, [s.x_c if s.detected else math.nan for s in r.steps], "m", label="x_c")
    for third in (1 / 3, 2 / 3):
        axes[2].axhline(third, color="m", ls="--", lw=1)
    axes[2].set_ylabel("centre x_c")
    axes[2].set_xlabel("simulated time (s)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in STATE_COLOURS.values()]
    fig.legend(handles, STATE_COLOURS.keys(), loc="lower center", ncol=7, fontsize=8)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_trajectories(results: list[tuple[int, SimResult]], path: Path) -> None:
    """Top view: every run's path, start (o) and end (x); the person at the origin."""
    fig, ax = plt.subplots(figsize=(7, 7))
    for i, r in results:
        xs, ys = [s.pose.x for s in r.steps], [s.pose.y for s in r.steps]
        line, = ax.plot(xs, ys, lw=1.5, label=f"start {i}: {r.final_state} {r.time_s:.0f} s")
        ax.plot(xs[0], ys[0], "o", color=line.get_color())
        ax.plot(xs[-1], ys[-1], "x", color=line.get_color(), ms=9)
        th = r.steps[0].pose.theta                     # initial heading arrow
        ax.arrow(xs[0], ys[0], 0.4 * math.cos(th), 0.4 * math.sin(th), color=line.get_color(), width=0.02)
    ax.plot(0, 0, "k*", ms=15, label="person")
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("Simulated robot paths (o start, x end)")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", type=int, help="run only this start (0-9)")
    parser.add_argument("--seeds", type=int, default=1, help="noise seeds per start (default 1)")
    parser.add_argument("--lost-at", type=float, help="the person walks away at this simulated time (s)")
    args = parser.parse_args()

    cfg = load_config(DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH)
    calib = load_calibration(cfg.resolve_path(cfg.camera.calibration_file)) if cfg.camera.calibration_file else None
    print(f"camera {cfg.sim.camera_height_m} m, tilt {cfg.sim.camera_pitch_deg} deg, "
          + (f"calibration {cfg.camera.calibration_file} (fy {calib.fy:.0f})" if calib else
             f"datasheet focal length {cfg.sim.focal_px:.0f} px (no calibration yet)"))
    out = cfg.resolve_path(cfg.logging.session_dir) / f"sim_{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True)
    starts = [args.start] if args.start is not None else range(len(STARTS))

    print(f"{'start':>5} {'dist m':>6} {'bearing':>7} {'offset':>6} {'seed':>4}  {'result':9} {'time s':>6}")
    results, n_ok, n_all = [], 0, 0
    for i in starts:
        for seed in range(args.seeds):
            r = Simulation(cfg, start_facing(*STARTS[i]), seed=seed * 100 + i, person_gone_at=args.lost_at,
                           calib=calib).run()
            ok = r.success and r.time_s < 30
            n_ok, n_all = n_ok + ok, n_all + 1
            d, b, o = STARTS[i]
            print(f"{i:>5} {d:>6.1f} {b:>7} {o:>6} {seed:>4}  {r.final_state:9} {r.time_s:>6.1f}"
                  + ("" if ok else "   <-- not a photo within 30 s"))
            if seed == 0:
                results.append((i, r))
                plot_run(r, f"start {i}: {r.final_state} after {r.time_s:.1f} s", out / f"run_{i}.png",
                         cfg.framing.target_h)
    plot_trajectories(results, out / "trajectories.png")
    print(f"\n{n_ok}/{n_all} runs took a photo within 30 s.  Plots: {out.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
