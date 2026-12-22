"""Collect / draw the report assets into docs/report_assets/ (Phase 13) and list what is still missing.

Usage:
    python scripts/make_report_assets.py                       # everything that can be made now
    python scripts/make_report_assets.py --session tests1      # + that session's contact sheet, plots, bundle

Made here: block diagram, state machine figure, parameter table (from the config files and their comments),
simulator trajectory + score-vs-time plots. Copied if they exist: calibration before/after image, contact sheet,
run plots, failure bundle, TEST_RESULTS.md. docs/report_assets/INDEX.md says what is there and what is missing.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))  # so `import photobot` works without installing it
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from photobot.config import DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH, load_config  # noqa: E402

OUT = PROJECT_ROOT / "docs" / "report_assets"


def box(ax, x, y, text, w=1.9, h=0.75, colour="#cfe2f3"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.05", fc=colour, ec="#333333"))
    ax.text(x, y, text, ha="center", va="center", fontsize=8.5)


def arrow(ax, p, q, text="", colour="#333333", rad=0.0, fontsize=7.5, dx=0.0, dy=0.12, ha="center", ls="-"):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=colour, lw=1.2, linestyle=ls,
                                                     connectionstyle=f"arc3,rad={rad}", shrinkA=4, shrinkB=4))
    if text:
        mx, my = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
        ax.text(mx + dx, my + dy, text, ha=ha, va="bottom", fontsize=fontsize, color=colour)


def block_diagram(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(13, 4.6))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    top = [(1.0, "Orbbec Astra\n(OpenNI2, WSL)"), (3.1, "undistort\n(calibration)"), (5.2, "MediaPipe Pose\n33 landmarks"),
           (7.3, "measure + smooth\nhead, feet, h, x_c"), (9.4, "framing score\nsize, thirds, cuts"),
           (11.6, "state machine\n+ P controller")]
    for x, t in top:
        box(ax, x, 3.6, t, colour="#d9ead3" if x < 4 else "#cfe2f3")
    for (x1, _), (x2, _) in zip(top, top[1:]):
        arrow(ax, (x1 + 0.95, 3.6), (x2 - 0.95, 3.6))
    box(ax, 11.6, 2.0, "safety gate\n(e-stop, frame age,\nlost person, caps)", h=0.95, colour="#f4cccc")
    box(ax, 9.0, 2.0, "Kobuki sink\nwatchdog, bumper,\nhard limits", h=0.95, colour="#f4cccc")
    box(ax, 6.4, 2.0, "Kobuki base\n(USB serial)", colour="#d9ead3")
    arrow(ax, (11.6, 3.2), (11.6, 2.5), "wanted (v, w)")
    arrow(ax, (10.65, 2.0), (9.95, 2.0), "safe (v, w)")
    arrow(ax, (8.05, 2.0), (7.35, 2.0), "speed, radius")
    box(ax, 3.0, 0.6, "logger: log.csv, overlay.mp4,\nmeta.json", w=3.0, colour="#fff2cc")
    box(ax, 6.6, 0.6, "capture: photo,\ncontact sheet", w=2.4, colour="#fff2cc")
    box(ax, 10.0, 0.6, "overlay window\nkeys: SPACE n g b q", w=2.6, colour="#fff2cc")
    for x in (3.0, 6.6, 10.0):                          # everything is logged, drawn and used for the photo
        arrow(ax, (11.6, 1.5), (x, 1.0), ls="--", colour="#888888")
    ax.text(12.0, 1.15, "everything\n(each loop)", fontsize=7.5, color="#888888")
    ax.set_title("Robot photographer: one loop at 10 Hz (laptop on the robot, Ubuntu in WSL)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def state_machine_figure(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 6)
    ax.axis("off")
    pos = {"SEARCH": (1.3, 4.6), "SERVO": (4.2, 4.6), "HOLD": (7.0, 4.6), "CAPTURE": (9.6, 4.6),
           "DONE": (9.6, 2.4), "LOST_STOP": (4.2, 1.6), "FAIL": (1.3, 1.6)}
    colours = {"SEARCH": "#d9d9d9", "SERVO": "#cfe2f3", "HOLD": "#d9ead3", "CAPTURE": "#b6d7a8", "DONE": "#93c47d",
               "LOST_STOP": "#f4cccc", "FAIL": "#e06666"}
    notes = {"SEARCH": "turn 0.3 rad/s", "SERVO": "controller", "HOLD": "zero", "CAPTURE": "zero, settle 0.5 s",
             "DONE": "zero, photo saved", "LOST_STOP": "zero", "FAIL": "zero"}
    for s, (x, y) in pos.items():
        box(ax, x, y, f"{s}\n({notes[s]})", w=1.9, h=0.8, colour=colours[s])
    P = lambda s, dx=0.0, dy=0.0: (pos[s][0] + dx, pos[s][1] + dy)  # noqa: E731
    arrow(ax, P("SEARCH", 0.95), P("SERVO", -0.95), "3 detections in a row")
    arrow(ax, P("SERVO", 0.95, 0.15), P("HOLD", -0.95, 0.15), "good + nothing to correct")
    arrow(ax, P("HOLD", -0.95, -0.2), P("SERVO", 0.95, -0.2), "not good")
    arrow(ax, P("HOLD", 0.95), P("CAPTURE", -0.95), "10 good frames")
    arrow(ax, P("CAPTURE", 0, -0.4), P("DONE", 0, 0.4), "settle done -> photo")
    arrow(ax, P("CAPTURE", -0.6, 0.4), P("SERVO", 0.6, 0.4), "framing lost", rad=0.25, dy=0.75)
    arrow(ax, P("SERVO", -0.2, -0.4), P("LOST_STOP", -0.2, 0.4), "missing > 0.5 s\n(also HOLD, CAPTURE)",
          dx=-0.15, ha="right")
    arrow(ax, P("LOST_STOP", 0.2, 0.4), P("SERVO", 0.2, -0.4), "back (3 frames)\nwithin 3 s", dx=0.15, ha="left")
    arrow(ax, P("LOST_STOP", -0.95), P("FAIL", 0.95), "3 s passed: person lost")
    arrow(ax, P("SEARCH", 0, -0.4), P("FAIL", 0, 0.4), "25 s: no one found")
    ax.text(5.5, 0.35, "start: person in view -> SERVO, else SEARCH.   The safety gate zeroes every command in "
            "LOST_STOP, CAPTURE, DONE, FAIL.", ha="center", fontsize=8.5, color="#444444")
    ax.set_title("State machine (state_machine.py)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


LINE = re.compile(r"^(\s*)([A-Za-z_]+):\s*([^#\n]*?)\s*(?:#\s*(.*))?$")


def parameter_table(path: Path) -> None:
    """Every key of default.yaml with its value, robot.yaml override and the one-line reason from the comment."""
    robot = {}
    section = ""
    for line in ROBOT_CONFIG_PATH.read_text(encoding="utf-8").splitlines():
        m = LINE.match(line)
        if m:
            indent, key, value, _ = m.groups()
            if not indent:
                section = key
            elif value:
                robot[f"{section}.{key}"] = value
    rows, section = [], ""
    for line in DEFAULT_CONFIG_PATH.read_text(encoding="utf-8").splitlines():
        m = LINE.match(line)
        if not m:
            continue
        indent, key, value, comment = m.groups()
        if not indent:
            section = key
            continue
        name = f"{section}.{key}"
        rows.append(f"| `{name}` | {value} | {robot.get(name, '')} | {(comment or '').replace('|', '/')} |")
    text = ("# Parameters\n\nGenerated from `config/default.yaml` and `config/robot.yaml` by "
            "`scripts/make_report_assets.py`. Tuning history and evidence: `docs/DECISIONS.md`.\n\n"
            "| Key | Default | Robot | Reason |\n|---|---|---|---|\n" + "\n".join(rows) + "\n")
    path.write_text(text, encoding="utf-8")


def simulator_plots(out: Path) -> str:
    from simulate import plot_run as sim_plot_run, plot_trajectories
    from photobot.calibration import load_calibration
    from photobot.sim import STARTS, Simulation, start_facing
    cfg = load_config(DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH)
    calib = load_calibration(cfg.resolve_path(cfg.camera.calibration_file)) if cfg.camera.calibration_file else None
    results = [(i, Simulation(cfg, start_facing(*s), seed=i, calib=calib).run()) for i, s in enumerate(STARTS)]
    plot_trajectories(results, out / "sim_trajectories.png")
    sim_plot_run(results[1][1], f"simulator, start 1: {results[1][1].final_state} after {results[1][1].time_s:.1f} s",
                 out / "sim_score_vs_time.png", cfg.framing.target_h)
    ok = sum(r.success and r.time_s < 30 for _, r in results)
    return f"{ok}/10 simulated starts took the photo within 30 s"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--session", help="test session to take the contact sheet / plots / bundle from")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    have, missing = [], []

    block_diagram(OUT / "block_diagram.png")
    have.append("`block_diagram.png` — the pipeline")
    state_machine_figure(OUT / "state_machine.png")
    have.append("`state_machine.png` — states and transitions")
    parameter_table(OUT / "parameters.md")
    have.append("`parameters.md` — every parameter with its reason")
    sim_note = simulator_plots(OUT)
    have.append(f"`sim_trajectories.png`, `sim_score_vs_time.png` — simulator ({sim_note})")

    undist = sorted((PROJECT_ROOT / "calib").glob("*_undistort.jpg"))
    robot_undist = [p for p in undist if "robot" in p.name] or undist
    if robot_undist:
        shutil.copy(robot_undist[-1], OUT / "calibration_before_after.jpg")
        have.append(f"`calibration_before_after.jpg` — from {robot_undist[-1].name} (RMS: see DECISIONS.md)")
    else:
        missing.append("calibration before/after image + RMS — runbook B1-B3 (`calibrate.py --robot`)")

    results = PROJECT_ROOT / "docs" / "TEST_RESULTS.md"
    if "No robot test runs yet" in results.read_text(encoding="utf-8"):
        missing.append("test table + success rate — runbook D (`summarize_tests.py`)")
    else:
        shutil.copy(results, OUT / "test_results.md")
        have.append("`test_results.md` — test table and success rate")

    if args.session:
        sess = cfg.resolve_path(cfg.logging.session_dir) / args.session
        sheet = sess / "contact_sheet.jpg"
        if sheet.exists():
            shutil.copy(sheet, OUT / "contact_sheet.jpg")
            have.append(f"`contact_sheet.jpg` — session {args.session}")
        plots = sorted(sess.glob("run*/plot.png"))
        if plots:
            shutil.copy(plots[0], OUT / "run_score_vs_time.png")
            have.append(f"`run_score_vs_time.png` — {plots[0].parent.name} of {args.session}")
        bundles = sorted(sess.glob("run*/failure_bundle"))
        if bundles:
            dest = OUT / f"failure_{bundles[0].parent.name}"
            shutil.copytree(bundles[0], dest, dirs_exist_ok=True)
            have.append(f"`{dest.name}/` — failure analysis bundle (write the paragraph in bundle.md)")
    if not (OUT / "contact_sheet.jpg").exists():
        missing.append("contact sheet from the robot — `make_report_assets.py --session <tests session>`")
    if not (OUT / "run_score_vs_time.png").exists():
        missing.append("score-vs-time plot of a real run — `plot_run.py --session ...` then `--session` here")
    if not list(OUT.glob("failure_*")):
        missing.append("failure-analysis figures — `failure_bundle.py --run ...` then `--session` here")
    missing.append("detector comparison table — copy \"Pose model: lite vs full\" from DECISIONS.md into the report")
    missing.append("two-minute video (phone + screen recording) — docs/DEMO.md")

    index = ("# Report assets\n\nMade by `scripts/make_report_assets.py`" + (f" --session {args.session}" if args.session else "")
             + ".\n\n## Present\n" + "\n".join(f"- {h}" for h in have)
             + "\n\n## Missing (how to make them)\n" + "\n".join(f"- {m}" for m in missing) + "\n")
    (OUT / "INDEX.md").write_text(index, encoding="utf-8")
    print(index.encode("ascii", "replace").decode())   # Windows console safe
    return 0


if __name__ == "__main__":
    sys.exit(main())
