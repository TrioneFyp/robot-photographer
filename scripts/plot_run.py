"""Plot one recorded run (Phases 11-12): score, h, x error and commands vs time, shaded by state.

Usage:
    python scripts/plot_run.py --run sessions/floor1/run03          # -> sessions/floor1/run03/plot.png
    python scripts/plot_run.py --session floor1                     # every run of the session
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))  # so `import photobot` works without installing it

from photobot.analysis import load_run, plot_run, session_runs  # noqa: E402
from photobot.config import load_config  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run", type=Path, help="a run folder (sessions/<session>/runNN)")
    group.add_argument("--session", help="plot every run of sessions/<session>")
    args = parser.parse_args()
    cfg = load_config()
    runs = [load_run(args.run)] if args.run else session_runs(cfg.resolve_path(cfg.logging.session_dir) / args.session)
    if not runs:
        print("no runs found")
        return 1
    for run in runs:
        target = run.meta.get("config", {}).get("framing", {}).get("target_h")
        print(plot_run(run, run.dir / "plot.png", target))
    return 0


if __name__ == "__main__":
    sys.exit(main())
