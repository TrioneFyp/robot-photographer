"""Failure analysis bundle for one run (Phase 12): plot + key frames + log rows around the failure + a template.

Usage:
    python scripts/failure_bundle.py --run sessions/tests1/run07
Writes sessions/tests1/run07/failure_bundle/: plot.png, frame_*.jpg (first frame, state changes, last frame
from overlay.mp4), rows.csv (15 rows before and after the failure point) and bundle.md (the paragraph to write:
what the camera saw -> what the system concluded -> which stage went wrong -> the fix).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))  # so `import photobot` works without installing it

import cv2  # noqa: E402

from photobot.analysis import failure_row, fmt, key_frame_rows, load_run, plot_run, read_video_frames  # noqa: E402
from photobot.logger import COLUMNS  # noqa: E402


def make_bundle(run_dir: Path) -> Path:
    run = load_run(run_dir)
    out = run.dir / "failure_bundle"
    out.mkdir(exist_ok=True)
    target = run.meta.get("config", {}).get("framing", {}).get("target_h")
    plot_run(run, out / "plot.png", target)

    rows = key_frame_rows(run)
    frames = read_video_frames(run.dir / "overlay.mp4", rows) if (run.dir / "overlay.mp4").exists() else {}
    frame_lines = []
    for i in rows:
        r = run.rows[i]
        name = f"frame_row{i:04d}_{r['state']}.jpg"
        if i in frames:
            cv2.imwrite(str(out / name), frames[i])
        frame_lines.append(f"- row {i}, t = {r['t']} s, state {r['state']}, advice \"{r['advice']}\", "
                           f"safety: {r['safety_rules'] or '-'}" + (f" → `{name}`" if i in frames else " (no video)"))

    k = failure_row(run)
    lo, hi = max(0, k - 15), min(len(run.rows), k + 16)
    with open(out / "rows.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["row"] + COLUMNS)
        w.writeheader()
        for i in range(lo, hi):
            w.writerow({"row": i, **run.rows[i]})

    m = run.meta
    md = f"""# Failure analysis: {m.get('session')} run {run.number:02d}

- Person: {m.get('person', '')}; start: {m.get('start_position', '')}; lighting: {m.get('lighting', '')}
- Ended: **{m.get('end_state')}** ({m.get('end_note', '')}); time to shot: {fmt(m.get('time_to_shot_s'))} s;
  judged: {m.get('human_judgement')}; code version {m.get('git_commit')}
- Failure point used: row {k} (t = {run.rows[k]['t']} s, state {run.rows[k]['state']}); rows {lo}-{hi - 1} in `rows.csv`

![plot](plot.png)

## Key frames
{chr(10).join(frame_lines)}

## Analysis (write this)
1. **What the camera saw:** …
2. **What the system concluded** (measurement, score, advice, state): …
3. **Which stage went wrong** (detection / measurement / score / control / safety / hardware): …
4. **The fix** (or why it is a known limitation): …
"""
    (out / "bundle.md").write_text(md, encoding="utf-8")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="a run folder (sessions/<session>/runNN)")
    args = parser.parse_args()
    out = make_bundle(args.run)
    print(f"bundle written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
