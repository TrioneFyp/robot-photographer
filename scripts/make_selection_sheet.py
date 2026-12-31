"""Build the contact sheet of a hand-picked selection of runs, with a title bar that SAYS it is a selection.

The normal contact sheet (app.py) shows every run of a session. This one shows the runs that are in the session
folder now, passes first, and prints where they came from, so nobody can mistake it for the success rate.

Usage (the sheet in sessions/photos10 was made with exactly this):
    python scripts/make_selection_sheet.py --session photos10 --passes 1 2 4 6 13 17 18 19 --fails 12 15 --title
        "10 selected runs of 21. Full session: 12 of 18 framing attempts passed"      (all on one line)

--passes: runs a human judged good from the photo (report, Table 2). A run that failed the automatic checks
(photo within 30 s, nothing cut) is refused.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))  # so `import photobot` works without installing it

from photobot.capture import SheetEntry, contact_sheet  # noqa: E402
from photobot.config import load_config  # noqa: E402
from photobot.logger import read_meta  # noqa: E402

COLS = 5        # ten runs -> two full rows
TITLE_H = 44    # pixels; the title is readable when the sheet is printed across a page


def entry(session_dir: Path, run: int, passed: bool) -> SheetEntry:
    meta = read_meta(session_dir / f"run{run:02d}" / "meta.json")
    if passed and not meta["auto_pass"]:
        raise SystemExit(f"run {run} failed the automatic checks: it cannot be shown as a PASS")
    if meta["photo"]:
        image = session_dir / meta["photo"]
    else:                                              # failed run: the last frame was saved instead
        image = next((session_dir / "photos").glob(f"run{run:02d}_*_FAIL.jpg"))
    return SheetEntry(image, run, meta["time_to_shot_s"], meta["score_at_shot"], "PASS" if passed else "FAIL")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--session", required=True, help="session name under sessions/")
    parser.add_argument("--passes", type=int, nargs="+", required=True)
    parser.add_argument("--fails", type=int, nargs="+", required=True)
    parser.add_argument("--title", required=True, help="how the runs were chosen and the full-session result")
    args = parser.parse_args()
    cfg = load_config()
    session_dir = cfg.resolve_path(cfg.logging.session_dir) / args.session

    entries = [entry(session_dir, r, True) for r in args.passes] + [entry(session_dir, r, False) for r in args.fails]
    sheet = contact_sheet(entries, COLS, cfg.capture.thumb_width)
    bar = np.full((TITLE_H, sheet.shape[1], 3), 30, np.uint8)
    cv2.putText(bar, args.title, (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (235, 235, 235), 2, cv2.LINE_AA)
    out = session_dir / "contact_sheet.jpg"
    if not cv2.imwrite(str(out), np.vstack([bar, sheet])):
        raise OSError(f"could not write {out}")
    print(f"{len(entries)} runs -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
