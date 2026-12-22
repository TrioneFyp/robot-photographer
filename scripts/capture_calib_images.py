"""Capture chessboard photos for camera calibration (Phase 5 / Phase 10).

Hold a printed chessboard (default 9 x 6 INNER corners, on stiff flat card) in front of the camera. The live
view draws the corners in colour when the WHOLE board is found. Save 15-20 photos that together cover every
part of the picture (the dots of all saved photos stay on screen to show what is covered), near and far, with
the board tilted in different directions.

Usage:
    python scripts/capture_calib_images.py --robot                 # the Astra -> data/calib_images/robot/
    python scripts/capture_calib_images.py                         # laptop webcam -> data/calib_images/webcam/
    python scripts/capture_calib_images.py --robot --auto 2        # save by itself (see below)

Keys: c = save this photo (only when the whole board is found), q = quit.
--auto S: saves by itself when the whole board is found, at least S seconds after the last photo, and the board
has moved since then (so one person can hold the board and move it around without touching the laptop).
Then run:  python scripts/calibrate.py --robot --square-mm <MEASURED size of one square>
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))  # so `import photobot` works without installing it

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from photobot.calibration import find_corners  # noqa: E402
from photobot.config import DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH, load_config  # noqa: E402
from photobot.overlay import draw_status  # noqa: E402
from photobot.sources import make_source  # noqa: E402

MIN_MOVE = 0.05   # --auto: the board centre must move >= 5 % of the image width since the last photo


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot", action="store_true", help="use config/robot.yaml (the robot's camera)")
    parser.add_argument("--out", type=Path, help="folder for the photos (default data/calib_images/<camera>)")
    parser.add_argument("--cols", type=int, default=9, help="inner corners along the board (default 9)")
    parser.add_argument("--rows", type=int, default=6, help="inner corners down the board (default 6)")
    parser.add_argument("--auto", type=float, metavar="S", help="save by itself every >= S seconds (see above)")
    args = parser.parse_args()

    cfg = load_config(DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH if args.robot else None)
    camera = "robot" if args.robot else "webcam"
    out = args.out or PROJECT_ROOT / "data" / "calib_images" / camera
    out.mkdir(parents=True, exist_ok=True)
    n_saved = len(list(out.glob("calib_*.png")))
    saved_corners: list[np.ndarray] = []      # for the coverage dots
    last_t, last_centre = 0.0, None
    window = "capture_calib_images (c = save, q = quit)"

    print(f"camera: {cfg.camera.source}  ->  photos go to {out.relative_to(PROJECT_ROOT)}  (q in the window = quit)")
    with make_source(cfg, realtime=True) as source:
        no_frame_since = time.monotonic()
        warned = False
        while True:
            frame = source.read()
            if frame is None:
                # No picture from the camera: still show a window (so the program is visibly running) and say why.
                waited = time.monotonic() - no_frame_since
                blank = np.zeros((cfg.camera.height, cfg.camera.width, 3), np.uint8)
                draw_status(blank, ["NO FRAMES FROM THE CAMERA", f"waiting {waited:.0f} s",
                                    "robot: is the Astra attached to WSL? (usbipd attach)", "q = quit"])
                cv2.imshow(window, blank)
                if waited > 3 and not warned:
                    print("no frames from the camera for 3 s. Robot: in an ADMIN PowerShell run `usbipd list`, then "
                          "`usbipd attach --wsl --busid <Astra busid>`; check with `lsusb | grep 2bc5` in Ubuntu.")
                    warned = True
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), ord("Q")):
                    break
                continue
            no_frame_since = time.monotonic()
            gray = cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY)
            corners = find_corners(gray, args.cols, args.rows, fast=True)
            view = frame.image.copy()
            for pts in saved_corners:            # what earlier photos covered
                for x, y in pts.reshape(-1, 2):
                    cv2.circle(view, (int(x), int(y)), 2, (0, 255, 255), -1)
            if corners is not None:
                cv2.drawChessboardCorners(view, (args.cols, args.rows), corners, True)

            save = False
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if corners is not None:
                if key in (ord("c"), ord("C")):
                    save = True
                elif args.auto is not None and frame.t_capture - last_t >= args.auto:
                    centre = corners.reshape(-1, 2).mean(axis=0) / frame.image.shape[1]
                    save = last_centre is None or np.linalg.norm(centre - last_centre) >= MIN_MOVE
            if save:
                # Refine on the saved photo only: the full sub-pixel search is too slow for every live frame.
                refined = find_corners(gray, args.cols, args.rows)
                if refined is not None:
                    n_saved += 1
                    path = out / f"calib_{n_saved:02d}.png"   # PNG: no JPEG blur on the corners
                    cv2.imwrite(str(path), frame.image)
                    saved_corners.append(refined)
                    last_t = frame.t_capture
                    last_centre = refined.reshape(-1, 2).mean(axis=0) / frame.image.shape[1]
                    print(f"saved {path.relative_to(PROJECT_ROOT)}")
                    view[:] = 255                         # short white flash = photo saved

            status = "BOARD FOUND - press c" if corners is not None else "no full board in view"
            draw_status(view, [status, f"saved: {n_saved} (aim for 15-20)  ->  {out.relative_to(PROJECT_ROOT)}",
                               "auto: on" if args.auto else ""])
            cv2.imshow(window, view)

    cv2.destroyAllWindows()
    print(f"{n_saved} photos in {out}. Next: python scripts/calibrate.py"
          f"{' --robot' if args.robot else ''} --square-mm <measured square size>")
    return 0


if __name__ == "__main__":
    sys.exit(main())
