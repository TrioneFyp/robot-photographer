"""Label regression frames: show each saved image and record the advice a HUMAN thinks the robot should give.

First save frames:  python scripts/framing_demo.py --save-dir data/labeled_frames      (press s; add --robot
                    for the Astra). Aim for ~20 frames: far, close, left, right, half out, nobody, perfect.
Then label them:    python scripts/label_frames.py            (only frames without a label are shown)
                    python scripts/label_frames.py --all      (show all again, to correct labels)

The window shows the CLEAN image plus guide lines only (not the program's answer, so it cannot bias you):
  grey   = the two third lines (the body centre should be on the nearer one)
  green  = +-good_x_tol around each third (inside = position good)
  orange = +-turn_first_threshold around each third (outside = "turn left/right")
  red    = top and bottom margins (head top / feet beyond them = cut)
  bar on the left = the target height: shortest and tallest "good" size (person's head top to feet)

Pick the FIRST rule that applies (same order as the program):
  0 searching            nobody (or not a real person)
  1 too close - back up  head top AND feet cut
  2 turn left / 3 turn right    body centre outside the orange band (person left of it -> turn left)
  4 move closer / 5 back up     person clearly shorter / taller than the bar
  6 back up a little     size fine, but the head top or a foot is cut
  7 turn slightly left / 8 turn slightly right   centre between the green and orange lines
  f please face the camera   all of the above fine, but the person is turned sideways or away
  9 good - hold          everything fine
Other keys: x = skip this image, b = back to the previous one, q = quit (labels are saved after each key).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))  # so `import photobot` works without installing it

import cv2  # noqa: E402

from photobot import framing as F  # noqa: E402
from photobot.config import DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH, load_config  # noqa: E402
from photobot.labeled import camera_of, read_labels, write_label  # noqa: E402
from photobot.overlay import draw_label  # noqa: E402

KEYS = {ord(str(i)): advice for i, advice in enumerate(
    [F.SEARCHING, F.TOO_CLOSE, F.TURN_LEFT, F.TURN_RIGHT, F.MOVE_CLOSER, F.BACK_UP, F.BACK_UP_A_LITTLE,
     F.TURN_SLIGHTLY_LEFT, F.TURN_SLIGHTLY_RIGHT, F.GOOD])}
KEYS[ord("f")] = F.FACE_CAMERA


def draw_guides(image, cfg) -> None:
    H, W = image.shape[:2]
    fr = cfg.framing
    for third in F.THIRDS:
        cv2.line(image, (int(third * W), 0), (int(third * W), H), (160, 160, 160), 1)
        for dx, colour in [(fr.good_x_tol, (0, 200, 0)), (cfg.control.turn_first_threshold, (0, 165, 255))]:
            for x in (third - dx, third + dx):
                if 0 <= x <= 1:
                    cv2.line(image, (int(x * W), 0), (int(x * W), H), colour, 1)
    cv2.line(image, (0, int(fr.margin * H)), (W, int(fr.margin * H)), (0, 0, 255), 1)
    cv2.line(image, (0, int((1 - fr.margin_bottom) * H)), (W, int((1 - fr.margin_bottom) * H)), (0, 0, 255), 1)
    h_t = F.target_height(fr)
    lo, hi = h_t * (1 - fr.good_size_tol), h_t * (1 + fr.good_size_tol)
    bottom = int((1 - fr.margin_bottom) * H)
    cv2.rectangle(image, (8, bottom - int(hi * H)), (22, bottom), (255, 255, 255), 1)   # tallest good
    cv2.rectangle(image, (10, bottom - int(lo * H)), (20, bottom), (255, 255, 255), -1)  # shortest good


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", type=Path, default=PROJECT_ROOT / "data" / "labeled_frames")
    parser.add_argument("--all", action="store_true", help="also show frames that already have a label")
    args = parser.parse_args()

    configs = {"webcam": load_config(), "robot": load_config(DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH)}
    labels = read_labels(args.dir)
    images = sorted(p for p in args.dir.glob("*.jpg") if not p.stem.endswith("_overlay"))
    todo = [p for p in images if args.all or p.name not in labels]
    print(f"{len(images)} images, {len(labels)} labelled, {len(todo)} to show")
    window = "label_frames (0-9 / f = label, x = skip, b = back, q = quit)"

    i = 0
    while 0 <= i < len(todo):
        path = todo[i]
        view = cv2.imread(str(path))
        draw_guides(view, configs[camera_of(path.name)])
        current = read_labels(args.dir).get(path.name, "-")
        draw_label(view, f"{i + 1}/{len(todo)}  {path.name}  ({camera_of(path.name)} rules)", (35, 25))
        draw_label(view, f"current label: {current}", (35, 53))
        cv2.imshow(window, view)
        key = cv2.waitKey(0) & 0xFF
        if key == ord("q"):
            break
        if key == ord("b"):
            i = max(0, i - 1)
        elif key == ord("x"):
            i += 1
        elif key in KEYS:
            write_label(args.dir, path.name, KEYS[key])
            print(f"{path.name}: {KEYS[key]}")
            i += 1
    cv2.destroyAllWindows()
    print(f"labels in {args.dir / 'labels.csv'}: {len(read_labels(args.dir))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
