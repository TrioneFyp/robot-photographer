"""Calibrate a camera from chessboard photos: K, distortion and RMS reprojection error -> calib/<name>.yaml.

Usage:
    python scripts/calibrate.py --robot --square-mm 24.6        # data/calib_images/robot  -> calib/robot_cam.yaml
    python scripts/calibrate.py --square-mm 24.6                # data/calib_images/webcam -> calib/webcam.yaml
    python scripts/calibrate.py --images some/folder --name test --square-mm 24.6

--square-mm is REQUIRED and must be MEASURED on the printed board with calipers (the brief: do not trust the
nominal size; printers scale). Tip: measure across 5 squares and divide by 5.

Also writes calib/<name>_undistort.jpg (original | undistorted, for the report) and prints the error of every
photo, worst first: a photo with a much larger error than the rest (blurred, board bent) can be deleted and
the calibration run again.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))  # so `import photobot` works without installing it

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from photobot.calibration import (Undistorter, board_points, calibrate, find_corners,  # noqa: E402
                                  save_calibration)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot", action="store_true", help="robot camera: data/calib_images/robot -> robot_cam")
    parser.add_argument("--images", type=Path, help="folder with calib_*.png (default from --robot)")
    parser.add_argument("--name", help="output name: calib/<name>.yaml (default webcam or robot_cam)")
    parser.add_argument("--square-mm", type=float, required=True, help="MEASURED size of one square in mm")
    parser.add_argument("--cols", type=int, default=9, help="inner corners along the board (default 9)")
    parser.add_argument("--rows", type=int, default=6, help="inner corners down the board (default 6)")
    args = parser.parse_args()

    images_dir = args.images or PROJECT_ROOT / "data" / "calib_images" / ("robot" if args.robot else "webcam")
    name = args.name or ("robot_cam" if args.robot else "webcam")
    paths = sorted(images_dir.glob("calib_*.png"))
    if not paths:
        print(f"No calib_*.png in {images_dir}. Take photos first: python scripts/capture_calib_images.py")
        return 1

    obj = board_points(args.cols, args.rows, args.square_mm / 1000.0)
    objs, imgs, used, size = [], [], [], None
    for path in paths:
        image = cv2.imread(str(path))
        h, w = image.shape[:2]
        if size is None:
            size = (w, h)
        elif (w, h) != size:
            print(f"  skip {path.name}: {w}x{h}, not {size[0]}x{size[1]}")
            continue
        corners = find_corners(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), args.cols, args.rows)
        if corners is None:
            print(f"  skip {path.name}: full board not found")
            continue
        objs.append(obj)
        imgs.append(corners)
        used.append(path)
    print(f"{len(used)} of {len(paths)} photos usable ({args.cols} x {args.rows} inner corners, "
          f"square {args.square_mm} mm, image {size[0]}x{size[1]})")
    if len(used) < 10:
        print("WARNING: fewer than 10 photos - the result may be poor; aim for 15-20.")

    calib = calibrate(objs, imgs, size, square_mm=args.square_mm, board=(args.cols, args.rows))
    out = PROJECT_ROOT / "calib" / f"{name}.yaml"
    save_calibration(calib, out, camera=name)

    print(f"\nRMS reprojection error: {calib.rms:.3f} px  "
          + ("(good: < 1 px)" if calib.rms < 1 else "(HIGH: > 1 px - check the worst photos below)"))
    print(f"fx = {calib.fx:.1f} px, fy = {calib.fy:.1f} px, cx = {calib.K[0, 2]:.1f}, cy = {calib.K[1, 2]:.1f}")
    print(f"distortion k1, k2, p1, p2, k3 = {np.round(calib.dist, 4).tolist()}")
    fov_x = 2 * np.degrees(np.arctan(size[0] / (2 * calib.fx)))
    fov_y = 2 * np.degrees(np.arctan(size[1] / (2 * calib.fy)))
    print(f"field of view: {fov_x:.1f} deg horizontal x {fov_y:.1f} deg vertical")
    print("error per photo, worst first:")
    for err, path in sorted(zip(calib.per_image_error, used), reverse=True):
        print(f"  {path.name}: {err:.3f} px")

    first = cv2.imread(str(used[0]))
    side = np.hstack([first, Undistorter(calib)(first)])
    cv2.putText(side, "original", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.putText(side, "undistorted", (size[0] + 10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imwrite(str(out.with_name(f"{name}_undistort.jpg")), side)
    print(f"\nsaved {out.relative_to(PROJECT_ROOT)} and {name}_undistort.jpg")
    print(f"To use it, set camera.calibration_file: calib/{name}.yaml in "
          f"{'config/robot.yaml' if args.robot else 'config/default.yaml'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
