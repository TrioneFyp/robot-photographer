"""Robot camera geometry (Phase 10): measure the camera tilt, check where a standing person fits head to feet.

Usage (inside WSL for the Astra):
    python scripts/robot_geometry.py
        # table for the ROBOT config: at each distance, where the head top and feet appear, the apparent
        # height h, and whether the whole person fits inside the margins; the closest distance where they fit
        # and the distance that gives framing.target_h. Uses the calibration file if camera.calibration_file is
        # set in config/robot.yaml, else the Astra datasheet focal length (sim.focal_px).
    python scripts/robot_geometry.py --tilt
        # live Astra view. Put a strip of tape on a wall 2-4 m in front of the robot at EXACTLY the camera's
        # height (34 cm, lens centre). Click on the tape in the picture: prints the camera's tilt (pitch).
    python scripts/robot_geometry.py --tilt --image sessions/some_frame.jpg     # same, on a saved image
    python scripts/robot_geometry.py --pitch-deg 15 --cam-h 0.36                # "what if" table

Enter the measured tilt as sim.camera_pitch_deg in config/robot.yaml (and the height as sim.camera_height_m),
then re-run scripts/simulate.py (it uses the same numbers and the calibration).
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))  # so `import photobot` works without installing it

from photobot.calibration import load_calibration  # noqa: E402
from photobot.config import DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH, load_config  # noqa: E402
from photobot.geometry import (CameraGeometry, distance_for_height, min_fit_distance,  # noqa: E402
                               tilt_from_row)


def pick_row(image, window: str) -> float | None:
    """Show the image with the centre row marked; return the row the user clicks (Esc / q = cancel)."""
    import cv2
    clicked: list[float] = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked.append(float(y))

    cv2.namedWindow(window)
    cv2.setMouseCallback(window, on_mouse)
    view = image.copy()
    h, w = view.shape[:2]
    cv2.line(view, (0, h // 2), (w, h // 2), (0, 255, 255), 1)
    cv2.putText(view, "click the tape (camera height); q = cancel", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 255, 255), 2)
    while not clicked:
        cv2.imshow(window, view)
        if cv2.waitKey(20) & 0xFF in (ord("q"), 27):
            break
    cv2.destroyWindow(window)
    return clicked[0] if clicked else None


def grab_live(cfg):
    from photobot.sources import make_source
    source = make_source(cfg, realtime=True)
    with source:
        frame = None
        for _ in range(60):                       # first frames after opening can be dark: take a later one
            frame = source.read() or frame
        if frame is None:
            raise SystemExit("no frame from the camera")
        return frame.image


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tilt", action="store_true", help="measure the camera tilt by clicking a tape mark")
    parser.add_argument("--image", type=Path, help="with --tilt: use this image instead of the live camera")
    parser.add_argument("--pitch-deg", type=float, help="override sim.camera_pitch_deg for the table")
    parser.add_argument("--cam-h", type=float, help="override sim.camera_height_m for the table")
    parser.add_argument("--person-h", type=float, help="person height in m (default person.assumed_height_m)")
    args = parser.parse_args()

    cfg = load_config(DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH)
    H = cfg.camera.height
    calib = load_calibration(cfg.resolve_path(cfg.camera.calibration_file)) if cfg.camera.calibration_file else None
    fy = calib.fy if calib else cfg.sim.focal_px
    cy = float(calib.K[1][2]) if calib else H / 2
    source_of_k = f"calibration {cfg.camera.calibration_file}" if calib else "Astra datasheet (not calibrated yet)"

    if args.tilt:
        import cv2
        image = cv2.imread(str(args.image)) if args.image else grab_live(cfg)
        if image is None:
            print(f"cannot read {args.image}")
            return 1
        v = pick_row(image, "tilt: click the tape at camera height")
        if v is None:
            print("cancelled")
            return 1
        pitch = math.degrees(tilt_from_row(v, cy, fy))
        print(f"tape at row {v:.0f} px (centre row {cy:.0f}, fy {fy:.0f} px, {source_of_k})")
        print(f"camera tilt: {pitch:+.1f} deg ({'up' if pitch > 0 else 'down'})")
        print(f"-> put `sim:\\n  camera_pitch_deg: {pitch:.1f}` in config/robot.yaml and record it in ROBOT_SETUP.md")
        return 0

    cam_h = args.cam_h if args.cam_h is not None else cfg.sim.camera_height_m
    pitch_deg = args.pitch_deg if args.pitch_deg is not None else cfg.sim.camera_pitch_deg
    person_h = args.person_h or cfg.person.assumed_height_m
    g = CameraGeometry(cam_h, math.radians(pitch_deg), fy, cy, H)
    f = cfg.framing
    print(f"camera {cam_h:.2f} m high, tilted {pitch_deg:+.1f} deg, fy {fy:.0f} px ({source_of_k}); "
          f"person {person_h:.2f} m; margins top {f.margin:.2f}, bottom {f.margin_bottom:.2f}; "
          f"target h {f.target_h:.2f}\n")
    print(f"{'distance':>8} {'head top':>9} {'feet':>6} {'h':>6}  fits?")
    for d10 in range(10, 65, 5):
        d = d10 / 10
        top, bottom, h = g.person(d, person_h)
        ok = top >= f.margin and bottom <= 1 - f.margin_bottom
        print(f"{d:>6.1f} m {top:>9.3f} {bottom:>6.3f} {h:>6.3f}  {'yes' if ok else 'no'}")
    d_fit = min_fit_distance(g, person_h, f.margin, f.margin_bottom)
    d_target = distance_for_height(g, person_h, f.target_h)
    print(f"\nwhole person fits from {d_fit} m" if d_fit else "\nthe whole person never fits")
    print(f"target size h = {f.target_h:.2f} at {d_target} m" if d_target else "target size never reached")
    if d_target and d_fit and d_target < d_fit:
        print("WARNING: at the target size the person does NOT fit -> lower framing.target_h, or upper_body mode")
    if d_fit and d_fit > 4.0:
        print("WARNING: needs more than 4 m of room -> consider framing.mode: upper_body (guide Phase 10)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
