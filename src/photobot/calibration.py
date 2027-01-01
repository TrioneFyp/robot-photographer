"""Camera calibration: find K and lens distortion from chessboard photos, undistort frames, estimate distance.

Role in the pipeline: (1) offline, scripts/calibrate.py measures the camera once and saves calib/<name>.yaml;
(2) at run time, frames are undistorted before pose detection, and the person's distance is estimated from
their apparent height (logged only: the robot steers on size and position in the picture, not on distance).

Pinhole model: a point at (X, Y, Z) metres in front of the camera lands at pixel
    u = fx * X / Z + cx,      v = fy * Y / Z + cy
K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]: fx, fy = focal length in pixels, (cx, cy) = where the optical axis
meets the image. Real lenses also bend straight lines (radial distortion k1, k2, k3; tangential p1, p2).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import yaml

from photobot.types import Measurement

# --- adapted from OpenCV-Python tutorial "Camera Calibration" (docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html) ---
# Corner refinement: stop after 30 iterations or when a corner moves less than 0.001 px.
SUBPIX_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
# --- end ---


@dataclass(frozen=True)
class Calibration:
    """What calibration measured. K and dist are numpy arrays; the rest documents how good and where from."""

    K: np.ndarray                 # 3 x 3 camera matrix
    dist: np.ndarray              # distortion coefficients in OpenCV's order: k1, k2, p1, p2, k3 (k3 is last)
    image_size: tuple[int, int]   # (width, height) the calibration is valid for
    rms: float                    # RMS reprojection error in pixels (good: < 1)
    n_images: int = 0
    square_mm: float = 0.0        # measured chessboard square size
    board: tuple[int, int] = (0, 0)   # inner corners (columns, rows)
    per_image_error: tuple[float, ...] = ()
    created: str = ""

    @property
    def fx(self) -> float:
        return float(self.K[0, 0])

    @property
    def fy(self) -> float:
        return float(self.K[1, 1])


# ---------------------------------------------------------------------------------------------------
# Finding the chessboard and calibrating
# ---------------------------------------------------------------------------------------------------

# --- adapted from OpenCV-Python tutorial "Camera Calibration" (docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html) ---
def board_points(cols: int, rows: int, square_m: float) -> np.ndarray:
    """3-D positions of the inner corners on the flat board (Z = 0), in metres: (0,0,0), (s,0,0), ..."""
    pts = np.zeros((cols * rows, 3), np.float32)
    pts[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_m
    return pts


MIN_SQUARE_PX = 6.0   # a board whose squares are smaller than this in the photo is too far away to use


def corner_spacing(corners: np.ndarray, cols: int, rows: int) -> float:
    """(Own code, not from the tutorial.) Smallest distance (px) between neighbouring corners along a row or a
    column. Corners are in OpenCV order: row by row, `cols` per row."""
    grid = corners.reshape(rows, cols, 2)
    along = np.linalg.norm(np.diff(grid, axis=1), axis=2)
    down = np.linalg.norm(np.diff(grid, axis=0), axis=2)
    return float(min(along.min(), down.min()))


def find_corners(gray: np.ndarray, cols: int, rows: int, fast: bool = False) -> Optional[np.ndarray]:
    """Inner chessboard corners in pixels (N x 1 x 2, sub-pixel accurate), or None if the photo is not usable: the
    FULL board is not found, its squares are too small, or the refinement moves a corner too far.

    fast=True only checks quickly whether a board is there (for the live preview) and skips the refinement.
    """
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    if fast:
        flags |= cv2.CALIB_CB_FAST_CHECK
    found, corners = cv2.findChessboardCorners(gray, (cols, rows), flags)
    if not found:
        return None
    corners = corners.reshape(-1, 1, 2)   # OpenCV 5 returns N x 2, OpenCV 4 returned N x 1 x 2: use one shape
    if fast:
        return corners
    # cornerSubPix takes HALF the window size, so the tutorial's fixed (11, 11) searches 23 x 23 px (2 * 11 + 1).
    # On a far board the squares are only ~10 px, so the window reaches the next corner and corners jumped onto
    # their neighbours (robot photos 2026-12-22: RMS 4.1 px). So: the window is sized from the smallest
    # corner spacing in this photo, and a photo whose refinement still moves a corner by more than a quarter of a
    # square is rejected.
    spacing = corner_spacing(corners, cols, rows)
    if spacing < MIN_SQUARE_PX:
        return None                       # squares too small to locate the corners reliably
    # Half-window = 0.4 of a square, so it cannot reach the next corner; kept between 2 px and the tutorial's 11 px.
    half = int(max(2, min(11, round(0.4 * spacing))))
    refined = cv2.cornerSubPix(gray, corners.copy(), (half, half), (-1, -1), SUBPIX_CRITERIA).reshape(-1, 1, 2)
    if np.max(np.linalg.norm(refined - corners, axis=2)) > 0.25 * spacing:
        return None
    return refined
# --- end ---


def calibrate(object_points: list[np.ndarray], image_points: list[np.ndarray], image_size: tuple[int, int],
              square_mm: float = 0.0, board: tuple[int, int] = (0, 0)) -> Calibration:
    """Run OpenCV's calibration on matching lists (one entry per photo) and measure the error per photo.

    RMS reprojection error: put the board corners back through the found K, distortion and board pose, and
    measure how far (in pixels) they land from where the corners were actually seen. Small = the model fits.
    """
    if len(object_points) < 3:
        raise ValueError(f"need at least 3 views of the board, got {len(object_points)} (aim for 15-20)")
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(object_points, image_points, image_size, None, None)
    per_image = []
    for obj, img, r, t in zip(object_points, image_points, rvecs, tvecs):
        projected, _ = cv2.projectPoints(obj, r, t, K, dist)
        per_image.append(float(np.sqrt(np.mean(np.sum((projected - img) ** 2, axis=2)))))
    return Calibration(K=K, dist=dist.ravel(), image_size=tuple(image_size), rms=float(rms),
                       n_images=len(object_points), square_mm=square_mm, board=board,
                       per_image_error=tuple(per_image), created=time.strftime("%Y-%m-%d %H:%M"))


# ---------------------------------------------------------------------------------------------------
# Saving and loading (plain YAML, readable by people)
# ---------------------------------------------------------------------------------------------------

def save_calibration(calib: Calibration, path: Path, camera: str) -> None:
    data = {
        "camera": camera,
        "created": calib.created,
        "image_width": int(calib.image_size[0]),
        "image_height": int(calib.image_size[1]),
        "K": [[round(float(v), 4) for v in row] for row in calib.K],
        "dist": [round(float(v), 6) for v in calib.dist],
        "rms_px": round(calib.rms, 4),
        "n_images": calib.n_images,
        "square_mm": calib.square_mm,
        "board_inner_corners": list(calib.board),
        "per_image_error_px": [round(e, 3) for e in calib.per_image_error],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# Camera calibration made by scripts/calibrate.py. K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]"
                    " in pixels; dist = k1, k2, p1, p2, k3.\n" + yaml.safe_dump(data, sort_keys=False),
                    encoding="utf-8")


def load_calibration(path: Path) -> Calibration:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return Calibration(K=np.array(data["K"], dtype=np.float64), dist=np.array(data["dist"], dtype=np.float64),
                       image_size=(data["image_width"], data["image_height"]), rms=data["rms_px"],
                       n_images=data["n_images"], square_mm=data["square_mm"],
                       board=tuple(data["board_inner_corners"]),
                       per_image_error=tuple(data["per_image_error_px"]), created=data["created"])


# ---------------------------------------------------------------------------------------------------
# Run time: undistortion and distance
# ---------------------------------------------------------------------------------------------------

class Undistorter:
    """Removes lens distortion from every frame, fast: the pixel mapping is computed ONCE (initUndistortRectifyMap)
    and each frame is only remapped (~1-2 ms at 640 x 480).

    The new image keeps the same K (newCameraMatrix = K), so pixel coordinates in undistorted frames follow the
    plain pinhole model with the calibrated fx, fy, cx, cy; a thin border may turn black where no pixels exist.
    """

    def __init__(self, calib: Calibration) -> None:
        self.calib = calib
        self.map1, self.map2 = cv2.initUndistortRectifyMap(calib.K, calib.dist, None, calib.K,
                                                           calib.image_size, cv2.CV_16SC2)

    def __call__(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        if (w, h) != tuple(self.calib.image_size):
            raise ValueError(f"frame is {w}x{h} but the calibration is for "
                             f"{self.calib.image_size[0]}x{self.calib.image_size[1]}")
        return cv2.remap(image, self.map1, self.map2, cv2.INTER_LINEAR)


def estimate_distance(h: float, image_height: int, fy: float, person_height_m: float) -> float:
    """Distance to the person from their apparent height (pinhole model):  Z = fy * H / h_pixels.

    h is the measured height as a fraction of the image height, so h_pixels = h * image_height.
    H is an ASSUMED real height (person.assumed_height_m): a person 10 % shorter than assumed is estimated
    about 11 % too far away (1 / 0.9 = 1.11). That is the main limitation.
    """
    if h <= 0:
        raise ValueError(f"height fraction must be positive, got {h}")
    return fy * person_height_m / (h * image_height)


def with_distance(m: Measurement, calib: Optional[Calibration], person_height_m: float,
                  image_height: int) -> Measurement:
    """Return a copy of the Measurement with distance_m filled in. distance_m is None when the estimate would be
    wrong: no calibration, nobody in view, or h is unreliable (feet cut or hidden, so h is too small and the
    distance would come out too large)."""
    if calib is None or not m.detected or not m.h_reliable or m.h <= 0:
        return replace(m, distance_m=None)
    return replace(m, distance_m=estimate_distance(m.h, image_height, calib.fy, person_height_m))
