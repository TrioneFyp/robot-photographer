"""Check that this machine can run the project: versions, OpenCV package conflict, webcams, model file, config.

Usage:
    python scripts/check_env.py            # laptop: webcams 0-3
    python scripts/check_env.py --robot    # inside WSL: config/robot.yaml + the robot's Astra instead of webcams

Prints OK / PROBLEM lines and exits with code 0 only if no problems were found.
"""

from __future__ import annotations

import platform
import sys
from importlib import metadata
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))  # so `import photobot` works without installing it

problems: list[str] = []


def ok(msg: str) -> None:
    print(f"  OK       {msg}")


def problem(msg: str) -> None:
    print(f"  PROBLEM  {msg}")
    problems.append(msg)


def check_versions() -> None:
    print("Versions")
    ok(f"Python {platform.python_version()} ({sys.executable})")
    for module_name, label in [("cv2", "OpenCV"), ("mediapipe", "MediaPipe"), ("numpy", "NumPy"),
                               ("yaml", "PyYAML"), ("pytest", "pytest"), ("matplotlib", "matplotlib")]:
        try:
            module = __import__(module_name)
            ok(f"{label} {getattr(module, '__version__', '?')}")
        except Exception as exc:
            problem(f"{label} cannot be imported: {exc}")


def check_opencv_packages() -> None:
    # Two OpenCV wheels installed at once overwrite each other's files and break `import cv2`.
    print("OpenCV packages (exactly one allowed)")
    names = ["opencv-python", "opencv-contrib-python", "opencv-python-headless", "opencv-contrib-python-headless"]
    found = []
    for name in names:
        try:
            found.append(f"{name} {metadata.version(name)}")
        except metadata.PackageNotFoundError:
            pass
    if len(found) == 1:
        ok(found[0])
    else:
        problem(f"expected exactly one OpenCV package, found {found or 'none'}")


def check_mediapipe_tasks_api() -> None:
    print("MediaPipe Tasks API")
    try:
        from mediapipe.tasks.python import vision
        _ = vision.PoseLandmarker, vision.RunningMode.VIDEO
        ok("mediapipe.tasks.python.vision.PoseLandmarker and RunningMode.VIDEO available")
    except Exception as exc:
        problem(f"Pose Landmarker Tasks API not available: {exc}")


def check_webcams(max_index: int = 3) -> None:
    print(f"Webcams (trying indexes 0-{max_index}; each may take a few seconds)")
    import cv2

    working = []
    for index in range(max_index + 1):
        cap = cv2.VideoCapture(index)
        try:
            if not cap.isOpened():
                print(f"  -        index {index}: not available")
                continue
            got_frame, frame = cap.read()
            if got_frame and frame is not None:
                h, w = frame.shape[:2]
                ok(f"index {index}: opened, frame {w}x{h}")
                working.append(index)
            else:
                print(f"  -        index {index}: opened but returned no frame")
        finally:
            cap.release()
    if not working:
        problem("no working webcam found "
                "(is it plugged in / used by another app / blocked in Windows privacy settings?)")


def check_astra() -> None:
    print("Robot camera (Orbbec Astra through OpenNI2)")
    try:
        from photobot.openni2_camera import OpenNI2ColorCamera
        cam = OpenNI2ColorCamera()
        cam.open()
        try:
            result = None
            for _ in range(10):  # the first frames can take a moment after opening
                result = cam.read()
                if result is not None:
                    break
            if result is None:
                problem("Astra opened but sent no frame (re-attach: usbipd attach --wsl --busid <id>)")
            else:
                h, w = result[0].shape[:2]
                ok(f"Astra colour frame {w}x{h}, OpenNI2 {cam.version}, mirroring {cam.mirroring}")
        finally:
            cam.close()
    except Exception as exc:
        problem(f"Astra not readable: {exc}")


def check_config_and_model(robot: bool) -> None:
    print("Config and model file")
    try:
        from photobot.config import DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH, load_config
        cfg = load_config(DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH if robot else None)
        ok("config/default.yaml" + (" + config/robot.yaml" if robot else "") + " load and validate")
    except Exception as exc:
        problem(f"config: {exc}")
        return
    model = cfg.resolve_path(cfg.pose.model_path)
    if model.is_file() and model.stat().st_size > 0:
        ok(f"model {cfg.pose.model_path} present ({model.stat().st_size / 1e6:.1f} MB)")
    else:
        problem(f"model {cfg.pose.model_path} missing — run: python scripts/download_model.py")


def main() -> int:
    robot = "--robot" in sys.argv[1:]
    check_versions()
    check_opencv_packages()
    check_mediapipe_tasks_api()
    check_config_and_model(robot)
    if robot:
        check_astra()
    else:
        check_webcams()
    print()
    if problems:
        print(f"{len(problems)} problem(s) found:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
