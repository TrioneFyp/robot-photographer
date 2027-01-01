# Robot Photographer (CO4204 Mini Project, C3)

A TurtleBot-style robot (Kobuki base + Orbbec Astra camera, with a laptop riding on it) that **finds a person,
judges the framing, drives until the person is centred and the right size, takes the photo and makes a contact
sheet**. It **stops
when it loses the person**, on a stale camera frame, on the e-stop key, and on its own bumper.
Everything runs on a CPU: MediaPipe pose landmarks → measurements → framing score → state machine and
proportional controller → safety gate → Kobuki base over USB.

![block diagram](assets/block_diagram.png)

## Hardware

| Part | What we used |
|---|---|
| Robot base | Yujin Kobuki (TurtleBot 2 style), connected to the laptop by its USB cable (FTDI serial, 115200 baud) |
| Camera | Orbbec Astra (USB, read through Orbbec's OpenNI2), mounted 34 cm above the floor, pointing almost level (~2° up) |
| Laptop | Windows 11, CPU only (Ryzen 3, 8 GB RAM), with WSL2 Ubuntu 24.04; it rides on the robot |
| No ROS | The robot has no computer of its own; the laptop talks to the base directly |

Any laptop webcam is enough for the dry run (no robot needed).

## Install

### A. Windows: dry runs, clip replay, simulator, tests (no robot needed)
Python 3.11 (any 3.9-3.14 with a MediaPipe wheel works). In PowerShell, from this folder:
```powershell
py -3.11 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python scripts\download_model.py        # MediaPipe pose model -> models/
.venv\Scripts\python scripts\check_env.py              # versions, model, webcam: all OK?
.venv\Scripts\python -m pytest -q                      # 263 tests, ~20 s
```

### B. The robot: Ubuntu in WSL (camera and base are passed to Ubuntu over USB)
1. Windows, once: install usbipd-win: `winget install --interactive --exact dorssel.usbipd-win`, and WSL Ubuntu
   24.04 (`wsl --install -d Ubuntu-24.04`).
2. Plug the Astra and the Kobuki (switched on) into the laptop. In an **administrator** PowerShell:
   ```powershell
   usbipd list                               # Astra = 2bc5:0401, Kobuki = 0403:6001
   usbipd bind --busid <busid>               # once per device
   usbipd attach --wsl --busid <busid>       # each time they are plugged in or WSL restarts (Ubuntu must be open)
   ```
3. In Ubuntu, from the project folder (`cd /mnt/c/<path to this folder>`), once:
   ```bash
   sudo bash scripts/wsl/setup_astra.sh      # packages, Orbbec OpenNI2 runtime, USB rule, dialout group, ~/photobot-venv
   ```
   then in PowerShell `wsl --shutdown`, open Ubuntu again and re-attach both devices (step 2).
4. Check, in Ubuntu (`py=~/photobot-venv/bin/python`):
   ```bash
   $py scripts/download_model.py
   $py scripts/check_env.py --robot          # Astra frames OK
   $py scripts/kobuki_check.py               # READ ONLY: battery, bumpers, firmware; sends no motion command
   ```

## Run

| What | Command (Windows: `.venv\Scripts\python`, Ubuntu: `~/photobot-venv/bin/python`) |
|---|---|
| Dry run, laptop webcam (prints commands; obey them by hand) | `python scripts/run_session.py --session dry1` |
| Replay a recorded clip | `python scripts/run_session.py --session clip --file data/clips/stand_3m.mp4 --robot --no-prompt` |
| Simulator (10 start positions, plots) | `python scripts/simulate.py` |
| Robot camera, dry run (Ubuntu) | `python scripts/run_session.py --session robotdry --robot` |
| **Robot driving** (Ubuntu) | `python scripts/run_session.py --session run1 --robot --sink kobuki --armed` |
| **Robot driving, no questions about the run** (Ubuntu) | `python scripts/run_session.py --robot --sink kobuki --armed --no-prompt` |

**Driving the robot:** only with `--armed`, after typing `yes` at the prompt, with the robot on the floor in a
clear area of at least 6 m × 3 m (the subject starts **2.5-5 m** away; the robot stops about 3.5 m from them) and one person ready at the
e-stop. First time on a new machine: run `scripts/kobuki_check.py` first, and test with the wheels off the floor.

**Keys** (program window selected): **SPACE** = e-stop (stops at once and stays stopped; press again to release),
**n** = next run, **g / b** = the last photo is well / badly framed, **q** = quit. The robot's power switch is the
hardware stop. Before each run the terminal asks for the person, start position and lighting (Enter = same).

**Skipping the questions:** `--no-prompt` works with any `run_session.py` command. The run details are then left blank in
`meta.json` and the results table, unless given once for the whole session with
`--person "member A" --start "3 m straight" --lighting normal`. With `--armed` you must still type `yes` to confirm
the clear area. Without `--session`, the session folder is named by date and time.

## Outputs (`sessions/<session>/`)

**Where data is saved:** in the `sessions` folder of this project. To change it, edit `session_dir` under `logging:` in
`config/default.yaml`. A relative path starts from the project folder; an absolute path also works, e.g.
`session_dir: C:/Users/me/photos` on Windows, or `session_dir: /mnt/c/Users/me/photos` in Ubuntu (WSL) for the same
folder. The folder is created if it does not exist. `--session NAME` sets only the name of the subfolder inside it.

| File | Content |
|---|---|
| `photos/runNN_HHMMSS_scoreS.jpg` | the photo (clean, no overlay); `_overlay.jpg` = the debug view at that moment |
| `photos/runNN_HHMMSS_FAIL.jpg` | last frame of a failed run |
| `contact_sheet.jpg` | every run's photo with run number, time to shot, score, PASS / FAIL |
| `runNN/log.csv` | one row per loop: frame age, state, measurements, score, wanted and sent commands, safety rules |
| `runNN/overlay.mp4`, `runNN/meta.json` | debug video; run details, result, full config used, git commit |

Analysis: `scripts/plot_run.py --session NAME`, `scripts/summarize_tests.py --session NAME --judge` (writes
`docs/TEST_RESULTS.md`), `scripts/failure_bundle.py --run sessions/NAME/runNN`.

## Configuration
All tunable values are in `config/default.yaml` (each with a one-line reason); `config/robot.yaml` overrides them
for the robot (camera source, eased framing for the low camera).

## Software versions
Python 3.11.1 (Windows) and 3.12.3 (WSL Ubuntu 24.04.3). MediaPipe 1.4.0 (Pose Landmarker lite),
opencv-contrib-python 5.1.0.95, NumPy 2.4.6 / 2.5.5, PyYAML 6.0.5, matplotlib 3.11.2, pyserial 3.5, pytest 9.2.0
(`requirements.txt`). Orbbec OpenNI2 2.3.0.88 runtime (downloaded by the setup script). Kobuki firmware 1.1.4,
hardware 1.0.4. No ROS.

## Third-party code and models
- MediaPipe Pose Landmarker model (Google, Apache 2.0), pre-trained, downloaded by `scripts/download_model.py`.
- Orbbec OpenNI2 runtime and udev rule (github.com/orbbec/ros_astra_camera, commit `210f530`, Apache 2.0),
  downloaded by the setup script.
- Adapted code, marked in the source with `# --- adapted from … ---`: OpenCV-Python tutorial
  "Camera Calibration" (docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html) in `calibration.py`; Kobuki
  velocity → speed/radius conversion from `diff_drive.cpp` (github.com/kobuki-base/kobuki_core, BSD) in `kobuki.py`.
- Followed, not copied: the Kobuki serial protocol specification (kobuki.readthedocs.io/en/devel/protocol.html); the
  OpenNI2 C API headers.

## Known limitations
- One person only; a second person or an arm in front of the subject is not detected as a problem.
- The person must stand still and face the camera; the robot only turns and drives straight (no side-stepping).
- The camera is 34 cm high and almost level, so a person **nearer than about 2.5 m** has their head above the
  picture. The pose detector needs the head, so the robot does not see them: it searches (turns) and then stops
  with "no one found". It does not reverse blindly (it has no rear sensor). Start the subject 2.5-5 m away.
- With the low level camera the photo has the person in the upper part of the picture with floor below.
- The distance shown assumes a 1.70 m person (it is logged, not used to steer).
- Dim light and a bright window behind the person are expected to make pose detection less reliable. Only one
  dim run was tested (run 19, passed).
- If the program is killed outright, the base stops by itself only after about 2 s (measured on blocks); while the program runs, its 0.5 s watchdog stops it sooner. The power switch is the
  hardware stop.

## Test evidence
The 21 laboratory runs of 22 December 2026 are in `sessions/photos10/`, with a contact sheet and a table
of results. Each run has its photo, `log.csv` and `meta.json`. Result: 12 of 18 framing attempts passed (67%), leaving out two aborted launches (5, 16) and the safety
test (20). Run 12 is the failure analysed in the report.

## Authors
Group: **Trione**

- S. D. D. Samarakoon
- H. K. V. Methsandi
- S. D. Weerathunga
