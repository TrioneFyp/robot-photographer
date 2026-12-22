"""Load config/default.yaml (plus optional overrides) into typed dataclasses.

Role in the pipeline: every other module receives its numbers from the `Config` object built here, so
no tunable value is hard-coded anywhere else. The loader is deliberately strict: a missing key, a
misspelt key or a value of the wrong type stops the program with a clear message, because a silently
ignored typo (e.g. `max_lin` written as `max_lni`) could make the robot drive at a default speed nobody
chose.
"""

from __future__ import annotations

import dataclasses
import typing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "default.yaml"
ROBOT_CONFIG_PATH = PROJECT_ROOT / "config" / "robot.yaml"   # overrides for the real robot (scripts: --robot)


class ConfigError(ValueError):
    """Raised when a config file is missing keys, has unknown keys or has wrong value types."""


# ---------------------------------------------------------------------------------------------------
# One dataclass per YAML section. Field names must match the YAML keys exactly.
# ---------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class CameraConfig:
    source: str
    webcam_index: int
    width: int
    height: int
    calibration_file: Optional[str]


@dataclass(frozen=True)
class PoseConfig:
    model_path: str
    min_detection_confidence: float
    min_tracking_confidence: float
    min_presence_confidence: float


@dataclass(frozen=True)
class FramingWeights:
    size: float
    x: float
    cut: float


@dataclass(frozen=True)
class FramingConfig:
    mode: str
    target_h: float
    target_h_upper: float
    head_top_k: float
    min_leg_torso_ratio: float
    facing_min_ratio: float
    x_target: str
    margin: float
    margin_bottom: float
    min_visibility: float
    weights: FramingWeights
    good_size_tol: float
    good_x_tol: float
    good_frames: int
    smoothing_alpha: float


@dataclass(frozen=True)
class PersonConfig:
    assumed_height_m: float


@dataclass(frozen=True)
class ControlConfig:
    k_ang: float
    k_lin: float
    max_ang: float
    max_lin: float
    deadband_x: float
    deadband_size: float
    turn_first_threshold: float
    search_ang: float
    search_timeout_s: float
    backup_speed: float
    confirm_frames: int
    min_ang: float
    min_lin: float


@dataclass(frozen=True)
class SafetyConfig:
    lost_timeout_s: float
    reacquire_window_s: float
    stale_frame_s: float
    lidar_enabled: bool
    lidar_stop_m: float
    lidar_front_deg: float
    estop_key: str


@dataclass(frozen=True)
class CaptureConfig:
    settle_s: float
    timeout_s: float
    contact_sheet_cols: int
    thumb_width: int


@dataclass(frozen=True)
class LoggingConfig:
    save_overlay_video: bool
    session_dir: str


@dataclass(frozen=True)
class SimConfig:
    camera_height_m: float
    camera_pitch_deg: float
    focal_px: float
    person_height_m: float
    dt_s: float
    noise_px: float
    drop_rate: float
    min_detect_h_px: float
    max_time_s: float
    latency_steps: int
    wheel_gain: float
    wheel_deadzone_mm_s: float


@dataclass(frozen=True)
class KobukiConfig:
    port: str
    baud: int
    wheelbase_m: float
    send_hz: float
    watchdog_s: float
    feedback_timeout_s: float
    hard_max_lin: float
    hard_max_ang: float
    stop_on_bumper: bool
    stop_on_cliff: bool
    stop_on_wheel_drop: bool


@dataclass(frozen=True)
class LoopConfig:
    target_hz: float


@dataclass(frozen=True)
class Config:
    camera: CameraConfig
    pose: PoseConfig
    framing: FramingConfig
    person: PersonConfig
    control: ControlConfig
    safety: SafetyConfig
    capture: CaptureConfig
    logging: LoggingConfig
    sim: SimConfig
    kobuki: KobukiConfig
    loop: LoopConfig

    def resolve_path(self, relative: str) -> Path:
        """Turn a path from the config (relative to the project root) into an absolute Path."""
        p = Path(relative)
        return p if p.is_absolute() else PROJECT_ROOT / p


# Allowed values for the "choose one" settings.
_CHOICES = {
    "camera.source": {"webcam", "file", "openni2", "http", "ros"},
    "framing.mode": {"full_body", "upper_body"},
    "framing.x_target": {"thirds", "center"},
}


# ---------------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------------

def _check_type(value: Any, expected: Any, where: str) -> Any:
    """Check one leaf value against its annotated type; return it (ints are accepted as floats)."""
    origin = typing.get_origin(expected)
    if origin is typing.Union:  # Optional[X] is Union[X, None]
        args = [a for a in typing.get_args(expected) if a is not type(None)]
        if value is None:
            return None
        return _check_type(value, args[0], where)

    # bool is a subclass of int in Python, so check it first to stop `true` being accepted as a number.
    if expected is bool:
        ok = isinstance(value, bool)
    elif expected is int:
        ok = isinstance(value, int) and not isinstance(value, bool)
    elif expected is float:
        ok = isinstance(value, (int, float)) and not isinstance(value, bool)
        if ok:
            value = float(value)
    elif expected is str:
        ok = isinstance(value, str)
    else:
        raise ConfigError(f"{where}: unsupported type {expected!r} in the config dataclass")

    if not ok:
        raise ConfigError(f"{where}: expected {expected.__name__}, got {value!r} ({type(value).__name__})")
    return value


def _build(cls: type, data: Any, where: str) -> Any:
    """Recursively build dataclass `cls` from a dict, failing on missing or unknown keys."""
    if not isinstance(data, dict):
        raise ConfigError(f"{where or 'config'}: expected a mapping of keys, got {data!r}")

    hints = typing.get_type_hints(cls)
    field_names = [f.name for f in dataclasses.fields(cls)]

    unknown = sorted(set(data) - set(field_names))
    missing = [n for n in field_names if n not in data]
    if unknown:
        raise ConfigError(f"{where or 'config'}: unknown key(s) {unknown} — misspelt? allowed: {field_names}")
    if missing:
        raise ConfigError(f"{where or 'config'}: missing key(s) {missing}")

    kwargs = {}
    for name in field_names:
        key_path = f"{where}.{name}" if where else name
        expected = hints[name]
        if dataclasses.is_dataclass(expected):
            kwargs[name] = _build(expected, data[name], key_path)
        else:
            kwargs[name] = _check_type(data[name], expected, key_path)
            if key_path in _CHOICES and kwargs[name] not in _CHOICES[key_path]:
                raise ConfigError(
                    f"{key_path}: {kwargs[name]!r} is not one of {sorted(_CHOICES[key_path])}"
                )
    return cls(**kwargs)


def _deep_merge(base: dict, override: dict, where: str = "") -> dict:
    """Return `base` with values from `override` replacing it; override may not add new keys."""
    merged = dict(base)
    for key, value in override.items():
        key_path = f"{where}.{key}" if where else key
        if key not in base:
            raise ConfigError(f"override {key_path}: unknown key — overrides can only change existing keys")
        if isinstance(value, dict) and isinstance(base[key], dict):
            merged[key] = _deep_merge(base[key], value, key_path)
        else:
            merged[key] = value
    return merged


def _read_yaml(path: Path) -> dict:
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: the file is empty or not a mapping of keys")
    return data


def load_config(path: Path | str = DEFAULT_CONFIG_PATH, override_path: Path | str | None = None) -> Config:
    """Load the main config file, apply an optional override file (e.g. config/robot.yaml), validate.

    Raises ConfigError with the exact key path when anything is wrong.
    """
    data = _read_yaml(Path(path))
    if override_path is not None:
        data = _deep_merge(data, _read_yaml(Path(override_path)))
    return _build(Config, data, "")
