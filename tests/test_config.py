"""Tests for photobot.config: the real config loads, and every kind of mistake fails loudly."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from photobot.config import DEFAULT_CONFIG_PATH, Config, ConfigError, load_config


# write a temporary YAML file
def _write(tmp_path: Path, data: dict, name: str = "cfg.yaml") -> Path:
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


# the default config as a dict
@pytest.fixture
def default_data() -> dict:
    return yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))


# default config loads
def test_default_config_loads_with_expected_values():
    cfg = load_config()
    assert isinstance(cfg, Config)
    assert cfg.camera.source == "webcam"
    assert cfg.camera.calibration_file is None
    assert cfg.framing.weights.x == 2.0
    assert cfg.control.max_lin == 0.12
    assert cfg.safety.lidar_enabled is False
    assert cfg.loop.target_hz == 10.0


# whole numbers are fine for decimals
def test_ints_are_accepted_for_float_fields(tmp_path, default_data):
    default_data["control"]["search_timeout_s"] = 25  # written without ".0"
    cfg = load_config(_write(tmp_path, default_data))
    assert cfg.control.search_timeout_s == 25.0
    assert isinstance(cfg.control.search_timeout_s, float)


# missing key is an error
def test_missing_key_fails(tmp_path, default_data):
    del default_data["safety"]["lost_timeout_s"]
    with pytest.raises(ConfigError, match=r"safety.*missing.*lost_timeout_s"):
        load_config(_write(tmp_path, default_data))


# misspelt key is an error
def test_misspelt_key_fails(tmp_path, default_data):
    default_data["control"]["max_lni"] = default_data["control"].pop("max_lin")
    with pytest.raises(ConfigError, match=r"control.*unknown.*max_lni"):
        load_config(_write(tmp_path, default_data))


# missing section is an error
def test_missing_section_fails(tmp_path, default_data):
    del default_data["safety"]
    with pytest.raises(ConfigError, match=r"missing.*safety"):
        load_config(_write(tmp_path, default_data))


# wrong type is an error
def test_wrong_type_fails(tmp_path, default_data):
    default_data["control"]["max_lin"] = "0.12"  # a string, e.g. quoted by mistake
    with pytest.raises(ConfigError, match=r"control\.max_lin: expected float"):
        load_config(_write(tmp_path, default_data))


# true / false is not a number
def test_bool_is_not_accepted_as_number(tmp_path, default_data):
    default_data["framing"]["good_frames"] = True
    with pytest.raises(ConfigError, match=r"framing\.good_frames: expected int"):
        load_config(_write(tmp_path, default_data))


# unknown option is an error
def test_invalid_choice_fails(tmp_path, default_data):
    default_data["framing"]["x_target"] = "centre"  # British spelling is not an allowed value
    with pytest.raises(ConfigError, match=r"framing\.x_target"):
        load_config(_write(tmp_path, default_data))


# typos inside sub-sections are caught
def test_nested_weights_misspelt_key_fails(tmp_path, default_data):
    default_data["framing"]["weights"] = {"size": 1.0, "x": 2.0, "cutt": 1.0}
    with pytest.raises(ConfigError, match=r"framing\.weights.*unknown.*cutt"):
        load_config(_write(tmp_path, default_data))


# override changes only its own keys
def test_override_file_changes_only_given_keys(tmp_path):
    override = _write(tmp_path, {"control": {"max_lin": 0.08}}, "robot.yaml")
    cfg = load_config(DEFAULT_CONFIG_PATH, override)
    assert cfg.control.max_lin == 0.08
    assert cfg.control.max_ang == 0.4  # untouched


# override cannot add new keys
def test_override_with_unknown_key_fails(tmp_path):
    override = _write(tmp_path, {"control": {"max_speed": 0.08}}, "robot.yaml")
    with pytest.raises(ConfigError, match=r"override control\.max_speed"):
        load_config(DEFAULT_CONFIG_PATH, override)


# robot config uses the Astra camera
def test_robot_config_selects_the_astra():
    from photobot.config import ROBOT_CONFIG_PATH
    cfg = load_config(DEFAULT_CONFIG_PATH, ROBOT_CONFIG_PATH)
    assert cfg.camera.source == "openni2"
    assert cfg.control.max_lin == 0.12  # everything else unchanged


# missing file is an error
def test_missing_file_fails(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")


# paths start at the project folder
def test_resolve_path_is_relative_to_project_root():
    cfg = load_config()
    model = cfg.resolve_path(cfg.pose.model_path)
    assert model.is_absolute()
    assert model.parts[-2:] == ("models", "pose_landmarker_lite.task")
