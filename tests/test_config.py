import pytest

from awas.config import ConfigError, load_config, parse_config

BASE = {"cameras": [{"id": "cam1", "source": 0}, {"id": "cam2", "source": "rtsp://x/1"}]}


def test_minimal_config_gets_defaults():
    cfg = parse_config(BASE)
    assert [c.id for c in cfg.cameras] == ["cam1", "cam2"]
    assert cfg.cameras[0].source == 0
    assert cfg.cameras[1].source == "rtsp://x/1"
    assert cfg.imgsz == 320
    assert cfg.conf == 0.25
    assert cfg.budget_hz is None
    assert cfg.drone_class == 2
    assert cfg.classes[2] == "Drone"
    assert cfg.confirm_hits == 3
    assert cfg.scheduler.max_idle == 5.0


def test_overrides_are_applied():
    cfg = parse_config(
        {
            **BASE,
            "imgsz": 416,
            "budget_hz": 8,
            "confirm_hits": 2,
            "scheduler": {"max_idle": 3.0, "track_min_hz": 4},
        }
    )
    assert cfg.imgsz == 416
    assert cfg.budget_hz == 8.0
    assert cfg.confirm_hits == 2
    assert cfg.scheduler.max_idle == 3.0
    assert cfg.scheduler.track_min_hz == 4


def test_budget_auto_string_means_measure():
    assert parse_config({**BASE, "budget_hz": "auto"}).budget_hz is None


@pytest.mark.parametrize(
    "raw",
    [
        {},
        {"cameras": []},
        {"cameras": [{"id": "a"}]},
        {"cameras": [{"source": 0}]},
        {"cameras": [{"id": "a", "source": 0}, {"id": "a", "source": 1}]},
        {"cameras": [{"id": "a/b", "source": 0}]},
        {"cameras": [{"id": "", "source": 0}]},
        {**BASE, "budget_hz": 0},
        {**BASE, "budget_hz": -3},
        {**BASE, "imgsz": 0},
        {**BASE, "conf": 1.5},
        {**BASE, "confirm_hits": 0},
        {**BASE, "drone_class": 9},
        {**BASE, "scheduler": {"track_min_hz": 0}},
        {**BASE, "scheduler": {"nope": 1}},
    ],
)
def test_invalid_config_raises_config_error(raw):
    with pytest.raises(ConfigError):
        parse_config(raw)


def test_load_config_reads_yaml(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("cameras:\n  - {id: door, source: 1}\nimgsz: 320\n")
    assert load_config(f).cameras[0].id == "door"


def test_load_config_missing_file_is_config_error(tmp_path):
    with pytest.raises(ConfigError):
        load_config(tmp_path / "nope.yaml")


def test_example_config_is_valid():
    assert load_config("config.example.yaml").cameras


@pytest.mark.parametrize(
    "raw",
    [
        {**BASE, "imgsz": "big"},
        {**BASE, "budget_hz": "fast"},
        {**BASE, "budget_hz": float("nan")},
        {**BASE, "budget_hz": float("inf")},
        {**BASE, "conf": float("nan")},
        {"cameras": 5},
        {**BASE, "classes": [1, 2]},
        {**BASE, "scheduler": {"max_idle": float("nan")}},
        {**BASE, "scheduler": {"w_age": "x"}},
    ],
)
def test_malformed_values_raise_config_error_not_a_traceback(raw):
    with pytest.raises(ConfigError):
        parse_config(raw)


def test_numeric_strings_in_scheduler_are_coerced_to_float():
    cfg = parse_config({**BASE, "scheduler": {"w_age": "2", "max_idle": 4}})
    assert cfg.scheduler.w_age == 2.0 and isinstance(cfg.scheduler.w_age, float)
    assert cfg.scheduler.max_idle == 4.0
