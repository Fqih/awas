"""YAML config loading and validation."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from awas.scheduler import SchedulerConfig

_CAM_ID = re.compile(r"^[A-Za-z0-9_-]+$")
DEFAULT_CLASSES = {0: "Airplane", 1: "Bird", 2: "Drone", 3: "Helicopter"}


class ConfigError(ValueError):
    """Raised for any invalid or unreadable configuration."""


@dataclass(frozen=True)
class CameraConfig:
    id: str
    source: int | str


@dataclass(frozen=True)
class Config:
    cameras: tuple[CameraConfig, ...]
    model_path: str = "models/yolo11n_drone_ncnn_model"
    imgsz: int = 320
    conf: float = 0.25
    classes: dict[int, str] = field(default_factory=lambda: dict(DEFAULT_CLASSES))
    drone_class: int = 2
    budget_hz: float | None = None
    motion_saturation: float = 0.01
    confirm_hits: int = 3
    data_dir: str = "data"
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)


def _camera(raw: object) -> CameraConfig:
    if not isinstance(raw, dict) or "id" not in raw or "source" not in raw:
        raise ConfigError("each camera needs 'id' and 'source'")
    cam_id = str(raw["id"])
    if not _CAM_ID.match(cam_id):
        raise ConfigError(f"camera id {cam_id!r} must match [A-Za-z0-9_-]+")
    src = raw["source"]
    return CameraConfig(cam_id, src if isinstance(src, int) else str(src))


def _finite(value: object, name: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ConfigError(f"{name} must be a finite number")
    return number


def parse_config(raw: dict) -> Config:
    try:
        return _parse(raw)
    except ConfigError:
        raise
    except (TypeError, ValueError, AttributeError) as exc:
        raise ConfigError(f"invalid config: {exc}") from exc


def _parse(raw: dict) -> Config:
    cams_raw = raw.get("cameras") or []
    if not cams_raw:
        raise ConfigError("config needs at least one camera under 'cameras'")
    cameras = tuple(_camera(c) for c in cams_raw)
    ids = [c.id for c in cameras]
    if len(set(ids)) != len(ids):
        raise ConfigError("camera ids must be unique")

    classes = {int(k): str(v) for k, v in (raw.get("classes") or DEFAULT_CLASSES).items()}
    drone_class = int(raw.get("drone_class", 2))
    if drone_class not in classes:
        raise ConfigError(f"drone_class {drone_class} is not in 'classes'")

    budget = raw.get("budget_hz", "auto")
    budget_hz = None if budget in (None, "auto") else _finite(budget, "budget_hz")
    if budget_hz is not None and budget_hz <= 0:
        raise ConfigError("budget_hz must be > 0 or 'auto'")

    imgsz = int(raw.get("imgsz", 320))
    conf = _finite(raw.get("conf", 0.25), "conf")
    confirm_hits = int(raw.get("confirm_hits", 3))
    saturation = _finite(raw.get("motion_saturation", 0.01), "motion_saturation")
    if imgsz <= 0 or not 0 < conf < 1 or confirm_hits < 1 or saturation <= 0:
        raise ConfigError("imgsz > 0, 0 < conf < 1, confirm_hits >= 1, motion_saturation > 0")

    try:
        scheduler = SchedulerConfig(
            **{k: float(v) for k, v in (raw.get("scheduler") or {}).items()}
        )
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"invalid scheduler settings: {exc}") from exc

    return Config(
        cameras=cameras,
        model_path=str(raw.get("model_path", Config.model_path)),
        imgsz=imgsz,
        conf=conf,
        classes=classes,
        drone_class=drone_class,
        budget_hz=budget_hz,
        motion_saturation=saturation,
        confirm_hits=confirm_hits,
        data_dir=str(raw.get("data_dir", "data")),
        scheduler=scheduler,
    )


def load_config(path: str | Path) -> Config:
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"cannot read config {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError("config root must be a mapping")
    return parse_config(raw)
