"""Command line entry points: `awas` (headless + dashboard) and `awas-desktop`."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections.abc import MutableMapping
from pathlib import Path

import numpy as np

from awas.alerts import notifier_from_env
from awas.capture import CameraSource
from awas.config import Config, ConfigError, load_config
from awas.core import Engine
from awas.motion import MotionMeter
from awas.server import LOCAL_HOSTS as SERVER_LOCAL_HOSTS
from awas.server import create_app, make_server
from awas.store import EventStore

log = logging.getLogger(__name__)
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def load_dotenv(path: str | Path = ".env", env: MutableMapping[str, str] = os.environ) -> None:
    p = Path(path)
    if not p.is_file():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip("'\"")
        if key and value and key not in env:
            env[key] = value


def build_engine(cfg: Config) -> Engine:
    from awas.detector import YoloDetector, measure_budget_hz
    from awas.tracker import CameraTracker

    detector = YoloDetector(cfg.model_path, cfg.imgsz, cfg.conf)
    budget = cfg.budget_hz or measure_budget_hz(detector, np.zeros((480, 640, 3), np.uint8))
    log.info("inference budget: %.1f Hz", budget)
    sources = {
        c.id: CameraSource(c.id, c.source, MotionMeter(cfg.motion_saturation)) for c in cfg.cameras
    }
    trackers = {c.id: CameraTracker() for c in cfg.cameras}
    store = EventStore(Path(cfg.data_dir) / "awas.db")
    return Engine(cfg, sources, detector, trackers, notifier_from_env(), store, budget)


def _prepare(config_path: str) -> Engine | int:
    """Load config and build the engine, or return an exit code after printing why."""
    try:
        cfg = load_config(config_path)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    if not Path(cfg.model_path).exists():
        print(
            f"model not found: {cfg.model_path} (export one with scripts/export_ncnn.py)",
            file=sys.stderr,
        )
        return 2
    load_dotenv()
    try:
        return build_engine(cfg)
    except ImportError:
        print("detector needs the 'detect' extra: pip install 'awas[detect]'", file=sys.stderr)
        return 2


def _setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="awas", description="Multi-camera drone watch")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--listen", default="127.0.0.1", help="dashboard bind address")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    _setup_logging()
    engine = _prepare(args.config)
    if isinstance(engine, int):
        return engine
    if args.listen not in LOCAL_HOSTS:
        log.warning(
            "dashboard on %s has no authentication; keep it on a trusted network", args.listen
        )
    engine.start()
    try:
        hosts = SERVER_LOCAL_HOSTS if args.listen in LOCAL_HOSTS else ["*"]
        make_server(create_app(engine, allowed_hosts=hosts), args.listen, args.port).run()
    finally:
        engine.close()
    return 0


def desktop_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="awas-desktop", description="Awas desktop app")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args(argv)
    _setup_logging()
    engine = _prepare(args.config)
    if isinstance(engine, int):
        return engine
    from awas.desktop import run

    return run(engine)
