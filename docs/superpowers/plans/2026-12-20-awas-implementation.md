# Awas Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build Awas, an attention-driven multi-camera drone watch for Raspberry Pi, with a desktop app and a public AGPL-3.0 repo.

**Architecture:** One capture thread per camera keeps only the latest frame and a cheap motion score. A pure scheduler picks which camera gets the next inference slot from a shared budget. One YOLO11n NCNN detector serves all cameras; one ByteTrack instance per camera keeps IDs. Alerts go to a Telegram worker queue and a SQLite log. FastAPI serves a single-file dashboard; `pywebview` wraps it for the desktop app.

**Tech Stack:** Python 3.11+, numpy, opencv-python-headless, PyYAML, requests, FastAPI, uvicorn, ultralytics (`detect` extra, NCNN), pywebview (`desktop` extra), pytest, ruff, uv.

**Spec:** `docs/superpowers/specs/2026-12-19-awas-design.md`

## Global Constraints

- Python `>=3.11`; dev environment pinned to 3.12 via `.python-version`. Dev machine default Python is 3.15, so always run through `uv run`.
- License AGPL-3.0 (Ultralytics is AGPL-3.0). Project name `Awas`, package `awas`, GitHub repo `Fqih/awas`.
- No Streamlit anywhere. One model, one runtime (NCNN). No GPU/ROCm code.
- Defaults from the spec: `imgsz=320`, `budget_hz = 0.8 / measured_latency`, `max_idle = 5 s`, `track_min_hz = 5`, weights `3.0 / 1.0 / 1.5 / 0.5 / 2.0`, `age_cap = 2 s`, alert needs 3 consecutive detections, one alert per track ID.
- `TELEGRAM_BOT_TOKEN` / `TELEGRAM_CHAT_ID` come from the environment only. `.env` is git-ignored. The token must never appear in logs.
- Server binds `127.0.0.1` by default. State-changing POST endpoints require header `X-Awas: 1`.
- Camera ids match `^[A-Za-z0-9_-]+$` (they appear in URLs).
- Commit identity: `Fqih <mhmdfkih21@gmail.com>`. No `Co-Authored-By` trailer, no "Generated with" footer. Commit style: `<type>: <lowercase description>`, imperative, max 72 chars.
- Pushes go through `~/.local/bin/git-push-notify`, never raw `git push`.
- Use `logging`, not `print`, in library code (`print` only for CLI user messages). Frozen dataclasses for value types. Files under 400 lines where practical.
- **Spec deviation (intentional):** the spec says non-picked cameras use "Kalman prediction only". `BYTETracker` has no public predict-only step, and calling `update` with empty detections would age and drop tracks. Instead, a camera that is not picked keeps its last tracks unchanged until its next inference. Task 1 step 7 amends the spec line.
- Model weights (`models/*.pt`) stay git-ignored until the owner confirms the dataset license (Task 15).

## Review Focus

1. A camera never opens or drops mid-run: other cameras must keep running, the dead one is shown offline, and it comes back when the stream returns (Task 9, Task 10 tests).
2. Telegram token missing, send fails, or the exception text contains the token: inference never blocks, the worker survives, the token never reaches the logs (Task 7 tests).
3. A drone track flickers (ID lost for one inference then found again): must not alert twice, and a miss must reset the 3-hit count (Task 7 tests).
4. A single camera, or all cameras motionless with no tracks: still swept within `max_idle`, no division by zero or busy loop (Task 2, Task 10 tests).
5. Bad config: no cameras, duplicate ids, id containing `/`, non-positive budget or thresholds: clear `ConfigError`, never a stack trace deep in a thread (Task 3 tests).

---

### Task 1: Project scaffold

**Files:**
- Create: `pyproject.toml`, `.python-version`, `.gitignore`, `.env.example`, `LICENSE`, `README.md` (stub), `src/awas/__init__.py`, `tests/__init__.py`, `tests/test_smoke.py`
- Modify: `docs/superpowers/specs/2026-12-19-awas-design.md` (one line)

**Interfaces:**
- Produces: importable package `awas` with `awas.__version__ == "0.1.0"`; `uv run pytest` works.

- [ ] **Step 1: Set local git identity**

```bash
cd /home/faqihhakim/Projek/awas
git config user.name Fqih
git config user.email mhmdfkih21@gmail.com
```

- [ ] **Step 2: Write the failing smoke test**

`tests/__init__.py` (empty file) and `tests/test_smoke.py`:

```python
import awas


def test_package_has_version():
    assert awas.__version__ == "0.1.0"
```

- [ ] **Step 3: Create project files**

`.python-version`:
```
3.12
```

`pyproject.toml`:
```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "awas"
version = "0.1.0"
description = "Attention-driven multi-camera drone watch for Raspberry Pi"
readme = "README.md"
requires-python = ">=3.11"
license = { text = "AGPL-3.0-or-later" }
dependencies = [
  "numpy>=1.26",
  "opencv-python-headless>=4.9",
  "pyyaml>=6",
  "requests>=2.31",
  "fastapi>=0.110",
  "uvicorn>=0.29",
]

[project.optional-dependencies]
detect = ["ultralytics>=8.3.127", "ncnn"]
desktop = ["pywebview>=5"]
dev = ["pytest>=8", "pytest-cov>=5", "httpx>=0.27", "ruff>=0.5"]

[project.scripts]
awas = "awas.cli:main"
awas-desktop = "awas.cli:desktop_main"

[tool.hatch.build.targets.wheel]
packages = ["src/awas"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-q"

[tool.ruff]
line-length = 100
src = ["src", "tests", "scripts"]
```

`.gitignore`:
```
.env
*.db
data/
snapshots/
.venv/
__pycache__/
*.egg-info/
dist/
.pytest_cache/
.coverage
.ruff_cache/
config.yaml
models/*.pt
models/*_ncnn_model/
```

`.env.example`:
```
# Copy to .env and fill in. Never commit .env.
TELEGRAM_BOT_TOKEN=
TELEGRAM_CHAT_ID=
```

`README.md`:
```
# Awas
```

`src/awas/__init__.py`:
```python
__version__ = "0.1.0"
```

- [ ] **Step 4: Download the license text**

```bash
curl -sSL https://www.gnu.org/licenses/agpl-3.0.txt -o LICENSE
head -3 LICENSE
```
Expected: first line contains `GNU AFFERO GENERAL PUBLIC LICENSE`.

- [ ] **Step 5: Install and run the smoke test**

```bash
uv sync --extra dev
uv run pytest tests/test_smoke.py -v
```
Expected: 1 passed.

- [ ] **Step 6: Run ruff**

```bash
uv run ruff check .
```
Expected: `All checks passed!`

- [ ] **Step 7: Amend the spec line about Kalman prediction**

In `docs/superpowers/specs/2026-12-19-awas-design.md` replace the diagram line
`(other cameras: Kalman prediction only)` with
`(other cameras: last tracks held until next inference)`.

- [ ] **Step 8: Commit**

```bash
git add -A
git commit -m "chore: scaffold project with agpl license and uv setup"
```

---

### Task 2: Scheduler

**Files:**
- Create: `src/awas/scheduler.py`
- Test: `tests/test_scheduler.py`

**Interfaces:**
- Produces:
  - `CameraState(cam_id: str, age: float, motion: float, drone_track: bool, other_track: bool, drone_conf: float)` frozen dataclass; `age` is seconds since the last inference, `float("inf")` if never run.
  - `SchedulerConfig(w_drone_track=3.0, w_conf=1.0, w_motion=1.5, w_other_track=0.5, w_age=2.0, age_cap=2.0, max_idle=5.0, track_min_hz=5.0)` frozen dataclass; raises `ValueError` if `age_cap`, `max_idle` or `track_min_hz` is `<= 0`.
  - `score(state: CameraState, cfg: SchedulerConfig) -> float`
  - `pick(states: Sequence[CameraState], cfg: SchedulerConfig) -> str | None`

- [ ] **Step 1: Write the failing tests**

`tests/test_scheduler.py`:
```python
import pytest

from awas.scheduler import CameraState, SchedulerConfig, pick, score

CFG = SchedulerConfig()


def cam(cam_id, age=0.0, motion=0.0, drone=False, other=False, conf=0.0):
    return CameraState(cam_id, age, motion, drone, other, conf)


def test_pick_empty_returns_none():
    assert pick([], CFG) is None


def test_single_camera_is_always_picked():
    assert pick([cam("a")], CFG) == "a"


def test_never_run_camera_has_finite_score_and_wins():
    assert score(cam("a", age=float("inf")), CFG) == pytest.approx(2.0)
    assert pick([cam("a", age=float("inf")), cam("b", age=1.0)], CFG) == "a"


def test_score_adds_all_terms():
    s = cam("a", age=2.0, motion=1.0, drone=True, other=True, conf=1.0)
    assert score(s, CFG) == pytest.approx(3.0 + 1.0 + 1.5 + 0.5 + 2.0)


def test_drone_camera_beats_idle_camera():
    states = [cam("a", age=0.3), cam("b", age=0.3, drone=True, conf=0.9)]
    assert pick(states, CFG) == "b"


def test_motion_beats_quiet_camera():
    assert pick([cam("a", age=0.1), cam("b", age=0.1, motion=0.8)], CFG) == "b"


def test_starved_camera_is_forced_even_when_drone_camera_scores_higher():
    states = [cam("drone", age=0.05, drone=True, conf=0.9), cam("idle", age=5.1)]
    assert pick(states, CFG) == "idle"


def test_oldest_starved_camera_goes_first():
    assert pick([cam("a", age=6.0), cam("b", age=9.0)], CFG) == "b"


def test_overdue_active_cameras_share_slots_oldest_first():
    states = [
        cam("a", age=0.3, drone=True, conf=0.9),
        cam("b", age=0.5, drone=True, conf=0.5),
    ]
    assert pick(states, CFG) == "b"


def test_active_camera_not_yet_due_still_wins_on_score():
    states = [cam("a", age=0.05, drone=True, conf=0.9), cam("b", age=0.1)]
    assert pick(states, CFG) == "a"


def test_all_idle_cameras_rotate_by_age():
    states = [cam("a", age=1.0), cam("b", age=2.0), cam("c", age=0.5)]
    assert pick(states, CFG) == "b"


@pytest.mark.parametrize("field", ["age_cap", "max_idle", "track_min_hz"])
def test_config_rejects_non_positive_values(field):
    with pytest.raises(ValueError):
        SchedulerConfig(**{field: 0})
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_scheduler.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'awas.scheduler'`.

- [ ] **Step 3: Implement**

`src/awas/scheduler.py`:
```python
"""Attention scheduler: choose which camera gets the next inference slot.

Pure functions only: no I/O, no model, no clock. The engine builds the
`CameraState` list and calls `pick`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class CameraState:
    cam_id: str
    age: float  # seconds since last inference; inf if never run
    motion: float  # 0..1 peak motion since last inference
    drone_track: bool
    other_track: bool
    drone_conf: float  # 0..1 last max drone confidence


@dataclass(frozen=True)
class SchedulerConfig:
    w_drone_track: float = 3.0
    w_conf: float = 1.0
    w_motion: float = 1.5
    w_other_track: float = 0.5
    w_age: float = 2.0
    age_cap: float = 2.0
    max_idle: float = 5.0
    track_min_hz: float = 5.0

    def __post_init__(self) -> None:
        for name in ("age_cap", "max_idle", "track_min_hz"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be > 0")


def score(s: CameraState, cfg: SchedulerConfig) -> float:
    return (
        cfg.w_drone_track * s.drone_track
        + cfg.w_conf * s.drone_conf
        + cfg.w_motion * s.motion
        + cfg.w_other_track * s.other_track
        + cfg.w_age * min(s.age / cfg.age_cap, 1.0)
    )


def pick(states: Sequence[CameraState], cfg: SchedulerConfig) -> str | None:
    if not states:
        return None
    starved = [s for s in states if s.age > cfg.max_idle]
    if starved:
        return max(starved, key=lambda s: s.age).cam_id
    period = 1.0 / cfg.track_min_hz
    due = [s for s in states if (s.drone_track or s.other_track) and s.age >= period]
    if due:
        return max(due, key=lambda s: s.age).cam_id
    return max(states, key=lambda s: (score(s, cfg), s.age)).cam_id
```

- [ ] **Step 4: Run to verify pass**

Run: `uv run pytest tests/test_scheduler.py -v`
Expected: all pass. Then `uv run pytest tests/test_scheduler.py --cov=awas.scheduler --cov-report=term-missing` shows 100%.

- [ ] **Step 5: Commit**

```bash
git add src/awas/scheduler.py tests/test_scheduler.py
git commit -m "feat: add attention scheduler"
```

---

### Task 3: Config

**Files:**
- Create: `src/awas/config.py`, `config.example.yaml`
- Test: `tests/test_config.py`

**Interfaces:**
- Consumes: `SchedulerConfig` from Task 2.
- Produces:
  - `ConfigError(ValueError)`
  - `CameraConfig(id: str, source: int | str)`
  - `Config(cameras: tuple[CameraConfig, ...], model_path: str, imgsz: int, conf: float, classes: dict[int, str], drone_class: int, budget_hz: float | None, motion_saturation: float, confirm_hits: int, data_dir: str, scheduler: SchedulerConfig)`; `budget_hz is None` means "measure at startup".
  - `parse_config(raw: dict) -> Config`, `load_config(path: str | Path) -> Config`.

- [ ] **Step 1: Write the failing tests**

`tests/test_config.py`:
```python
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
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_config.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'awas.config'`.

- [ ] **Step 3: Implement**

`src/awas/config.py`:
```python
"""YAML config loading and validation."""

from __future__ import annotations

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


def parse_config(raw: dict) -> Config:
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
    budget_hz = None if budget in (None, "auto") else float(budget)
    if budget_hz is not None and budget_hz <= 0:
        raise ConfigError("budget_hz must be > 0 or 'auto'")

    imgsz = int(raw.get("imgsz", 320))
    conf = float(raw.get("conf", 0.25))
    confirm_hits = int(raw.get("confirm_hits", 3))
    saturation = float(raw.get("motion_saturation", 0.01))
    if imgsz <= 0 or not 0 < conf < 1 or confirm_hits < 1 or saturation <= 0:
        raise ConfigError("imgsz > 0, 0 < conf < 1, confirm_hits >= 1, motion_saturation > 0")

    try:
        scheduler = SchedulerConfig(**(raw.get("scheduler") or {}))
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
```

`config.example.yaml`:
```yaml
# Awas example config. Copy to config.yaml and edit.
cameras:
  - id: cam1
    source: 0                       # USB camera index
  - id: cam2
    source: rtsp://user:pass@192.168.1.20:554/stream1

model_path: models/yolo11n_drone_ncnn_model
imgsz: 320
conf: 0.25                          # detector floor; ByteTrack uses 0.5 for new tracks
classes: {0: Airplane, 1: Bird, 2: Drone, 3: Helicopter}
drone_class: 2
budget_hz: auto                     # or a number; auto = 0.8 / measured latency
confirm_hits: 3                     # consecutive detections before an alert
motion_saturation: 0.01             # fraction of changed pixels that counts as full motion
data_dir: data

scheduler:
  max_idle: 5.0                     # seconds before an idle camera is forced to run
  track_min_hz: 5.0                 # minimum inference rate for cameras with tracks
```

- [ ] **Step 4: Run to verify pass**

Run: `uv run pytest tests/test_config.py -v`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/awas/config.py config.example.yaml tests/test_config.py
git commit -m "feat: add yaml config with validation"
```

---

### Task 4: Motion meter

**Files:**
- Create: `src/awas/motion.py`
- Test: `tests/test_motion.py`

**Interfaces:**
- Produces: `MotionMeter(saturation: float = 0.01, size: tuple[int, int] = (160, 120), pixel_delta: int = 25)` with `score(frame: np.ndarray | None) -> float` in `0..1`. First frame, `None` and empty frames score `0.0`.

- [ ] **Step 1: Write the failing tests**

`tests/test_motion.py`:
```python
import numpy as np

from awas.motion import MotionMeter


def frame_with_square(x):
    f = np.zeros((480, 640, 3), dtype=np.uint8)
    f[100:160, x : x + 60] = 255
    return f


def test_first_frame_scores_zero():
    assert MotionMeter().score(frame_with_square(100)) == 0.0


def test_identical_frames_score_zero():
    m = MotionMeter()
    m.score(frame_with_square(100))
    assert m.score(frame_with_square(100)) == 0.0


def test_moved_object_scores_positive_and_is_clamped():
    m = MotionMeter()
    m.score(frame_with_square(100))
    s = m.score(frame_with_square(300))
    assert 0.0 < s <= 1.0


def test_small_change_scores_below_saturation():
    m = MotionMeter(saturation=0.5)
    m.score(frame_with_square(100))
    assert 0.0 < m.score(frame_with_square(110)) < 1.0


def test_none_and_empty_frames_score_zero():
    m = MotionMeter()
    assert m.score(None) == 0.0
    assert m.score(np.zeros((0, 0, 3), dtype=np.uint8)) == 0.0


def test_grayscale_frame_is_accepted():
    m = MotionMeter()
    m.score(np.zeros((120, 160), dtype=np.uint8))
    assert m.score(np.full((120, 160), 255, dtype=np.uint8)) == 1.0
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_motion.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'awas.motion'`.

- [ ] **Step 3: Implement**

`src/awas/motion.py`:
```python
"""Cheap frame-difference motion score, used only as an attention hint."""

from __future__ import annotations

import cv2
import numpy as np


class MotionMeter:
    def __init__(
        self,
        saturation: float = 0.01,
        size: tuple[int, int] = (160, 120),
        pixel_delta: int = 25,
    ) -> None:
        self._saturation = saturation
        self._size = size
        self._delta = pixel_delta
        self._prev: np.ndarray | None = None

    def score(self, frame: np.ndarray | None) -> float:
        if frame is None or frame.size == 0:
            return 0.0
        small = cv2.resize(frame, self._size, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        prev, self._prev = self._prev, gray
        if prev is None:
            return 0.0
        changed = np.count_nonzero(cv2.absdiff(gray, prev) > self._delta)
        return min(1.0, changed / gray.size / self._saturation)
```

- [ ] **Step 4: Run to verify pass**

Run: `uv run pytest tests/test_motion.py -v`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/awas/motion.py tests/test_motion.py
git commit -m "feat: add frame-difference motion meter"
```

---

### Task 5: Detections and detector

**Files:**
- Create: `src/awas/detector.py`
- Test: `tests/test_detector.py`

**Interfaces:**
- Produces:
  - `Detections(xywh: ndarray (N,4) float32 center x/y + w/h in pixels, conf: ndarray (N,), cls: ndarray (N,))` frozen dataclass with `empty()`, `__len__`, `__getitem__(mask)` (boolean or index array, returns `Detections`), and `xyxy` property. This shape matches what ultralytics `BYTETracker.update` reads (`conf`, `cls`, `xywh`, boolean indexing).
  - `Detector` Protocol: `detect(frame: np.ndarray) -> Detections`.
  - `YoloDetector(model_path: str, imgsz: int, conf: float)`; imports `ultralytics` lazily in `__init__`.
  - `measure_budget_hz(detector, frame, runs=10, headroom=0.8, clock=time.perf_counter) -> float`.

- [ ] **Step 1: Write the failing tests**

`tests/test_detector.py`:
```python
import numpy as np
import pytest

from awas.detector import Detections, measure_budget_hz


def make(n):
    return Detections(
        xywh=np.array([[10, 10, 4, 6]] * n, dtype=np.float32),
        conf=np.linspace(0.1, 0.9, n, dtype=np.float32),
        cls=np.arange(n, dtype=np.float32),
    )


def test_empty_has_zero_length_and_right_shapes():
    d = Detections.empty()
    assert len(d) == 0
    assert d.xywh.shape == (0, 4)
    assert d.xyxy.shape == (0, 4)


def test_boolean_mask_indexing_returns_detections():
    d = make(3)
    sub = d[d.conf > 0.4]
    assert isinstance(sub, Detections)
    assert len(sub) == 2


def test_xyxy_converts_center_format():
    d = Detections(
        np.array([[10, 20, 4, 6]], dtype=np.float32),
        np.array([0.9], dtype=np.float32),
        np.array([2], dtype=np.float32),
    )
    assert d.xyxy.tolist() == [[8.0, 17.0, 12.0, 23.0]]


class ClockedDetector:
    def __init__(self, state, step):
        self.state, self.step, self.calls = state, step, 0

    def detect(self, frame):
        self.calls += 1
        self.state[0] += self.step
        return Detections.empty()


def test_budget_uses_headroom_over_measured_latency():
    state = [0.0]
    det = ClockedDetector(state, 0.05)
    hz = measure_budget_hz(det, np.zeros((4, 4, 3), np.uint8), runs=10, clock=lambda: state[0])
    assert hz == pytest.approx(0.8 / 0.05)
    assert det.calls == 11  # one warm-up + ten timed runs


def test_budget_never_divides_by_zero():
    state = [0.0]
    det = ClockedDetector(state, 0.0)
    hz = measure_budget_hz(det, np.zeros((4, 4, 3), np.uint8), runs=3, clock=lambda: state[0])
    assert hz > 0
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_detector.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'awas.detector'`.

- [ ] **Step 3: Implement**

`src/awas/detector.py`:
```python
"""Detection result type and the single shared YOLO detector."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class Detections:
    xywh: np.ndarray  # (N, 4) float32: center x, center y, width, height in pixels
    conf: np.ndarray  # (N,)
    cls: np.ndarray  # (N,)

    @staticmethod
    def empty() -> Detections:
        return Detections(
            np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32)
        )

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, mask) -> Detections:
        return Detections(self.xywh[mask], self.conf[mask], self.cls[mask])

    @property
    def xyxy(self) -> np.ndarray:
        cx, cy, w, h = self.xywh.T
        return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)


class Detector(Protocol):
    def detect(self, frame: np.ndarray) -> Detections: ...


class YoloDetector:
    """One shared model instance. Call from a single thread only."""

    def __init__(self, model_path: str, imgsz: int, conf: float) -> None:
        from ultralytics import YOLO  # lazy: heavy, optional `detect` extra

        self._model = YOLO(model_path, task="detect")
        self._imgsz = imgsz
        self._conf = conf

    def detect(self, frame: np.ndarray) -> Detections:
        result = self._model.predict(frame, imgsz=self._imgsz, conf=self._conf, verbose=False)[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return Detections.empty()
        return Detections(
            boxes.xywh.cpu().numpy().astype(np.float32),
            boxes.conf.cpu().numpy().astype(np.float32),
            boxes.cls.cpu().numpy().astype(np.float32),
        )


def measure_budget_hz(
    detector: Detector,
    frame: np.ndarray,
    runs: int = 10,
    headroom: float = 0.8,
    clock: Callable[[], float] = time.perf_counter,
) -> float:
    """Inference budget in Hz: `headroom / mean latency`, after one warm-up call."""
    detector.detect(frame)
    start = clock()
    for _ in range(runs):
        detector.detect(frame)
    latency = max((clock() - start) / runs, 1e-6)
    return headroom / latency
```

- [ ] **Step 4: Run to verify pass**

Run: `uv run pytest tests/test_detector.py -v`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/awas/detector.py tests/test_detector.py
git commit -m "feat: add detections type, yolo detector and budget probe"
```

---

### Task 6: Per-camera tracker

**Files:**
- Create: `src/awas/tracker.py`
- Test: `tests/test_tracker.py` (integration, needs `ultralytics`)

**Interfaces:**
- Consumes: `Detections` from Task 5.
- Produces:
  - `Track(track_id: int, cls: int, conf: float, xyxy: tuple[float, float, float, float])` frozen dataclass.
  - `CameraTracker(high=0.5, low=0.1, new=0.5, buffer=30, match=0.8)` with `update(dets: Detections, frame: np.ndarray) -> tuple[Track, ...]`. `buffer` counts inference updates of this camera, not wall-clock seconds. Imports `BYTETracker` lazily.

Note on the library: `ultralytics.trackers.byte_tracker.BYTETracker(args)` takes a namespace with `track_high_thresh`, `track_low_thresh`, `new_track_thresh`, `track_buffer`, `match_thresh`, `fuse_score`; `update(results, img)` needs `results.conf`, `.cls`, `.xywh` and boolean indexing; it returns an `(N, 8)` array `[x1, y1, x2, y2, track_id, score, cls, idx]`. The integration test is what proves this against the installed version.

- [ ] **Step 1: Install the detect extra**

```bash
uv sync --extra dev --extra detect
```
Expected: ultralytics and torch install (large download).

- [ ] **Step 2: Write the failing tests**

`tests/test_tracker.py`:
```python
import numpy as np
import pytest

pytest.importorskip("ultralytics")

from awas.detector import Detections  # noqa: E402
from awas.tracker import CameraTracker, Track  # noqa: E402

FRAME = np.zeros((480, 640, 3), np.uint8)


def one_box(cls=2, conf=0.9, x=100.0):
    return Detections(
        np.array([[x, 100, 40, 30]], np.float32),
        np.array([conf], np.float32),
        np.array([cls], np.float32),
    )


def test_same_object_keeps_one_id_across_updates():
    t = CameraTracker()
    ids = {t.update(one_box(x=100 + i), FRAME)[0].track_id for i in range(4)}
    assert len(ids) == 1


def test_track_carries_class_conf_and_box():
    track = CameraTracker().update(one_box(cls=2, conf=0.9), FRAME)[0]
    assert isinstance(track, Track)
    assert track.cls == 2
    assert track.conf == pytest.approx(0.9, abs=1e-3)
    assert len(track.xyxy) == 4


def test_no_detections_returns_empty_tuple():
    assert CameraTracker().update(Detections.empty(), FRAME) == ()


def test_low_confidence_box_does_not_start_a_track():
    assert CameraTracker().update(one_box(conf=0.3), FRAME) == ()


def test_object_that_disappears_stops_being_reported():
    t = CameraTracker()
    for i in range(3):
        t.update(one_box(x=100 + i), FRAME)
    assert t.update(Detections.empty(), FRAME) == ()
```

- [ ] **Step 3: Run to verify failure**

Run: `uv run pytest tests/test_tracker.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'awas.tracker'`.

- [ ] **Step 4: Implement**

`src/awas/tracker.py`:
```python
"""One ByteTrack instance per camera, using the tracker bundled with ultralytics."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from awas.detector import Detections


@dataclass(frozen=True)
class Track:
    track_id: int
    cls: int
    conf: float
    xyxy: tuple[float, float, float, float]


class CameraTracker:
    def __init__(
        self,
        high: float = 0.5,
        low: float = 0.1,
        new: float = 0.5,
        buffer: int = 30,
        match: float = 0.8,
    ) -> None:
        from ultralytics.trackers.byte_tracker import BYTETracker  # lazy: optional extra

        args = SimpleNamespace(
            track_high_thresh=high,
            track_low_thresh=low,
            new_track_thresh=new,
            track_buffer=buffer,
            match_thresh=match,
            fuse_score=True,
        )
        self._bt = BYTETracker(args)

    def update(self, dets: Detections, frame: np.ndarray) -> tuple[Track, ...]:
        rows = self._bt.update(dets, frame)
        return tuple(
            Track(int(r[4]), int(r[6]), float(r[5]), (float(r[0]), float(r[1]), float(r[2]), float(r[3])))
            for r in rows
        )
```

- [ ] **Step 5: Run to verify pass**

Run: `uv run pytest tests/test_tracker.py -v`
Expected: all pass. If `BYTETracker` rejects the arguments or the shim, read `ultralytics/trackers/byte_tracker.py` in the installed package and adjust the shim only; do not change the tests' expectations.

- [ ] **Step 6: Commit**

```bash
uv run ruff check . && git add src/awas/tracker.py tests/test_tracker.py
git commit -m "feat: add per-camera bytetrack wrapper"
```

---

### Task 7: Alerts

**Files:**
- Create: `src/awas/alerts.py`
- Test: `tests/test_alerts.py`

**Interfaces:**
- Consumes: `Track` from Task 6.
- Produces:
  - `AlertGate(drone_class: int, confirm_hits: int = 3)` with `update(cam_id: str, tracks: Iterable[Track]) -> tuple[Track, ...]` returning drone tracks that just reached `confirm_hits` consecutive updates and were never alerted before. A missing ID resets only its hit counter; the "already alerted" memory is kept so a flicker never re-alerts.
  - `format_alert(cam_id: str, class_name: str, track_id: int, conf: float, when: datetime | None = None) -> str`
  - `Notifier` Protocol: `submit(text: str, photo_jpeg: bytes | None) -> None`, `close() -> None`.
  - `NullNotifier`, `TelegramNotifier(token, chat_id, post=requests.post, maxsize=20)`, `notifier_from_env(env=os.environ) -> Notifier`.

- [ ] **Step 1: Write the failing tests**

`tests/test_alerts.py`:
```python
import logging
import threading
import time
from datetime import datetime, timezone

from awas.alerts import (
    AlertGate,
    NullNotifier,
    TelegramNotifier,
    format_alert,
    notifier_from_env,
)
from awas.tracker import Track

DRONE = 2


def t(track_id=1, cls=DRONE, conf=0.9):
    return Track(track_id, cls, conf, (0.0, 0.0, 10.0, 10.0))


def test_no_alert_before_three_consecutive_hits():
    g = AlertGate(DRONE, 3)
    assert g.update("c", [t()]) == ()
    assert g.update("c", [t()]) == ()


def test_alert_on_third_hit_then_only_once():
    g = AlertGate(DRONE, 3)
    g.update("c", [t()])
    g.update("c", [t()])
    assert [x.track_id for x in g.update("c", [t()])] == [1]
    assert g.update("c", [t()]) == ()


def test_non_drone_classes_never_alert():
    g = AlertGate(DRONE, 1)
    assert g.update("c", [t(cls=1)]) == ()


def test_miss_resets_the_hit_count():
    g = AlertGate(DRONE, 3)
    g.update("c", [t()])
    g.update("c", [t()])
    g.update("c", [])
    g.update("c", [t()])
    assert g.update("c", [t()]) == ()
    assert len(g.update("c", [t()])) == 1


def test_flicker_after_alert_does_not_alert_again():
    g = AlertGate(DRONE, 2)
    g.update("c", [t()])
    assert len(g.update("c", [t()])) == 1
    g.update("c", [])
    g.update("c", [t()])
    assert g.update("c", [t()]) == ()


def test_cameras_are_independent():
    g = AlertGate(DRONE, 2)
    g.update("a", [t()])
    g.update("b", [t()])
    assert len(g.update("a", [t()])) == 1
    assert len(g.update("b", [t()])) == 1


def test_one_cameras_miss_does_not_reset_another():
    g = AlertGate(DRONE, 2)
    g.update("a", [t()])
    g.update("b", [])
    assert len(g.update("a", [t()])) == 1


def test_format_alert_contains_the_facts():
    when = datetime(2026, 12, 20, 8, 30, 0, tzinfo=timezone.utc)
    text = format_alert("cam1", "Drone", 7, 0.834, when)
    assert "cam1" in text and "#7" in text and "0.83" in text
    assert "2026-12-20 08:30:00 UTC" in text


class Resp:
    ok = True
    status_code = 200


def make(post):
    return TelegramNotifier("TOKEN123", "42", post=post)


def test_photo_alert_uses_send_photo_with_caption():
    calls, done = [], threading.Event()

    def post(url, **kw):
        calls.append((url, kw))
        done.set()
        return Resp()

    n = make(post)
    n.submit("hello", b"jpg")
    assert done.wait(2)
    n.close()
    url, kw = calls[0]
    assert url.endswith("/sendPhoto")
    assert kw["data"] == {"chat_id": "42", "caption": "hello"}
    assert kw["files"]["photo"][1] == b"jpg"


def test_text_only_alert_uses_send_message():
    calls, done = [], threading.Event()

    def post(url, **kw):
        calls.append((url, kw))
        done.set()
        return Resp()

    n = make(post)
    n.submit("hello", None)
    assert done.wait(2)
    n.close()
    assert calls[0][0].endswith("/sendMessage")
    assert calls[0][1]["data"]["text"] == "hello"


def test_submit_does_not_block_on_a_slow_network():
    release, calls = threading.Event(), []

    def post(url, **kw):
        release.wait(2)
        calls.append(url)
        return Resp()

    n = make(post)
    start = time.monotonic()
    n.submit("a", None)
    assert time.monotonic() - start < 0.2
    release.set()
    n.close()
    assert len(calls) == 1


def test_failed_send_keeps_worker_alive_and_never_logs_the_token(caplog):
    attempts = []

    def post(url, **kw):
        attempts.append(url)
        if len(attempts) == 1:
            raise RuntimeError(f"connection failed for {url}")
        return Resp()

    n = make(post)
    with caplog.at_level(logging.WARNING):
        n.submit("a", None)
        n.submit("b", None)
        n.close()
    assert len(attempts) == 2
    assert "TOKEN123" not in caplog.text


def test_http_error_status_is_logged_without_token(caplog):
    class Bad:
        ok = False
        status_code = 401

    n = make(lambda url, **kw: Bad())
    with caplog.at_level(logging.WARNING):
        n.submit("a", None)
        n.close()
    assert "401" in caplog.text
    assert "TOKEN123" not in caplog.text


def test_full_queue_drops_instead_of_blocking():
    release = threading.Event()

    def post(url, **kw):
        release.wait(2)
        return Resp()

    n = TelegramNotifier("T", "1", post=post, maxsize=1)
    for _ in range(5):
        n.submit("x", None)  # must never raise or block
    release.set()
    n.close()


def test_notifier_from_env_without_credentials_is_null():
    assert isinstance(notifier_from_env({}), NullNotifier)
    assert isinstance(notifier_from_env({"TELEGRAM_BOT_TOKEN": "x"}), NullNotifier)


def test_notifier_from_env_with_credentials_is_telegram():
    n = notifier_from_env({"TELEGRAM_BOT_TOKEN": "x", "TELEGRAM_CHAT_ID": "1"})
    assert isinstance(n, TelegramNotifier)
    n.close()
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_alerts.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'awas.alerts'`.

- [ ] **Step 3: Implement**

`src/awas/alerts.py`:
```python
"""Alert policy (3 consecutive hits, once per track) and the Telegram worker."""

from __future__ import annotations

import logging
import os
import queue
import threading
from collections.abc import Callable, Iterable, Mapping
from datetime import datetime, timezone
from typing import Protocol

import requests

from awas.tracker import Track

log = logging.getLogger(__name__)


class AlertGate:
    def __init__(self, drone_class: int, confirm_hits: int = 3) -> None:
        self._drone_class = drone_class
        self._need = confirm_hits
        self._hits: dict[tuple[str, int], int] = {}
        self._sent: set[tuple[str, int]] = set()  # kept forever: IDs are never reused

    def update(self, cam_id: str, tracks: Iterable[Track]) -> tuple[Track, ...]:
        drones = [t for t in tracks if t.cls == self._drone_class]
        live = {(cam_id, t.track_id) for t in drones}
        self._hits = {k: v for k, v in self._hits.items() if k[0] != cam_id or k in live}
        fresh = []
        for t in drones:
            key = (cam_id, t.track_id)
            self._hits = {**self._hits, key: self._hits.get(key, 0) + 1}
            if self._hits[key] >= self._need and key not in self._sent:
                self._sent = self._sent | {key}
                fresh.append(t)
        return tuple(fresh)


def format_alert(
    cam_id: str, class_name: str, track_id: int, conf: float, when: datetime | None = None
) -> str:
    when = when or datetime.now(timezone.utc)
    return (
        "DRONE ALERT\n"
        f"Camera: {cam_id}\n"
        f"Class: {class_name}\n"
        f"Track: #{track_id}\n"
        f"Confidence: {conf:.2f}\n"
        f"Time: {when:%Y-%m-%d %H:%M:%S} UTC"
    )


class Notifier(Protocol):
    def submit(self, text: str, photo_jpeg: bytes | None) -> None: ...

    def close(self) -> None: ...


class NullNotifier:
    def submit(self, text: str, photo_jpeg: bytes | None) -> None:
        log.info("alert (telegram not configured): %s", text.replace("\n", " | "))

    def close(self) -> None:
        pass


class TelegramNotifier:
    def __init__(
        self,
        token: str,
        chat_id: str,
        post: Callable = requests.post,
        maxsize: int = 20,
    ) -> None:
        self._base = f"https://api.telegram.org/bot{token}"
        self._chat_id = chat_id
        self._post = post
        self._queue: queue.Queue = queue.Queue(maxsize=maxsize)
        self._thread = threading.Thread(target=self._run, name="telegram", daemon=True)
        self._thread.start()

    def submit(self, text: str, photo_jpeg: bytes | None) -> None:
        try:
            self._queue.put_nowait((text, photo_jpeg))
        except queue.Full:
            log.warning("alert queue full, dropping alert")

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join(timeout=5)

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            try:
                self._send(*item)
            except Exception as exc:  # never log exc text: requests puts the URL (token) in it
                log.warning("telegram send failed: %s", type(exc).__name__)

    def _send(self, text: str, photo: bytes | None) -> None:
        if photo is not None:
            resp = self._post(
                f"{self._base}/sendPhoto",
                data={"chat_id": self._chat_id, "caption": text},
                files={"photo": ("drone.jpg", photo, "image/jpeg")},
                timeout=10,
            )
        else:
            resp = self._post(
                f"{self._base}/sendMessage",
                data={"chat_id": self._chat_id, "text": text},
                timeout=10,
            )
        if not resp.ok:
            log.warning("telegram returned HTTP %s", resp.status_code)


def notifier_from_env(env: Mapping[str, str] = os.environ) -> Notifier:
    token, chat_id = env.get("TELEGRAM_BOT_TOKEN"), env.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        log.warning("TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set; alerts are only logged")
        return NullNotifier()
    return TelegramNotifier(token, chat_id)
```

- [ ] **Step 4: Run to verify pass**

Run: `uv run pytest tests/test_alerts.py -v`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
uv run ruff check . && git add src/awas/alerts.py tests/test_alerts.py
git commit -m "feat: add alert gate and telegram worker"
```

---

### Task 8: Event store

**Files:**
- Create: `src/awas/store.py`
- Test: `tests/test_store.py`

**Interfaces:**
- Produces: `EventStore(path: str | Path)` (`":memory:"` allowed) with `add(cam_id: str, track_id: int, class_name: str, conf: float, when: datetime | None = None) -> None`, `recent(limit: int = 50) -> list[dict]` (newest first; keys `id, ts, camera, track_id, class_name, conf`), `close() -> None`. Thread-safe. `limit` is clamped to `1..500`.

- [ ] **Step 1: Write the failing tests**

`tests/test_store.py`:
```python
import threading
from datetime import datetime, timezone

from awas.store import EventStore


def test_add_and_read_back_newest_first():
    s = EventStore(":memory:")
    s.add("cam1", 1, "Drone", 0.91, datetime(2026, 1, 1, tzinfo=timezone.utc))
    s.add("cam2", 2, "Drone", 0.55, datetime(2026, 1, 2, tzinfo=timezone.utc))
    rows = s.recent()
    assert [r["camera"] for r in rows] == ["cam2", "cam1"]
    assert rows[1]["ts"] == "2026-01-01T00:00:00+00:00"
    assert rows[0]["conf"] == 0.55


def test_limit_is_clamped():
    s = EventStore(":memory:")
    for i in range(3):
        s.add("c", i, "Drone", 0.5)
    assert len(s.recent(limit=2)) == 2
    assert len(s.recent(limit=0)) == 1
    assert len(s.recent(limit=10_000)) == 3


def test_hostile_text_is_stored_not_executed():
    s = EventStore(":memory:")
    s.add("c'); DROP TABLE events;--", 1, "Drone", 0.5)
    assert s.recent()[0]["camera"] == "c'); DROP TABLE events;--"


def test_file_store_is_created_and_persists(tmp_path):
    path = tmp_path / "sub" / "awas.db"
    s = EventStore(path)
    s.add("c", 1, "Drone", 0.5)
    s.close()
    assert len(EventStore(path).recent()) == 1


def test_concurrent_writers_do_not_lose_rows():
    s = EventStore(":memory:")

    def work():
        for i in range(25):
            s.add("c", i, "Drone", 0.5)

    threads = [threading.Thread(target=work) for _ in range(4)]
    [th.start() for th in threads]
    [th.join() for th in threads]
    assert len(s.recent(limit=500)) == 100
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_store.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'awas.store'`.

- [ ] **Step 3: Implement**

`src/awas/store.py`:
```python
"""SQLite log of confirmed drone alerts."""

from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    camera TEXT NOT NULL,
    track_id INTEGER NOT NULL,
    class_name TEXT NOT NULL,
    conf REAL NOT NULL
)
"""


class EventStore:
    def __init__(self, path: str | Path) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            self._db.execute(_SCHEMA)
            self._db.commit()

    def add(
        self,
        cam_id: str,
        track_id: int,
        class_name: str,
        conf: float,
        when: datetime | None = None,
    ) -> None:
        ts = (when or datetime.now(timezone.utc)).isoformat(timespec="seconds")
        with self._lock:
            self._db.execute(
                "INSERT INTO events (ts, camera, track_id, class_name, conf) VALUES (?,?,?,?,?)",
                (ts, cam_id, track_id, class_name, conf),
            )
            self._db.commit()

    def recent(self, limit: int = 50) -> list[dict]:
        limit = max(1, min(int(limit), 500))
        with self._lock:
            rows = self._db.execute(
                "SELECT id, ts, camera, track_id, class_name, conf "
                "FROM events ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        keys = ("id", "ts", "camera", "track_id", "class_name", "conf")
        return [dict(zip(keys, r)) for r in rows]

    def close(self) -> None:
        with self._lock:
            self._db.close()
```

- [ ] **Step 4: Run to verify pass**

Run: `uv run pytest tests/test_store.py -v`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/awas/store.py tests/test_store.py
git commit -m "feat: add sqlite event store"
```

---

### Task 9: Camera capture

**Files:**
- Create: `src/awas/capture.py`, `tests/__init__.py` already exists, `tests/fakes.py`
- Test: `tests/test_capture.py`

**Interfaces:**
- Consumes: `MotionMeter` from Task 4.
- Produces:
  - `Grab(frame: np.ndarray, ts: float, motion: float)` frozen dataclass.
  - `open_capture(source: int | str)` returns a `cv2.VideoCapture` with buffer size 1.
  - `CameraSource(cam_id, source, motion: MotionMeter, open_fn=open_capture, clock=time.monotonic, retry_s=2.0, stale_s=5.0)` with `start()`, `stop()` (restartable), `peek() -> Grab | None` (non-consuming; `None` when no frame, stream down, or frame older than `stale_s`), `reset_motion()`. `motion` in a `Grab` is the **peak** since the last `reset_motion()`.
  - Test helpers in `tests/fakes.py`: `wait_for(cond, timeout=2.0) -> bool`, `FakeCap`, `ScriptedMotion`.
- The source URL may contain credentials: never log it, never log exception text.

- [ ] **Step 1: Write the test helpers**

`tests/fakes.py`:
```python
"""Small fakes shared by capture tests."""

from __future__ import annotations

import time


def wait_for(cond, timeout: float = 2.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.005)
    return False


class FakeCap:
    """cv2.VideoCapture stand-in. Yields `frames`, then fails (or repeats the last one)."""

    def __init__(self, frames, opened: bool = True, loop_last: bool = False) -> None:
        self._frames = list(frames)
        self._last = None
        self._opened = opened
        self._loop_last = loop_last
        self.released = False

    def isOpened(self) -> bool:
        return self._opened

    def read(self):
        if self._frames:
            self._last = self._frames.pop(0)
            return True, self._last
        if self._loop_last and self._last is not None:
            time.sleep(0.005)
            return True, self._last
        return False, None

    def release(self) -> None:
        self.released = True


class ScriptedMotion:
    """MotionMeter stand-in returning scripted scores, then 0.0."""

    def __init__(self, values) -> None:
        self._values = list(values)

    def score(self, frame) -> float:
        return self._values.pop(0) if self._values else 0.0
```

- [ ] **Step 2: Write the failing tests**

`tests/test_capture.py`:
```python
import logging
import threading
import time

import numpy as np

from awas.capture import CameraSource
from tests.fakes import FakeCap, ScriptedMotion, wait_for

URL = "rtsp://user:secret@host/stream"


def img(v):
    return np.full((4, 4, 3), v, np.uint8)


def make(open_fn, motion=None, **kw):
    src = CameraSource("c", URL, motion or ScriptedMotion([]), open_fn=open_fn, retry_s=0.01, **kw)
    src.start()
    return src


def test_publishes_latest_frame_and_motion_peak():
    src = make(
        lambda s: FakeCap([img(1), img(2), img(3)], loop_last=True),
        ScriptedMotion([0.2, 0.7, 0.1]),
    )
    try:
        assert wait_for(lambda: (g := src.peek()) is not None and g.frame[0, 0, 0] == 3)
        assert src.peek().motion == 0.7
        src.reset_motion()
        assert wait_for(lambda: src.peek().motion == 0.0)
    finally:
        src.stop()


def test_reconnects_after_read_failure():
    caps = [FakeCap([img(1)]), FakeCap([img(2)], loop_last=True)]
    opened = []

    def open_fn(source):
        opened.append(source)
        return caps[min(len(opened) - 1, 1)]

    src = make(open_fn)
    try:
        assert wait_for(lambda: (g := src.peek()) is not None and g.frame[0, 0, 0] == 2)
        assert len(opened) >= 2
    finally:
        src.stop()


def test_retries_when_the_camera_does_not_open():
    caps = [FakeCap([], opened=False), FakeCap([img(5)], loop_last=True)]
    count = []

    def open_fn(source):
        count.append(1)
        return caps[min(len(count) - 1, 1)]

    src = make(open_fn)
    try:
        assert wait_for(lambda: src.peek() is not None)
    finally:
        src.stop()


def test_camera_that_never_opens_is_offline_not_an_error():
    src = make(lambda s: FakeCap([], opened=False))
    try:
        time.sleep(0.1)
        assert src.peek() is None
    finally:
        src.stop()


class BlockingCap:
    def __init__(self, frame, gate):
        self._frame, self._gate, self._sent = frame, gate, False

    def isOpened(self):
        return True

    def read(self):
        if not self._sent:
            self._sent = True
            return True, self._frame
        self._gate.wait(5)
        return False, None

    def release(self):
        pass


def test_stalled_stream_goes_stale():
    gate, now = threading.Event(), [0.0]
    src = CameraSource(
        "c", 0, ScriptedMotion([]), open_fn=lambda s: BlockingCap(img(1), gate),
        clock=lambda: now[0], stale_s=5.0,
    )
    src.start()
    try:
        assert wait_for(lambda: src.peek() is not None)
        now[0] = 100.0
        assert src.peek() is None
    finally:
        gate.set()
        src.stop()


def test_source_url_and_exception_text_are_never_logged(caplog):
    def open_fn(source):
        raise RuntimeError(f"cannot open {source}")

    with caplog.at_level(logging.INFO):
        src = make(open_fn)
        time.sleep(0.1)
        src.stop()
    assert "secret" not in caplog.text
    assert "rtsp" not in caplog.text


def test_source_can_be_restarted_after_stop():
    src = make(lambda s: FakeCap([img(1)], loop_last=True))
    assert wait_for(lambda: src.peek() is not None)
    src.stop()
    src.start()
    try:
        assert wait_for(lambda: src.peek() is not None)
    finally:
        src.stop()
```

- [ ] **Step 3: Run to verify failure**

Run: `uv run pytest tests/test_capture.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'awas.capture'`.

- [ ] **Step 4: Implement**

`src/awas/capture.py`:
```python
"""Per-camera capture thread: keeps only the latest frame plus a motion peak."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

from awas.motion import MotionMeter

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Grab:
    frame: np.ndarray
    ts: float
    motion: float  # peak since the last reset_motion()


def open_capture(source: int | str):
    cap = cv2.VideoCapture(source)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


class CameraSource:
    def __init__(
        self,
        cam_id: str,
        source: int | str,
        motion: MotionMeter,
        open_fn: Callable = open_capture,
        clock: Callable[[], float] = time.monotonic,
        retry_s: float = 2.0,
        stale_s: float = 5.0,
    ) -> None:
        self.cam_id = cam_id
        self._source = source
        self._motion = motion
        self._open = open_fn
        self._clock = clock
        self._retry_s = retry_s
        self._stale_s = stale_s
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._ts = 0.0
        self._peak = 0.0
        self._down = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run, args=(self._stop,), name=f"capture-{self.cam_id}", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None

    def peek(self) -> Grab | None:
        with self._lock:
            if self._frame is None or self._clock() - self._ts > self._stale_s:
                return None
            return Grab(self._frame, self._ts, self._peak)

    def reset_motion(self) -> None:
        with self._lock:
            self._peak = 0.0

    def _go_offline(self, reason: str) -> None:
        with self._lock:
            self._frame = None
            self._peak = 0.0
        if not self._down:
            log.warning("camera %s offline: %s", self.cam_id, reason)
            self._down = True

    def _try_open(self):
        try:
            cap = self._open(self._source)
        except Exception as exc:  # exception text may contain the source URL (credentials)
            self._go_offline(f"open failed ({type(exc).__name__})")
            return None
        if cap is None or not cap.isOpened():
            self._go_offline("cannot open")
            return None
        if self._down:
            log.info("camera %s back online", self.cam_id)
            self._down = False
        return cap

    def _run(self, stop: threading.Event) -> None:
        cap = None
        while not stop.is_set():
            if cap is None:
                cap = self._try_open()
                if cap is None:
                    stop.wait(self._retry_s)
                    continue
            try:
                ok, frame = cap.read()
            except Exception:
                ok, frame = False, None
            if not ok or frame is None:
                cap.release()
                cap = None
                self._go_offline("read failed")
                stop.wait(self._retry_s)
                continue
            motion = self._motion.score(frame)
            with self._lock:
                self._frame = frame
                self._ts = self._clock()
                self._peak = max(self._peak, motion)
        if cap is not None:
            cap.release()
```

- [ ] **Step 5: Run to verify pass**

Run: `uv run pytest tests/test_capture.py -v`
Expected: all pass. Run it three times to check for flakiness: `for i in 1 2 3; do uv run pytest tests/test_capture.py -q || break; done`.

- [ ] **Step 6: Commit**

```bash
uv run ruff check . && git add src/awas/capture.py tests/fakes.py tests/test_capture.py
git commit -m "feat: add threaded camera capture with reconnect"
```

---

### Task 10: Render helpers and engine

**Files:**
- Create: `src/awas/render.py`, `src/awas/core.py`, `tests/engine_fakes.py`
- Test: `tests/test_render.py`, `tests/test_core.py`

**Interfaces:**
- Consumes: everything from Tasks 2-9 (`pick`/`CameraState`, `Config`, `Detector`/`Detections`, `Track`, `AlertGate`/`format_alert`/`Notifier`, `EventStore`, `Grab`).
- Produces:
  - `draw_tracks(frame, tracks, classes: dict[int, str]) -> np.ndarray` (copy), `to_jpeg(frame, quality=70, max_width=640) -> bytes`.
  - `Engine(cfg, sources: Mapping[str, CameraSource-like], detector, trackers: Mapping[str, tracker-like], notifier, store, budget_hz: float, clock=time.monotonic)` with:
    `step(now: float | None = None) -> str | None` (one scheduler tick, returns the picked camera id), `start()`, `stop()`, `close()`, `running` property, `snapshot() -> dict`, `recent_events(limit) -> list[dict]`, `has_camera(cam_id) -> bool`, `render_jpeg(cam_id) -> bytes | None`.
  - `snapshot()` shape: `{"running": bool, "budget_hz": float, "focus": str | None, "cameras": [{"id", "online", "age" (float | None), "hz", "inferences", "errors", "drone", "focused", "tracks": [{"id", "class", "conf"}]}]}`; JSON-serializable.
  - Source objects need: `peek() -> Grab | None`, `reset_motion()`, `start()`, `stop()`. Tracker objects need `update(dets, frame) -> tuple[Track, ...]`.

- [ ] **Step 1: Write the failing render tests**

`tests/test_render.py`:
```python
import cv2
import numpy as np

from awas.render import draw_tracks, to_jpeg
from awas.tracker import Track

CLASSES = {2: "Drone"}


def track(cls=2):
    return Track(1, cls, 0.9, (10.0, 10.0, 50.0, 40.0))


def test_draw_returns_a_copy_and_marks_the_box():
    frame = np.zeros((100, 100, 3), np.uint8)
    out = draw_tracks(frame, [track()], CLASSES)
    assert frame.sum() == 0
    assert out.sum() > 0


def test_draw_with_no_tracks_is_identical():
    frame = np.full((50, 50, 3), 7, np.uint8)
    assert (draw_tracks(frame, [], CLASSES) == frame).all()


def test_unknown_class_does_not_crash():
    draw_tracks(np.zeros((100, 100, 3), np.uint8), [track(cls=9)], CLASSES)


def test_to_jpeg_returns_jpeg_bytes():
    assert to_jpeg(np.zeros((100, 100, 3), np.uint8)).startswith(b"\xff\xd8")


def test_to_jpeg_downsizes_wide_frames():
    data = to_jpeg(np.zeros((960, 1280, 3), np.uint8), max_width=640)
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[1] == 640
    assert img.shape[0] == 480
```

- [ ] **Step 2: Run to verify failure, then implement render**

Run: `uv run pytest tests/test_render.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'awas.render'`.

`src/awas/render.py`:
```python
"""Draw tracks on a frame and encode it as JPEG."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import cv2
import numpy as np

from awas.tracker import Track

_PALETTE = [(255, 160, 0), (0, 200, 120), (0, 176, 255), (200, 120, 255)]  # BGR


def draw_tracks(
    frame: np.ndarray, tracks: Iterable[Track], classes: Mapping[int, str]
) -> np.ndarray:
    out = frame.copy()
    for t in tracks:
        x1, y1, x2, y2 = (int(v) for v in t.xyxy)
        color = _PALETTE[t.cls % len(_PALETTE)]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"#{t.track_id} {classes.get(t.cls, t.cls)} {t.conf:.2f}"
        cv2.putText(
            out, label, (x1, max(12, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA
        )
    return out


def to_jpeg(frame: np.ndarray, quality: int = 70, max_width: int = 640) -> bytes:
    h, w = frame.shape[:2]
    if w > max_width:
        frame = cv2.resize(frame, (max_width, int(h * max_width / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("jpeg encoding failed")
    return buf.tobytes()
```
Run: `uv run pytest tests/test_render.py -v`. Expected: all pass.

- [ ] **Step 3: Write the engine fakes**

`tests/engine_fakes.py`:
```python
"""Fakes for engine and simulation tests. Camera value v has frame pixels == v."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from awas.capture import Grab
from awas.config import parse_config
from awas.core import Engine
from awas.detector import Detections
from awas.store import EventStore
from awas.tracker import Track


class FakeSource:
    def __init__(self, value, motion=0.0, online=True):
        self.frame = np.full((8, 8, 3), value, dtype=np.uint8)
        self.motion = motion
        self.online = online

    def peek(self):
        return Grab(self.frame, 0.0, self.motion) if self.online else None

    def reset_motion(self):
        pass

    def start(self):
        pass

    def stop(self):
        pass


class FakeDetector:
    def __init__(self, drone_values=(), raise_values=()):
        self.drone_values = set(drone_values)
        self.raise_values = set(raise_values)

    def detect(self, frame):
        value = int(frame[0, 0, 0])
        if value in self.raise_values:
            raise RuntimeError("boom")
        if value in self.drone_values:
            return Detections(
                np.array([[4, 4, 2, 2]], np.float32),
                np.array([0.9], np.float32),
                np.array([2], np.float32),
            )
        return Detections.empty()


class FakeTracker:
    def update(self, dets, frame):
        return tuple(
            Track(1, int(c), float(p), (0.0, 0.0, 1.0, 1.0)) for p, c in zip(dets.conf, dets.cls)
        )


class RecordingNotifier:
    def __init__(self):
        self.sent = []
        self.closed = False

    def submit(self, text, photo_jpeg):
        self.sent.append((text, photo_jpeg))

    def close(self):
        self.closed = True


@dataclass
class Rig:
    engine: Engine
    sources: dict
    notifier: object
    store: EventStore


def make_rig(
    values=(0, 1, 2),
    drone_values=(),
    motions=None,
    online=None,
    raise_values=(),
    budget_hz=10.0,
    confirm_hits=3,
    clock=None,
    notifier=None,
):
    cfg = parse_config(
        {"cameras": [{"id": f"cam{v}", "source": v} for v in values], "confirm_hits": confirm_hits}
    )
    sources = {
        f"cam{v}": FakeSource(v, (motions or {}).get(v, 0.0), (online or {}).get(v, True))
        for v in values
    }
    trackers = {f"cam{v}": FakeTracker() for v in values}
    notifier = notifier or RecordingNotifier()
    store = EventStore(":memory:")
    engine = Engine(
        cfg, sources, FakeDetector(drone_values, raise_values), trackers, notifier, store,
        budget_hz, clock=clock or time.monotonic,
    )
    return Rig(engine, sources, notifier, store)
```

- [ ] **Step 4: Write the failing engine tests**

`tests/test_core.py`:
```python
import json
from collections import Counter

from tests.engine_fakes import RecordingNotifier, make_rig
from tests.fakes import wait_for

CAMS = ("cam0", "cam1", "cam2")


def run_sim(engine, seconds=60, hz=10):
    period = 1.0 / hz
    return [(i * period, engine.step(i * period)) for i in range(int(seconds * hz))]


def counts(picks):
    return Counter(p for _, p in picks if p)


def max_gap(picks, cam):
    times = [t for t, p in picks if p == cam]
    return max(b - a for a, b in zip(times, times[1:]))


def test_drone_camera_gets_at_least_twice_the_rate_and_nobody_starves():
    picks = run_sim(make_rig(drone_values={1}).engine)
    c = counts(picks)
    assert c["cam1"] >= 2 * c["cam0"]
    assert c["cam1"] >= 2 * c["cam2"]
    for cam in CAMS:
        assert max_gap(picks, cam) <= 5.0 + 0.5


def test_motion_camera_beats_quiet_cameras_without_starving_them():
    picks = run_sim(make_rig(motions={1: 0.8}).engine)
    c = counts(picks)
    assert c["cam1"] >= 2 * c["cam0"]
    for cam in CAMS:
        assert max_gap(picks, cam) <= 5.5


def test_all_idle_cameras_rotate_evenly():
    picks = run_sim(make_rig().engine, seconds=10)
    for cam in CAMS:
        assert max_gap(picks, cam) <= 0.5


def test_single_camera_is_picked_every_tick():
    picks = run_sim(make_rig(values=(0,)).engine, seconds=5)
    assert {p for _, p in picks} == {"cam0"}


def test_offline_camera_is_skipped_and_others_continue():
    rig = make_rig(online={1: False})
    picks = run_sim(rig.engine, seconds=10)
    assert "cam1" not in {p for _, p in picks}
    assert {"cam0", "cam2"} <= {p for _, p in picks}
    assert rig.engine.snapshot()["cameras"][1]["online"] is False


def test_all_cameras_offline_returns_none():
    rig = make_rig(values=(0, 1), online={0: False, 1: False})
    assert rig.engine.step(0.0) is None


def test_camera_that_comes_back_is_picked_again():
    rig = make_rig(online={1: False})
    run_sim(rig.engine, seconds=2)
    rig.sources["cam1"].online = True
    assert "cam1" in {rig.engine.step(2.0 + i * 0.1) for i in range(5)}


def test_detector_failure_is_contained_and_does_not_starve_others():
    rig = make_rig(raise_values={1})
    picks = run_sim(rig.engine)
    assert {"cam0", "cam2"} <= {p for _, p in picks}
    assert rig.engine.snapshot()["cameras"][1]["errors"] >= 1
    for cam in CAMS:
        assert max_gap(picks, cam) <= 5.5


def test_confirmed_drone_raises_one_alert_with_photo_and_event():
    rig = make_rig(values=(0,), drone_values={0})
    for i in range(6):
        rig.engine.step(i * 0.1)
    assert len(rig.notifier.sent) == 1
    text, photo = rig.notifier.sent[0]
    assert "cam0" in text and "Drone" in text
    assert photo.startswith(b"\xff\xd8")
    events = rig.store.recent()
    assert len(events) == 1 and events[0]["class_name"] == "Drone"


def test_no_alert_before_confirmation():
    rig = make_rig(values=(0,), drone_values={0}, confirm_hits=3)
    rig.engine.step(0.0)
    rig.engine.step(0.1)
    assert rig.notifier.sent == []


class ExplodingNotifier(RecordingNotifier):
    def submit(self, text, photo_jpeg):
        raise RuntimeError("telegram down")


def test_notifier_failure_does_not_break_the_step():
    rig = make_rig(values=(0,), drone_values={0}, confirm_hits=1, notifier=ExplodingNotifier())
    assert rig.engine.step(0.0) == "cam0"
    assert len(rig.store.recent()) == 1


def test_snapshot_is_json_serializable_and_reports_focus():
    now = [0.0]
    rig = make_rig(drone_values={1}, clock=lambda: now[0])
    before = rig.engine.snapshot()
    assert before["focus"] is None
    assert all(c["age"] is None and c["inferences"] == 0 for c in before["cameras"])
    for i in range(5):
        now[0] = i * 0.1
        rig.engine.step()
    snap = rig.engine.snapshot()
    json.dumps(snap)
    assert snap["focus"] in CAMS
    assert snap["budget_hz"] == 10.0
    assert sum(c["inferences"] for c in snap["cameras"]) == 5


def test_snapshot_lists_drone_tracks_with_class_names():
    rig = make_rig(values=(0,), drone_values={0})
    rig.engine.step(0.0)
    cam = rig.engine.snapshot()["cameras"][0]
    assert cam["drone"] is True
    assert cam["tracks"][0]["class"] == "Drone"


def test_render_jpeg_and_has_camera():
    rig = make_rig(values=(0, 1), online={1: False})
    assert rig.engine.has_camera("cam0") and not rig.engine.has_camera("nope")
    assert rig.engine.render_jpeg("cam0").startswith(b"\xff\xd8")
    assert rig.engine.render_jpeg("cam1") is None


def test_background_loop_runs_and_can_restart():
    rig = make_rig(values=(0,), budget_hz=200.0)
    rig.engine.start()
    try:
        assert wait_for(lambda: rig.engine.snapshot()["cameras"][0]["inferences"] > 0)
        assert rig.engine.running
    finally:
        rig.engine.stop()
    assert not rig.engine.running
    rig.engine.start()
    try:
        assert rig.engine.running
    finally:
        rig.engine.close()
    assert rig.notifier.closed
```

- [ ] **Step 5: Run to verify failure**

Run: `uv run pytest tests/test_core.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'awas.core'`.

- [ ] **Step 6: Implement the engine**

`src/awas/core.py`:
```python
"""Engine: wires sources, scheduler, detector, trackers, alerts and the event store."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace

import numpy as np

from awas.alerts import AlertGate, Notifier, format_alert
from awas.capture import Grab
from awas.config import Config
from awas.detector import Detector
from awas.render import draw_tracks, to_jpeg
from awas.scheduler import CameraState, pick
from awas.store import EventStore
from awas.tracker import Track

log = logging.getLogger(__name__)
HZ_WINDOW_S = 5.0


@dataclass(frozen=True)
class CamRuntime:
    last_infer: float | None = None
    drone_track: bool = False
    other_track: bool = False
    drone_conf: float = 0.0
    tracks: tuple[Track, ...] = ()
    infer_count: int = 0
    errors: int = 0


class Engine:
    def __init__(
        self,
        cfg: Config,
        sources: Mapping,
        detector: Detector,
        trackers: Mapping,
        notifier: Notifier,
        store: EventStore,
        budget_hz: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._cfg = cfg
        self._sources = sources
        self._detector = detector
        self._trackers = trackers
        self._notifier = notifier
        self._store = store
        self._budget_hz = budget_hz
        self._clock = clock
        self._gate = AlertGate(cfg.drone_class, cfg.confirm_hits)
        self._rt = {cam_id: CamRuntime() for cam_id in sources}
        self._times = {cam_id: deque(maxlen=64) for cam_id in sources}
        self._focus: str | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # -- scheduling -------------------------------------------------------

    def step(self, now: float | None = None) -> str | None:
        now = self._clock() if now is None else now
        states, grabs = [], {}
        for cam_id, src in self._sources.items():
            grab = src.peek()
            if grab is None:
                continue
            grabs[cam_id] = grab
            rt = self._rt[cam_id]
            age = float("inf") if rt.last_infer is None else now - rt.last_infer
            states.append(
                CameraState(cam_id, age, grab.motion, rt.drone_track, rt.other_track, rt.drone_conf)
            )
        cam_id = pick(states, self._cfg.scheduler)
        if cam_id is None:
            return None
        with self._lock:
            self._focus = cam_id
        self._infer(cam_id, grabs[cam_id], now)
        return cam_id

    def _infer(self, cam_id: str, grab: Grab, now: float) -> None:
        rt = self._rt[cam_id]
        try:
            dets = self._detector.detect(grab.frame)
            tracks = tuple(self._trackers[cam_id].update(dets, grab.frame))
        except Exception:
            log.exception("inference failed on %s", cam_id)
            with self._lock:  # still mark as served so a failing camera cannot starve the rest
                self._rt[cam_id] = replace(
                    rt, last_infer=now, drone_track=False, other_track=False, drone_conf=0.0,
                    tracks=(), errors=rt.errors + 1,
                )
            self._sources[cam_id].reset_motion()
            return
        drones = [t for t in tracks if t.cls == self._cfg.drone_class]
        with self._lock:
            self._rt[cam_id] = replace(
                rt,
                last_infer=now,
                drone_track=bool(drones),
                other_track=len(drones) < len(tracks),
                drone_conf=max((t.conf for t in drones), default=0.0),
                tracks=tracks,
                infer_count=rt.infer_count + 1,
            )
            self._times[cam_id].append(now)
        self._sources[cam_id].reset_motion()
        for track in self._gate.update(cam_id, tracks):
            self._alert(cam_id, track, grab.frame, tracks)

    def _alert(self, cam_id: str, track: Track, frame: np.ndarray, tracks: tuple[Track, ...]) -> None:
        name = self._cfg.classes.get(track.cls, f"class_{track.cls}")
        try:
            self._store.add(cam_id, track.track_id, name, track.conf)
        except Exception:
            log.exception("could not store event for %s", cam_id)
        try:
            jpeg = to_jpeg(draw_tracks(frame, tracks, self._cfg.classes))
            self._notifier.submit(format_alert(cam_id, name, track.track_id, track.conf), jpeg)
        except Exception:
            log.exception("could not submit alert for %s", cam_id)

    # -- lifecycle --------------------------------------------------------

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.running:
            return
        for src in self._sources.values():
            src.start()
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._loop, args=(self._stop,), name="engine", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None
        for src in self._sources.values():
            src.stop()

    def close(self) -> None:
        self.stop()
        self._notifier.close()
        self._store.close()

    def _loop(self, stop: threading.Event) -> None:
        period = 1.0 / self._budget_hz
        while not stop.is_set():
            began = time.monotonic()
            try:
                self.step()
            except Exception:
                log.exception("engine step failed")
            stop.wait(max(0.0, period - (time.monotonic() - began)))

    # -- read side (dashboard) -------------------------------------------

    def has_camera(self, cam_id: str) -> bool:
        return cam_id in self._sources

    def recent_events(self, limit: int = 50) -> list[dict]:
        return self._store.recent(limit)

    def render_jpeg(self, cam_id: str) -> bytes | None:
        grab = self._sources[cam_id].peek()
        if grab is None:
            return None
        with self._lock:
            tracks = self._rt[cam_id].tracks
        return to_jpeg(draw_tracks(grab.frame, tracks, self._cfg.classes))

    def snapshot(self) -> dict:
        now = self._clock()
        with self._lock:
            runtimes = dict(self._rt)
            times = {cam_id: list(v) for cam_id, v in self._times.items()}
            focus = self._focus
        cameras = []
        for cam_id, src in self._sources.items():
            rt = runtimes[cam_id]
            recent = [t for t in times[cam_id] if now - t <= HZ_WINDOW_S]
            cameras.append(
                {
                    "id": cam_id,
                    "online": src.peek() is not None,
                    "age": None if rt.last_infer is None else round(now - rt.last_infer, 2),
                    "hz": round(len(recent) / HZ_WINDOW_S, 2),
                    "inferences": rt.infer_count,
                    "errors": rt.errors,
                    "drone": rt.drone_track,
                    "focused": cam_id == focus,
                    "tracks": [
                        {
                            "id": t.track_id,
                            "class": self._cfg.classes.get(t.cls, str(t.cls)),
                            "conf": round(t.conf, 2),
                        }
                        for t in rt.tracks
                    ],
                }
            )
        return {
            "running": self.running,
            "budget_hz": round(self._budget_hz, 2),
            "focus": focus,
            "cameras": cameras,
        }
```

- [ ] **Step 7: Run to verify pass**

Run: `uv run pytest tests/test_core.py tests/test_render.py -v`
Expected: all pass. If a simulation bound fails, print `counts(picks)` and the gaps first, and decide whether the scheduler or the test bound is wrong against the spec ("drone camera at least 2x an empty one; nobody waits longer than `max_idle`"); do not just loosen the bound.

- [ ] **Step 8: Commit**

```bash
uv run ruff check . && git add src/awas/render.py src/awas/core.py tests/test_render.py tests/test_core.py tests/engine_fakes.py
git commit -m "feat: add engine with attention scheduling loop"
```

---

### Task 11: Dashboard server

**Files:**
- Create: `src/awas/server.py`, `src/awas/web/index.html`
- Modify: `tests/fakes.py` (append `FakeDashboardEngine`)
- Test: `tests/test_server.py`

**Interfaces:**
- Consumes: the `Engine` read-side API from Task 10.
- Produces: `create_app(engine) -> FastAPI` with
  `GET /`, `GET /static/*`, `GET /api/state`, `GET /api/events?limit=1..500`, `GET /api/cameras/{id}/snapshot.jpg` (404 unknown, 503 offline), `GET /api/cameras/{id}/stream` (MJPEG, 404 unknown), `POST /api/start`, `POST /api/stop` (403 without header `X-Awas: 1`). Every response carries `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY` and a CSP.
  `FakeDashboardEngine` in `tests/fakes.py` with `started`, `stopped`, `closed` counters.

- [ ] **Step 1: Append the fake engine**

Append to `tests/fakes.py`:
```python
class FakeDashboardEngine:
    """Engine stand-in for server and desktop tests."""

    def __init__(self):
        self.started = self.stopped = self.closed = 0
        self.limit = None

    def snapshot(self):
        return {"running": True, "budget_hz": 9.0, "focus": "cam0", "cameras": []}

    def recent_events(self, limit):
        self.limit = limit
        return [{"id": 1, "camera": "cam0"}]

    def has_camera(self, cam_id):
        return cam_id in ("cam0", "off")

    def render_jpeg(self, cam_id):
        return b"\xff\xd8jpg" if cam_id == "cam0" else None

    def start(self):
        self.started += 1

    def stop(self):
        self.stopped += 1

    def close(self):
        self.closed += 1
```

- [ ] **Step 2: Write the failing tests**

`tests/test_server.py`:
```python
import pytest
from fastapi.testclient import TestClient

from awas.server import create_app
from tests.fakes import FakeDashboardEngine


@pytest.fixture
def engine():
    return FakeDashboardEngine()


@pytest.fixture
def client(engine):
    return TestClient(create_app(engine))


def test_state_returns_the_snapshot(client):
    body = client.get("/api/state").json()
    assert body["focus"] == "cam0" and body["budget_hz"] == 9.0


def test_events_passes_limit_and_rejects_bad_limits(client, engine):
    assert client.get("/api/events?limit=7").json() == [{"id": 1, "camera": "cam0"}]
    assert engine.limit == 7
    assert client.get("/api/events?limit=0").status_code == 422
    assert client.get("/api/events?limit=501").status_code == 422


def test_snapshot_jpeg_ok_unknown_and_offline(client):
    ok = client.get("/api/cameras/cam0/snapshot.jpg")
    assert ok.status_code == 200 and ok.headers["content-type"] == "image/jpeg"
    assert client.get("/api/cameras/nope/snapshot.jpg").status_code == 404
    assert client.get("/api/cameras/off/snapshot.jpg").status_code == 503


def test_stream_for_unknown_camera_is_404(client):
    assert client.get("/api/cameras/nope/stream").status_code == 404


def test_post_without_header_is_forbidden(client, engine):
    assert client.post("/api/start").status_code == 403
    assert client.post("/api/stop", headers={"X-Awas": "0"}).status_code == 403
    assert engine.started == 0 and engine.stopped == 0


def test_post_with_header_starts_and_stops(client, engine):
    assert client.post("/api/start", headers={"X-Awas": "1"}).status_code == 200
    assert client.post("/api/stop", headers={"X-Awas": "1"}).status_code == 200
    assert engine.started == 1 and engine.stopped == 1


def test_index_and_favicon_are_served(client):
    page = client.get("/")
    assert page.status_code == 200 and "<title>Awas</title>" in page.text
    assert client.get("/static/favicon.svg").status_code == 200


def test_security_headers_are_present(client):
    h = client.get("/api/state").headers
    assert h["x-content-type-options"] == "nosniff"
    assert h["x-frame-options"] == "DENY"
    assert "default-src 'self'" in h["content-security-policy"]


def test_api_docs_are_not_exposed(client):
    assert client.get("/docs").status_code == 404
    assert client.get("/openapi.json").status_code == 404
```

- [ ] **Step 3: Run to verify failure**

Run: `uv run pytest tests/test_server.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'awas.server'`.

- [ ] **Step 4: Implement the server**

`src/awas/server.py`:
```python
"""Dashboard server: JSON state, MJPEG streams and one static page."""

from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

WEB = Path(__file__).parent / "web"
STREAM_PERIOD_S = 0.2  # 5 fps per viewer keeps a Pi usable
CSP = (
    "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
    "script-src 'self' 'unsafe-inline'; frame-ancestors 'none'"
)


def require_awas_header(x_awas: str | None = Header(default=None)) -> None:
    # A cross-site form or fetch cannot set a custom header without a CORS preflight.
    if x_awas != "1":
        raise HTTPException(status_code=403, detail="missing X-Awas header")


def create_app(engine) -> FastAPI:
    app = FastAPI(title="Awas", docs_url=None, redoc_url=None, openapi_url=None)
    app.mount("/static", StaticFiles(directory=WEB), name="static")

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Content-Security-Policy"] = CSP
        return response

    def known(cam_id: str) -> None:
        if not engine.has_camera(cam_id):
            raise HTTPException(status_code=404, detail="unknown camera")

    @app.get("/")
    def index():
        return FileResponse(WEB / "index.html")

    @app.get("/api/state")
    def state():
        return engine.snapshot()

    @app.get("/api/events")
    def events(limit: int = Query(50, ge=1, le=500)):
        return engine.recent_events(limit)

    @app.post("/api/start", dependencies=[Depends(require_awas_header)])
    def start():
        engine.start()
        return {"running": True}

    @app.post("/api/stop", dependencies=[Depends(require_awas_header)])
    def stop():
        engine.stop()
        return {"running": False}

    @app.get("/api/cameras/{cam_id}/snapshot.jpg")
    def snapshot(cam_id: str):
        known(cam_id)
        jpeg = engine.render_jpeg(cam_id)
        if jpeg is None:
            raise HTTPException(status_code=503, detail="camera offline")
        return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/cameras/{cam_id}/stream")
    async def stream(cam_id: str):
        known(cam_id)

        async def frames():
            while True:
                jpeg = await asyncio.to_thread(engine.render_jpeg, cam_id)
                if jpeg:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                await asyncio.sleep(STREAM_PERIOD_S)

        return StreamingResponse(
            frames(), media_type="multipart/x-mixed-replace; boundary=frame"
        )

    return app
```

- [ ] **Step 5: Create the dashboard page and favicon**

Copy the favicon (the same SVG as the logo, created in Task 14) now so the server test passes. Create `src/awas/web/favicon.svg`:
```svg
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">
  <rect width="256" height="256" rx="48" fill="#0B1F3A"/>
  <circle cx="128" cy="128" r="84" fill="none" stroke="#FFB000" stroke-width="10"/>
  <circle cx="128" cy="128" r="56" fill="none" stroke="#FFB000" stroke-width="4" opacity=".5"/>
  <path d="M128 20v36M128 200v36M20 128h36M200 128h36" stroke="#FFB000" stroke-width="10" stroke-linecap="round"/>
  <rect x="120" y="96" width="16" height="44" rx="8" fill="#FFB000"/>
  <circle cx="128" cy="158" r="9" fill="#FFB000"/>
</svg>
```

Create `src/awas/web/index.html`:
```html
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Awas</title>
<link rel="icon" href="/static/favicon.svg">
<style>
  :root { --navy:#0B1F3A; --panel:#12294a; --amber:#FFB000; --text:#e8eef6; --muted:#9FB3C8; --bad:#ff5d5d; color-scheme: dark; }
  * { box-sizing: border-box; }
  body { margin:0; padding:16px; background:var(--navy); color:var(--text); font:14px/1.4 system-ui, sans-serif; }
  header { display:flex; align-items:center; gap:12px; flex-wrap:wrap; margin-bottom:16px; }
  header img { width:36px; height:36px; }
  h1 { font-size:20px; margin:0; letter-spacing:.08em; }
  .spacer { flex:1; }
  .pill { background:var(--panel); padding:4px 10px; border-radius:999px; color:var(--muted); }
  button { background:var(--amber); color:#1a1200; border:0; border-radius:6px; padding:6px 14px; font-weight:600; cursor:pointer; }
  button.secondary { background:var(--panel); color:var(--text); }
  #grid { display:grid; grid-template-columns:repeat(auto-fit, minmax(300px, 1fr)); gap:12px; }
  .card { background:var(--panel); border:2px solid transparent; border-radius:10px; overflow:hidden; }
  .card.focus { border-color:var(--amber); }
  .card.drone { box-shadow:0 0 0 2px var(--bad) inset; }
  .card img { display:block; width:100%; aspect-ratio:4/3; object-fit:cover; background:#000; }
  .meta { padding:8px 10px; display:flex; justify-content:space-between; gap:8px; flex-wrap:wrap; }
  .off { color:var(--bad); }
  section { margin-top:20px; overflow-x:auto; }
  h2 { font-size:15px; margin:0; color:var(--muted); font-weight:600; }
  table { width:100%; border-collapse:collapse; margin-top:8px; }
  th, td { text-align:left; padding:6px 8px; border-bottom:1px solid #1f3a63; }
</style>
</head>
<body>
<header>
  <img src="/static/favicon.svg" alt="">
  <h1>AWAS</h1>
  <span class="pill" id="status">...</span>
  <span class="pill" id="budget"></span>
  <span class="spacer"></span>
  <button id="start">Start</button>
  <button id="stop" class="secondary">Stop</button>
</header>
<div id="grid"></div>
<section>
  <h2>Recent alerts</h2>
  <table>
    <thead><tr><th>Time (UTC)</th><th>Camera</th><th>Class</th><th>Track</th><th>Conf</th></tr></thead>
    <tbody id="events"></tbody>
  </table>
</section>
<script>
const $ = (s) => document.querySelector(s);
const cards = new Map();

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

function card(id) {
  if (cards.has(id)) return cards.get(id);
  const root = el("div", "card");
  const img = el("img");
  img.alt = id;
  img.src = `/api/cameras/${encodeURIComponent(id)}/stream`;
  const meta = el("div", "meta");
  const info = el("span");
  const tracks = el("span");
  meta.append(el("strong", "", id), info, tracks);
  root.append(img, meta);
  $("#grid").append(root);
  const c = { root, info, tracks };
  cards.set(id, c);
  return c;
}

async function refresh() {
  try {
    const s = await (await fetch("/api/state")).json();
    $("#status").textContent = s.running ? "Running" : "Stopped";
    $("#budget").textContent = `Budget ${s.budget_hz} Hz`;
    for (const cam of s.cameras) {
      const c = card(cam.id);
      c.root.classList.toggle("focus", cam.focused);
      c.root.classList.toggle("drone", cam.drone);
      c.info.textContent = cam.online ? `${cam.hz} Hz` : "offline";
      c.info.className = cam.online ? "" : "off";
      c.tracks.textContent = cam.tracks.map((t) => `#${t.id} ${t.class} ${t.conf}`).join(", ");
    }
  } catch (_) {
    $("#status").textContent = "Disconnected";
  }
}

async function loadEvents() {
  try {
    const rows = await (await fetch("/api/events?limit=20")).json();
    $("#events").replaceChildren(...rows.map((r) => {
      const tr = el("tr");
      const when = r.ts.replace("T", " ").slice(0, 19);
      for (const v of [when, r.camera, r.class_name, `#${r.track_id}`, r.conf.toFixed(2)]) {
        tr.append(el("td", "", v));
      }
      return tr;
    }));
  } catch (_) {}
}

function post(path) {
  return fetch(path, { method: "POST", headers: { "X-Awas": "1" } }).then(refresh);
}
$("#start").onclick = () => post("/api/start");
$("#stop").onclick = () => post("/api/stop");
refresh();
loadEvents();
setInterval(refresh, 1000);
setInterval(loadEvents, 5000);
</script>
</body>
</html>
```
All dynamic text goes through `textContent`, never `innerHTML`.

- [ ] **Step 6: Run to verify pass**

Run: `uv run pytest tests/test_server.py -v`
Expected: all pass.

- [ ] **Step 7: Commit**

```bash
uv run ruff check . && git add src/awas/server.py src/awas/web tests/fakes.py tests/test_server.py
git commit -m "feat: add dashboard server and page"
```

---

### Task 12: CLI and desktop app

**Files:**
- Create: `src/awas/cli.py`, `src/awas/desktop.py`, `packaging/awas.desktop`
- Test: `tests/test_cli.py`, `tests/test_desktop.py`

**Interfaces:**
- Consumes: `load_config`/`ConfigError`, `Engine`, `create_app`, `notifier_from_env`, `CameraSource`, `MotionMeter`, `EventStore`, `YoloDetector`/`measure_budget_hz`, `CameraTracker`.
- Produces:
  - `load_dotenv(path=".env", env=os.environ) -> None`: sets only keys that are missing and non-empty; ignores comments and a missing file.
  - `build_engine(cfg: Config) -> Engine`
  - `main(argv=None) -> int` (`awas`: `--config` default `config.yaml`, `--listen` default `127.0.0.1`, `--port` default `8000`) and `desktop_main(argv=None) -> int` (`awas-desktop`: `--config`). Return code 2 for config or model problems, with a one-line message on stderr.
  - `awas.desktop.run(engine, title="Awas") -> int`.

- [ ] **Step 1: Write the failing CLI tests**

`tests/test_cli.py`:
```python
from awas.cli import load_dotenv, main

GOOD = "cameras:\n  - {id: a, source: 0}\nmodel_path: %s\n"


def test_dotenv_sets_missing_keys_and_skips_comments_and_blanks(tmp_path):
    f = tmp_path / ".env"
    f.write_text("# comment\n\nTELEGRAM_BOT_TOKEN='abc'\nTELEGRAM_CHAT_ID=\"42\"\nEMPTY=\nNOEQUALS\n")
    env = {}
    load_dotenv(f, env)
    assert env == {"TELEGRAM_BOT_TOKEN": "abc", "TELEGRAM_CHAT_ID": "42"}


def test_dotenv_never_overrides_existing_environment(tmp_path):
    f = tmp_path / ".env"
    f.write_text("TELEGRAM_BOT_TOKEN=from-file\n")
    env = {"TELEGRAM_BOT_TOKEN": "from-shell"}
    load_dotenv(f, env)
    assert env["TELEGRAM_BOT_TOKEN"] == "from-shell"


def test_dotenv_missing_file_is_fine(tmp_path):
    env = {}
    load_dotenv(tmp_path / "nope", env)
    assert env == {}


def test_main_reports_bad_config_with_exit_code_2(tmp_path, capsys):
    assert main(["--config", str(tmp_path / "missing.yaml")]) == 2
    assert "config error" in capsys.readouterr().err


def test_main_reports_missing_model_with_exit_code_2(tmp_path, capsys):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(GOOD % (tmp_path / "no_such_model"))
    assert main(["--config", str(cfg)]) == 2
    assert "model not found" in capsys.readouterr().err
```

- [ ] **Step 2: Write the failing desktop tests**

`tests/test_desktop.py`:
```python
import sys
import types
import urllib.request

import pytest

from awas.desktop import free_port, run
from tests.fakes import FakeDashboardEngine


def test_free_port_is_a_usable_port_number():
    assert 1024 <= free_port() <= 65535


def test_missing_pywebview_gives_a_helpful_exit(monkeypatch):
    monkeypatch.setitem(sys.modules, "webview", None)
    with pytest.raises(SystemExit) as exc:
        run(FakeDashboardEngine())
    assert "awas[desktop]" in str(exc.value)


def test_run_opens_a_window_on_the_local_dashboard_and_cleans_up(monkeypatch):
    seen = {}
    fake = types.ModuleType("webview")

    def create_window(title, url, **kw):
        seen["url"] = url

    def start(**kw):
        with urllib.request.urlopen(seen["url"] + "/api/state", timeout=3) as r:
            seen["status"] = r.status

    fake.create_window, fake.start = create_window, start
    monkeypatch.setitem(sys.modules, "webview", fake)
    engine = FakeDashboardEngine()
    assert run(engine) == 0
    assert seen["url"].startswith("http://127.0.0.1:")
    assert seen["status"] == 200
    assert engine.started == 1 and engine.closed == 1


def test_gui_backend_failure_is_a_clean_exit_and_still_cleans_up(monkeypatch):
    fake = types.ModuleType("webview")
    fake.create_window = lambda *a, **k: None

    def start(**kw):
        raise RuntimeError("no GTK")

    fake.start = start
    monkeypatch.setitem(sys.modules, "webview", fake)
    engine = FakeDashboardEngine()
    with pytest.raises(SystemExit) as exc:
        run(engine)
    assert "awas" in str(exc.value)
    assert engine.closed == 1
```

- [ ] **Step 3: Run to verify failure**

Run: `uv run pytest tests/test_cli.py tests/test_desktop.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'awas.cli'` / `awas.desktop`.

- [ ] **Step 4: Implement desktop**

`src/awas/desktop.py`:
```python
"""Desktop shell: the local dashboard inside a native window (pywebview)."""

from __future__ import annotations

import logging
import socket
import threading
import time

import uvicorn

from awas.server import create_app

log = logging.getLogger(__name__)

_NO_WEBVIEW = (
    "Desktop mode needs pywebview. Install it with: pip install 'awas[desktop]' "
    "(on Raspberry Pi OS also: sudo apt install python3-gi gir1.2-webkit2-4.1). "
    "Or run `awas` and open http://127.0.0.1:8000 in a browser."
)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run(engine, title: str = "Awas") -> int:
    try:
        import webview
    except ImportError as exc:
        raise SystemExit(_NO_WEBVIEW) from exc

    port = free_port()
    server = uvicorn.Server(
        uvicorn.Config(create_app(engine), host="127.0.0.1", port=port, log_level="warning")
    )
    thread = threading.Thread(target=server.run, name="dashboard", daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 10
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.05)
        if not server.started:
            raise SystemExit("dashboard server did not start")
        engine.start()
        webview.create_window(title, f"http://127.0.0.1:{port}", width=1200, height=780)
        try:
            webview.start()
        except Exception as exc:
            raise SystemExit(
                f"could not open the desktop window ({type(exc).__name__}). "
                "Run `awas` and use a browser instead."
            ) from exc
        return 0
    finally:
        server.should_exit = True
        thread.join(timeout=3)
        engine.close()
```

- [ ] **Step 5: Implement the CLI**

`src/awas/cli.py`:
```python
"""Command line entry points: `awas` (headless + dashboard) and `awas-desktop`."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections.abc import MutableMapping
from pathlib import Path

import numpy as np
import uvicorn

from awas.alerts import notifier_from_env
from awas.capture import CameraSource
from awas.config import Config, ConfigError, load_config
from awas.core import Engine
from awas.motion import MotionMeter
from awas.server import create_app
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
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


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
        log.warning("dashboard on %s has no authentication; keep it on a trusted network", args.listen)
    engine.start()
    try:
        uvicorn.run(create_app(engine), host=args.listen, port=args.port, log_level="warning")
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
```

- [ ] **Step 6: Create the launcher**

`packaging/awas.desktop`:
```
[Desktop Entry]
Type=Application
Name=Awas
Comment=Attention-driven multi-camera drone watch
Exec=sh -c 'cd "$HOME/awas" && exec .venv/bin/awas-desktop --config "$HOME/.config/awas/config.yaml"'
Icon=awas
Terminal=false
Categories=Utility;Security;
```
Install steps live in `docs/pi-setup.md` (Task 14).

- [ ] **Step 7: Run to verify pass**

Run: `uv run pytest tests/test_cli.py tests/test_desktop.py -v`
Expected: all pass.

- [ ] **Step 8: Commit**

```bash
uv run ruff check . && git add src/awas/cli.py src/awas/desktop.py packaging tests/test_cli.py tests/test_desktop.py
git commit -m "feat: add cli entry points and desktop shell"
```

---

### Task 13: Model scripts

**Files:**
- Create: `scripts/export_ncnn.py`, `scripts/benchmark.py`
- Test: `tests/test_scripts.py`

**Interfaces:**
- Consumes: `YoloDetector` from Task 5.
- Produces: `python scripts/export_ncnn.py WEIGHTS [--imgsz 320]` (writes `<stem>_ncnn_model/` next to the weights) and `python scripts/benchmark.py MODEL_DIR [--imgsz 320] [--runs 50]` (prints one JSON object).

- [ ] **Step 1: Write the failing test**

`tests/test_scripts.py`:
```python
import py_compile
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).parent.parent / "scripts"


@pytest.mark.parametrize("name", ["export_ncnn.py", "benchmark.py"])
def test_script_compiles(name):
    py_compile.compile(str(SCRIPTS / name), doraise=True)
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_scripts.py -v`
Expected: FAIL (file not found).

- [ ] **Step 3: Implement**

`scripts/export_ncnn.py`:
```python
"""Export a trained YOLO .pt file to NCNN for the Raspberry Pi."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", help="path to the .pt file")
    parser.add_argument("--imgsz", type=int, default=320)
    args = parser.parse_args()

    from ultralytics import YOLO

    out = YOLO(args.weights).export(format="ncnn", imgsz=args.imgsz)
    print(f"exported: {out}")


if __name__ == "__main__":
    main()
```

`scripts/benchmark.py`:
```python
"""Measure inference latency of an NCNN model on this device (run it on the Pi)."""

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np

from awas.detector import YoloDetector


def read_text(path: str) -> str | None:
    try:
        return Path(path).read_text().strip("\x00\n ")
    except OSError:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="NCNN model directory")
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--runs", type=int, default=50)
    args = parser.parse_args()

    detector = YoloDetector(args.model, args.imgsz, 0.25)
    frame = np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    detector.detect(frame)  # warm-up
    ms = []
    for _ in range(args.runs):
        start = time.perf_counter()
        detector.detect(frame)
        ms.append((time.perf_counter() - start) * 1000)
    temp = read_text("/sys/class/thermal/thermal_zone0/temp")
    ordered = sorted(ms)
    result = {
        "device": read_text("/proc/device-tree/model"),
        "model": args.model,
        "imgsz": args.imgsz,
        "runs": args.runs,
        "median_ms": round(statistics.median(ms), 1),
        "p95_ms": round(ordered[max(0, int(len(ordered) * 0.95) - 1)], 1),
        "suggested_budget_hz": round(0.8 / (statistics.mean(ms) / 1000), 1),
        "cpu_temp_c": int(temp) / 1000 if temp else None,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run to verify pass, then commit**

Run: `uv run pytest tests/test_scripts.py -v && uv run ruff check .`
Expected: pass.

```bash
git add scripts tests/test_scripts.py
git commit -m "feat: add ncnn export and benchmark scripts"
```

---

### Task 14: Branding and docs

**Files:**
- Create: `assets/logo.svg`, `assets/favicon.svg`, `assets/social-preview.svg`, `assets/social-preview.png`, `docs/architecture.md`, `docs/pi-setup.md`
- Modify: `README.md`

**Interfaces:**
- Consumes: finished behavior from Tasks 1-13 (command names, config keys).
- Produces: public-facing README with the thesis-origin note linking `https://github.com/Fqih/DroneDetection-PI`.

- [ ] **Step 1: Create the logo files**

`assets/logo.svg` and `assets/favicon.svg` (identical content, same as `src/awas/web/favicon.svg`):
```svg
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">
  <rect width="256" height="256" rx="48" fill="#0B1F3A"/>
  <circle cx="128" cy="128" r="84" fill="none" stroke="#FFB000" stroke-width="10"/>
  <circle cx="128" cy="128" r="56" fill="none" stroke="#FFB000" stroke-width="4" opacity=".5"/>
  <path d="M128 20v36M128 200v36M20 128h36M200 128h36" stroke="#FFB000" stroke-width="10" stroke-linecap="round"/>
  <rect x="120" y="96" width="16" height="44" rx="8" fill="#FFB000"/>
  <circle cx="128" cy="158" r="9" fill="#FFB000"/>
</svg>
```

`assets/social-preview.svg`:
```svg
<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="640" viewBox="0 0 1280 640">
  <rect width="1280" height="640" fill="#0B1F3A"/>
  <g transform="translate(120 160) scale(1.25)">
    <circle cx="128" cy="128" r="84" fill="none" stroke="#FFB000" stroke-width="10"/>
    <circle cx="128" cy="128" r="56" fill="none" stroke="#FFB000" stroke-width="4" opacity=".5"/>
    <path d="M128 20v36M128 200v36M20 128h36M200 128h36" stroke="#FFB000" stroke-width="10" stroke-linecap="round"/>
    <rect x="120" y="96" width="16" height="44" rx="8" fill="#FFB000"/>
    <circle cx="128" cy="158" r="9" fill="#FFB000"/>
  </g>
  <text x="480" y="300" font-family="DejaVu Sans, Arial, sans-serif" font-size="140" font-weight="700" fill="#FFFFFF">Awas</text>
  <text x="484" y="370" font-family="DejaVu Sans, Arial, sans-serif" font-size="34" fill="#FFB000">Attention-driven multi-camera drone watch</text>
  <text x="484" y="420" font-family="DejaVu Sans, Arial, sans-serif" font-size="34" fill="#9FB3C8">for Raspberry Pi</text>
</svg>
```

- [ ] **Step 2: Render the social preview PNG and look at it**

```bash
uv run --with cairosvg python -c "import cairosvg; cairosvg.svg2png(url='assets/social-preview.svg', write_to='assets/social-preview.png')"
```
Expected: `assets/social-preview.png` exists, 1280x640. Open it with the Read tool and check that the text is not clipped and the logo is not cut off. If cairosvg fails (missing libcairo), fall back to a headless browser screenshot of the SVG at 1280x640.

- [ ] **Step 3: Write the README**

`README.md`:
````markdown
<p align="center"><img src="assets/logo.svg" width="120" alt="Awas logo"></p>

# Awas

Attention-driven multi-camera drone watch for Raspberry Pi.

License: AGPL-3.0 · Python 3.11+ · Target: Raspberry Pi 5

Awas watches several cameras with one small YOLO model. A Raspberry Pi can only
run about ten inferences per second, so a scheduler gives that budget to the
camera that needs it: the one with a drone track or motion. Quiet cameras are
checked less often, but never ignored. ByteTrack keeps IDs stable, and Telegram
gets one alert per drone.

## Background

Awas is a continuation of my undergraduate thesis project (*Penulisan Ilmiah*),
where I trained and compared YOLOv8 to YOLOv12 for drone detection and built the
original Streamlit prototype:
[Fqih/DroneDetection-PI](https://github.com/Fqih/DroneDetection-PI).
This repo is the follow-up: multi-camera, tracking, an attention scheduler to
run efficiently on a Raspberry Pi, and a desktop app.

## How it works

```
cameras -> capture threads (latest frame + motion score)
        -> scheduler picks ONE camera per tick
        -> shared YOLO11n NCNN detector
        -> ByteTrack for that camera
        -> alert (Telegram, once per drone) + SQLite log + dashboard
```

The scheduler scores every camera each tick:

| Signal | Default weight |
|---|---|
| Active drone track | 3.0 |
| Last drone confidence | 1.0 |
| Motion (0..1) | 1.5 |
| Active non-drone track (bird, plane, helicopter) | 0.5 |
| Time since last inference (capped at 2 s) | 2.0 |

Two rules sit above the score. A camera not served for more than `max_idle`
(5 s) is forced to run, because a hovering drone barely moves. A camera with a
track runs at least `track_min_hz` (5 Hz) so its IDs survive. Details are in
[docs/architecture.md](docs/architecture.md).

## Install on a Raspberry Pi

See [docs/pi-setup.md](docs/pi-setup.md). Short version:

```bash
python3 -m venv --system-site-packages .venv && . .venv/bin/activate
pip install -e '.[detect,desktop]'
python scripts/export_ncnn.py models/yolo11n_drone.pt --imgsz 320
cp config.example.yaml config.yaml    # list your cameras
cp .env.example .env                  # optional: Telegram token and chat id
```

## Run

```bash
awas --config config.yaml             # engine + dashboard at http://127.0.0.1:8000
awas-desktop --config config.yaml     # engine + native window
```

The dashboard binds to `127.0.0.1`. `--listen 0.0.0.0` exposes it to your LAN
and it has no login, so only do that on a network you trust.

## Develop

```bash
uv sync --extra dev --extra detect
uv run pytest
uv run ruff check .
```

## Benchmarks

Not published yet. Run `python scripts/benchmark.py models/yolo11n_drone_ncnn_model`
on your board. Numbers measured on real hardware will be added here.

## Limits

- A drone seen by two cameras is two tracks. There is no cross-camera re-identification.
- A hovering drone that barely moves is found by the periodic sweep, not by motion.
- Detection quality depends on the weights, which were trained on the thesis dataset.
- The dashboard has no authentication.

## License

AGPL-3.0, because the detector uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics),
which is AGPL-3.0. See [LICENSE](LICENSE).

---

## Ringkasan (Bahasa Indonesia)

Awas adalah lanjutan dari tugas akhir kuliah saya (Penulisan Ilmiah) tentang
deteksi drone dengan YOLO, prototipe awalnya ada di
[Fqih/DroneDetection-PI](https://github.com/Fqih/DroneDetection-PI).
Versi ini mendukung banyak kamera di satu Raspberry Pi. Karena Pi hanya sanggup
sekitar 10 inferensi per detik, scheduler membagi jatah itu ke kamera yang
paling perlu: yang ada track drone atau gerakan. Kamera yang sepi tetap dicek,
hanya lebih jarang. ByteTrack menjaga ID tiap objek, dan notifikasi Telegram
dikirim sekali per drone. Ada dashboard web lokal dan aplikasi desktop.
Lisensi AGPL-3.0.
````

- [ ] **Step 4: Write the docs**

`docs/architecture.md`:
```markdown
# Architecture

Full design: [`superpowers/specs/2026-12-19-awas-design.md`](superpowers/specs/2026-12-19-awas-design.md).

## Modules (`src/awas/`)

| Module | Job |
|---|---|
| `capture.py` | One thread per camera. Keeps the latest frame and the peak motion score. Reconnects. |
| `motion.py` | Frame difference on a small grayscale image. |
| `scheduler.py` | Pure `pick(states) -> camera_id`. No I/O. |
| `detector.py` | `Detections` type, shared `YoloDetector`, budget probe. |
| `tracker.py` | One ultralytics `BYTETracker` per camera. |
| `alerts.py` | 3-consecutive-hit gate, Telegram worker queue. |
| `store.py` | SQLite log of confirmed alerts. |
| `core.py` | `Engine`: one `step()` = one scheduler tick. |
| `server.py`, `web/` | FastAPI plus a single-file dashboard. |
| `desktop.py` | `pywebview` window around the local dashboard. |
| `cli.py` | `awas` and `awas-desktop` entry points. |

## One tick

1. For every online camera build a `CameraState` (age since last inference, motion peak, track flags).
2. `pick()` returns one camera id.
3. The detector runs on that camera's latest frame, then that camera's ByteTrack updates.
4. New confirmed drone tracks go to SQLite and the Telegram queue.
5. Cameras that were not picked keep their last tracks until their next inference.

## Why the scheduler is pure

It takes plain data and returns an id, so every behavior (focus, starvation
bound, ties) is covered by tests without a camera or a model.
```

`docs/pi-setup.md`:
````markdown
# Raspberry Pi setup

Written for Raspberry Pi OS (64-bit) on a Pi 5. The apt package names below
are the usual ones; confirm them on your image if `apt` cannot find one.

## 1. System packages

```bash
sudo apt update
sudo apt install -y python3-venv python3-gi gir1.2-webkit2-4.1
```

`python3-gi` and `gir1.2-webkit2-4.1` are only needed for `awas-desktop`.

## 2. Install

```bash
git clone https://github.com/Fqih/awas.git && cd awas
python3 -m venv --system-site-packages .venv
. .venv/bin/activate
pip install -e '.[detect,desktop]'
```

`--system-site-packages` lets the venv see the system `python3-gi`.

## 3. Model

Put your trained weights at `models/yolo11n_drone.pt`, then:

```bash
python scripts/export_ncnn.py models/yolo11n_drone.pt --imgsz 320
python scripts/benchmark.py models/yolo11n_drone_ncnn_model
```

The benchmark prints median latency and a suggested `budget_hz`.

## 4. Configure

```bash
mkdir -p ~/.config/awas
cp config.example.yaml ~/.config/awas/config.yaml   # edit cameras
cp .env.example .env                                # optional Telegram
```

Never commit `.env`. Create a bot with @BotFather and get your chat id from
@userinfobot.

## 5. Run

```bash
awas --config ~/.config/awas/config.yaml
```

## 6. Desktop launcher

```bash
mkdir -p ~/.local/share/applications ~/.local/share/icons/hicolor/scalable/apps
cp packaging/awas.desktop ~/.local/share/applications/
cp assets/logo.svg ~/.local/share/icons/hicolor/scalable/apps/awas.svg
```

The launcher assumes the repo is at `~/awas`; edit `Exec=` if it is elsewhere.

## 7. Run on boot (headless)

`/etc/systemd/system/awas.service`:

```ini
[Unit]
Description=Awas drone watch
After=network-online.target

[Service]
User=pi
WorkingDirectory=/home/pi/awas
EnvironmentFile=/home/pi/awas/.env
ExecStart=/home/pi/awas/.venv/bin/awas --config /home/pi/.config/awas/config.yaml
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl enable --now awas
```
````

- [ ] **Step 5: Verify docs match reality**

```bash
grep -n "awas-desktop\|awas --config\|export_ncnn\|benchmark.py" README.md docs/pi-setup.md | head -20
uv run python -c "import awas.cli"
```
Expected: commands in the docs exist as entry points and scripts. Fix any mismatch in the docs, not in the code.

- [ ] **Step 6: Commit**

```bash
git add assets docs README.md
git commit -m "docs: add branding, readme and pi setup guide"
```

---

### Task 15: Release checks and publish gate

**Files:**
- Modify: `.gitignore` (only after the owner confirms the dataset license), `models/` (weights)

**Interfaces:**
- Consumes: the whole repo.
- Produces: a verified local repo; after explicit owner approval, a public GitHub repo `Fqih/awas`.

- [ ] **Step 1: Full test run with coverage**

```bash
uv run pytest --cov=awas --cov-report=term-missing
uv run ruff check .
```
Expected: all pass, total coverage 80% or more, `scheduler.py` at 100%. `desktop.py` and `cli.py:build_engine` may sit lower because they need hardware; add tests for any other uncovered branch.

- [ ] **Step 2: Secret scan, tree and history**

```bash
gitleaks detect --source . --no-banner --redact
gitleaks detect --source . --no-git --no-banner --redact
git log --all --format=%an%n%ae | sort -u
ls -a | grep -x '.env' || echo "no .env in tree"
```
Expected: no leaks; the only author is `Fqih` / `mhmdfkih21@gmail.com`; no `.env`.

- [ ] **Step 3: Add the weights (owner gate)**

**Stop and ask the owner:** "Dataset source and license for the thesis weights: confirmed?" Only on a yes:

```bash
git clone --depth 1 --branch newnormal https://github.com/Fqih/DroneDetection-PI.git "$TMPDIR/old"
cp "$TMPDIR/old/Model/YoloV11_Best.pt" models/yolo11n_drone.pt
uv run python -c "from ultralytics import YOLO; YOLO('models/yolo11n_drone.pt').info()"
```
Check the parameter count is about 2.6M (YOLO11n). If it is a larger variant, tell the owner and decide whether to use `YoloV8_Best.pt` or retrain; do not publish a model that is too big for the Pi under the name `yolo11n`.
Then delete the `models/*.pt` line from `.gitignore`, run `uv run python scripts/export_ncnn.py models/yolo11n_drone.pt`, and commit:

```bash
git add .gitignore models/yolo11n_drone.pt
git commit -m "chore: add thesis-trained drone weights"
```

- [ ] **Step 4: On-device check (owner, on the Pi)**

The owner runs, on the Pi:

```bash
python scripts/benchmark.py models/yolo11n_drone_ncnn_model
awas --config ~/.config/awas/config.yaml     # 3 cameras, 10+ minutes
```
Record: median latency, suggested budget, queue behavior, detection-to-Telegram latency (target under 3 s), and whether `awas-desktop` opens a window. Add the measured numbers to the README Benchmarks section and commit as `docs: add measured pi benchmarks`. Until then the README says "not published yet", which is true.

- [ ] **Step 5: Create the public repo (owner gate)**

**Stop and ask the owner for an explicit yes** to creating a public repo `Fqih/awas`. Check the name is free first:

```bash
gh repo view Fqih/awas 2>&1 | head -1
```
Expected: "Could not resolve" (name is free). On yes:

```bash
gh repo create Fqih/awas --public --description "Attention-driven multi-camera drone watch for Raspberry Pi" --source . --remote origin
~/.local/bin/git-push-notify -u origin main
gh repo edit Fqih/awas --add-topic drone-detection --add-topic raspberry-pi --add-topic yolo --add-topic bytetrack --add-topic computer-vision
```
Then, in the GitHub web UI (no API for it): Settings > General > Social preview > upload `assets/social-preview.png`.

- [ ] **Step 6: Owner follow-ups outside this repo**

- Revoke the Telegram token committed in `Fqih/DroneDetection-PI` branch `newnormal` via @BotFather and create a new one.
- Optionally remove `.env` from that branch's history, or make the old repo private.
- Optionally add one line to the old repo README pointing to Awas.
