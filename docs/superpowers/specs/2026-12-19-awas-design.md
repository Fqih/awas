# Awas - Design Spec

**Awas** (Indonesian: "watch out") is an attention-driven, multi-camera drone
watch that runs on a Raspberry Pi. It is the follow-up to an undergraduate
coursework (*Penulisan Ilmiah*, the introductory assignment before the final
thesis) that trained and compared YOLOv8-v12 for
drone detection and shipped a single-camera Streamlit prototype
([Fqih/DroneDetection-PI](https://github.com/Fqih/DroneDetection-PI)).

Backronym: **A**ttention-based **W**atch for **A**erial **S**urveillance.

## Goals

- Run 2+ cameras on one Raspberry Pi (target: Pi 5, 3 cameras).
- Spend the limited inference budget where it matters: cameras with drone
  tracks or motion get more inferences; empty cameras get fewer.
- Keep stable track IDs per camera (ByteTrack) and alert once per drone.
- Ship as a public open-source repo (AGPL-3.0) with its own branding and a
  clear note that it continues the thesis work.
- Ship a desktop app for the Pi (and any Linux PC). No Streamlit.

## Non-goals

- Training pipeline, dataset tooling, retraining.
- Multi-user, accounts, cloud, mobile app.
- Re-identification of one drone across cameras (two cameras seeing the same
  drone produce two tracks).
- GPU/ROCm support. Target is Raspberry Pi CPU only.
- Multiple models or runtimes. One model, one runtime (NCNN).
- Cascade crop inference (phase 2, separate spec).

## Architecture

```
cam1 ─┐                      ┌─ motion score (cheap, every frame)
cam2 ─┼─ capture thread ─────┤
camN ─┘  (keeps latest       └─ "latest frame" slot
          frame only)                  │
                                       ▼
              Scheduler, one tick every 1 / budget_hz
              scores every camera, picks one
                                       │
                                       ▼
              Detector (one YOLO11n NCNN instance, one thread)
                                       │
                                       ▼
              ByteTrack of the picked camera
              (other cameras: last tracks held until next inference)
                                       │
                      ┌────────────────┼───────────────┐
                      ▼                ▼               ▼
              Telegram alert     SQLite events    shared state
              (once per ID)                       (for the UI)
```

### Modules (`src/awas/`)

| Module | Responsibility |
|---|---|
| `capture.py` | One thread per camera (USB or RTSP). Drops stale frames, reconnects on failure. |
| `motion.py` | Frame difference on a small grayscale frame, returns a 0..1 score. |
| `scheduler.py` | Pure function `pick(state) -> camera_id`. No knowledge of YOLO or cameras. |
| `detector.py` | Wrapper around the single shared model. |
| `tracker.py` | One `BYTETracker` (from ultralytics, no new dependency) per camera. |
| `alerts.py` | Telegram worker queue. Token only from environment. |
| `store.py` | SQLite event log. |
| `core.py` | Wires the above into a runnable engine with start/stop and a state snapshot. |
| `server.py` | FastAPI: JSON state, MJPEG per camera, static dashboard page. Binds to `127.0.0.1` by default. |
| `desktop.py` | Desktop window (see below). |
| `cli.py` | Entry points. |

Entry points: `awas` (headless engine + optional LAN dashboard) and
`awas-desktop` (engine + desktop window).

## Desktop app

- Window is a `pywebview` shell around the local FastAPI dashboard. The UI is
  written once (HTML/CSS/JS) and used by both the desktop window and an
  optional browser view on the LAN (`--listen 0.0.0.0`, off by default).
- `awas-desktop` starts the engine in-process, starts the server on a random
  localhost port, and opens the window pointing at it. Closing the window
  stops the engine cleanly.
- Linux/Raspberry Pi OS desktop is the supported target. A `.desktop`
  launcher and the logo icon are installed with the package.
- pywebview needs a GTK/WebKit backend on Pi OS (system packages such as
  `python3-gi` and `gir1.2-webkit2-4.1`). The exact package names and the
  fallback behavior when the backend is missing (print a clear error and
  suggest `awas` + browser) are verified in the implementation plan, not
  assumed here.
- Dashboard content: camera grid with the focused camera highlighted, live
  Hz per camera, active tracks with IDs, event list, status/budget panel,
  start/stop.

## Scheduler

Score per camera, computed every tick:

```
score = 3.0 * has_active_drone_track
      + 1.0 * last_drone_confidence
      + 1.5 * motion_score                 (0..1)
      + 0.5 * has_active_non_drone_track   (bird, plane, helicopter)
      + 2.0 * min(age / 2s, 1)             (age = time since last inference)
```

Weights are defaults and live in `config.yaml`.

Rules:

- A camera with `age > max_idle` (default 5 s) is forced to run, regardless
  of score. A hovering drone barely changes the frame, so a periodic sweep is
  required.
- A camera with an active track runs at least `track_min_hz` (default 5 Hz)
  so ByteTrack IDs survive. If the budget cannot cover all active cameras,
  the budget is split evenly and `track_buffer` is counted in inference
  ticks, not wall-clock seconds.
- Ties go to the camera with the largest age.

## Budget (Raspberry Pi)

- At startup the detector latency is measured; `budget_hz = 0.8 / latency`,
  leaving 20% headroom for capture and UI. `budget_hz` can be overridden in
  config.
- Defaults: `imgsz=320`, NCNN export of YOLO11n. Target on Pi 5 is roughly
  10 Hz total. This is an estimate and is validated by `scripts/benchmark.py`
  on real hardware before any number is published in the README.
- If the inference queue lags or the CPU is thermally throttled, the budget
  is lowered automatically and the change is logged.

## Alerts

- A drone track must be confirmed by 3 consecutive detections before an
  alert is sent (reduces bird false positives).
- One Telegram message plus a screenshot per track ID.
- `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` come from the environment
  only. `.env` is git-ignored; `.env.example` ships with empty values.
- Telegram send runs on a worker thread so network latency never blocks
  inference.

## Repo layout

```
awas/
├── README.md  LICENSE (AGPL-3.0)  pyproject.toml  config.example.yaml
├── .env.example  .gitignore
├── assets/  logo.svg  favicon.svg  social-preview.png
├── models/  yolo11n_drone.pt  (NCNN export produced by script)
├── src/awas/  capture.py motion.py scheduler.py detector.py tracker.py
│              alerts.py store.py core.py server.py desktop.py cli.py web/
├── tests/  test_scheduler.py test_motion.py test_alerts.py test_sim.py
├── scripts/  export_ncnn.py  benchmark.py
├── packaging/  awas.desktop
└── docs/  architecture.md  pi-setup.md
```

## Branding

- Name: Awas. Tagline: "Attention-driven multi-camera drone watch for
  Raspberry Pi."
- Logo: hand-made SVG, a targeting reticle with a small exclamation mark at
  the center. Palette: navy `#0B1F3A`, amber `#FFB000`.
- Assets: `logo.svg`, `favicon.svg`, `social-preview.png` (1280x640). The PNG
  conversion tool (`rsvg-convert` or `cairosvg`) is checked at implementation
  time.
- README is English first with a short Indonesian summary. It contains a
  Background section:

  > Awas is a continuation of my university coursework *Penulisan
  > Ilmiah* (an introductory assignment before the final thesis), where I trained and compared YOLOv8-v12 for drone detection and
  > built the original Streamlit prototype:
  > [Fqih/DroneDetection-PI](https://github.com/Fqih/DroneDetection-PI).
  > This repo is the follow-up: multi-camera, tracking, an attention
  > scheduler to run efficiently on a Raspberry Pi, and a desktop app.

  The university name and student ID are intentionally left out.

## Licensing and provenance

- License: AGPL-3.0, because the detector uses Ultralytics (AGPL-3.0).
- Fresh git history, not a fork, so the old `.env` never enters this repo.
  The Telegram token committed in the old repo must be revoked via
  @BotFather by the owner; this is an owner action, outside the code.
- Training notebooks are not copied; the README links to the old repo.
- Model weights come from the thesis `YoloV11_Best.pt` (5.2 MB, expected to
  be the nano variant, to be verified). Dataset source and license must be
  confirmed by the owner before the weights are published.
- Commits use the owner identity `Fqih <mhmdfkih21@gmail.com>`, with no
  co-author trailers.

## Testing

- `scheduler.py` is pure, so it is tested with synthetic state: empty
  cameras, one camera with a drone, two active cameras, starvation.
- `test_sim.py` replays fake cameras and asserts the camera with a drone gets
  at least 2x the inference rate of an empty camera, and no camera waits
  longer than `max_idle`.
- `test_motion.py`: identical frames score 0, a moved object scores > 0.
- `test_alerts.py`: one alert per track ID, none before 3 confirmations,
  worker does not block the caller.
- TDD order, target 80%+ coverage, 100% on `scheduler.py`.
- gitleaks scan before the first push; no secret in tree or history.

## Success criteria

- All tests pass.
- Simulation test proves the focus behavior and the starvation bound.
- On a Pi with 3 cameras the system runs stably with no growing queue and
  detection-to-Telegram latency under 3 s. These are targets until measured
  on hardware.
- `awas-desktop` opens a window with live cameras on Raspberry Pi OS desktop.
- README states the thesis origin and links the original repo.

## Phases

1. Foundation: repo, license, branding, `.gitignore`, `.env.example`.
2. Core: capture, motion, detector (NCNN export), tracker, scheduler + tests.
3. Alerts and data: Telegram, SQLite.
4. UI: FastAPI server, dashboard page, desktop shell, `.desktop` launcher.
5. Benchmark on the Pi, publish measured numbers.
6. Phase 2 (separate spec): crop inference on moving regions.
