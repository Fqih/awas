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
