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

Awas is a continuation of my university coursework *Penulisan Ilmiah* (an
introductory scientific-writing assignment that precedes the final thesis),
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
drone track runs at least `track_min_hz` (5 Hz) so its IDs survive. Details are in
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
- Detection quality depends on the weights, which were trained on the Penulisan Ilmiah dataset.
- The dashboard has no authentication.

## License

AGPL-3.0, because the detector uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics),
which is AGPL-3.0. See [LICENSE](LICENSE).

---

## Ringkasan (Bahasa Indonesia)

Awas adalah lanjutan dari tugas kuliah Penulisan Ilmiah saya (tugas pengantar
menuju skripsi) tentang
deteksi drone dengan YOLO, prototipe awalnya ada di
[Fqih/DroneDetection-PI](https://github.com/Fqih/DroneDetection-PI).
Versi ini mendukung banyak kamera di satu Raspberry Pi. Karena Pi hanya sanggup
sekitar 10 inferensi per detik, scheduler membagi jatah itu ke kamera yang
paling perlu: yang ada track drone atau gerakan. Kamera yang sepi tetap dicek,
hanya lebih jarang. ByteTrack menjaga ID tiap objek, dan notifikasi Telegram
dikirim sekali per drone. Ada dashboard web lokal dan aplikasi desktop.
Lisensi AGPL-3.0.
