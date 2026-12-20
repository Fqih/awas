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
