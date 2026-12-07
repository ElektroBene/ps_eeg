"""Kamera-FPS-Benchmark: tatsächliche Bildrate und Frame-Jitter je Einstellung.

Ergebnis: ``data/video/<YYYY-MM-DD>/camera_benchmark_NN_<zeitstempel>Z.csv``.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from ps_eeg.common.storage.run_files import new_run_files
from ps_eeg.experiments.eyes_open_closed.camera import (
    DEFAULT_CONFIG_PATH,
    load_video_config,
    open_camera,
    reported_settings,
)


def interval_statistics(timestamps_ns: list[int]) -> dict:
    """Frame-rate and jitter metrics from monotonic frame timestamps (ns)."""
    if len(timestamps_ns) < 2:
        raise ValueError("At least two timestamps are required.")

    intervals_ms = np.diff(timestamps_ns) / 1_000_000
    duration = (timestamps_ns[-1] - timestamps_ns[0]) / 1_000_000_000
    median_interval = float(np.median(intervals_ms))

    return {
        "frames": len(timestamps_ns),
        "average_fps": (len(timestamps_ns) - 1) / duration,
        "median_fps": 1000 / median_interval,
        "mean_interval_ms": float(np.mean(intervals_ms)),
        "std_interval_ms": float(np.std(intervals_ms)),
        "min_interval_ms": float(np.min(intervals_ms)),
        "max_interval_ms": float(np.max(intervals_ms)),
        "p95_interval_ms": float(np.percentile(intervals_ms, 95)),
    }


def benchmark_configuration(
    camera_index: int,
    width: int,
    height: int,
    requested_fps: float,
    warmup_seconds: float,
    test_duration: float,
) -> dict | None:
    print("\n--------------------------------------")
    print(f"Testing {width}x{height} at {requested_fps} FPS")
    print("--------------------------------------")

    cap = open_camera(camera_index, width, height, requested_fps)
    if not cap.isOpened():
        print("ERROR: Could not open camera.")
        return None

    try:
        actual_width, actual_height, reported_fps = reported_settings(cap)
        print(f"Reported resolution: {actual_width}x{actual_height}")
        print(f"Reported FPS: {reported_fps}")

        # Warm up camera and discard initial frames.
        warmup_start = time.monotonic()
        while time.monotonic() - warmup_start < warmup_seconds:
            cap.read()

        # Monotonic clock for precise interval measurements.
        timestamps = []
        test_start = time.monotonic()
        while time.monotonic() - test_start < test_duration:
            ret, _ = cap.read()
            if ret:
                timestamps.append(time.monotonic_ns())
    finally:
        cap.release()

    if len(timestamps) < 2:
        print("ERROR: Not enough frames captured.")
        return None

    stats = interval_statistics(timestamps)

    print(f"\nFrames captured: {stats['frames']}")
    print(f"Average FPS: {stats['average_fps']:.2f}")
    print(f"Median FPS: {stats['median_fps']:.2f}")
    print(f"Average frame interval: {stats['mean_interval_ms']:.2f} ms")
    print(f"Standard deviation: {stats['std_interval_ms']:.2f} ms")
    print(f"Minimum interval: {stats['min_interval_ms']:.2f} ms")
    print(f"Maximum interval: {stats['max_interval_ms']:.2f} ms")
    print(f"95th percentile interval: {stats['p95_interval_ms']:.2f} ms")

    return {
        "width": actual_width,
        "height": actual_height,
        "requested_fps": requested_fps,
        "reported_fps": reported_fps,
        **stats,
    }


def run_benchmark(config: dict) -> Path | None:
    benchmark = config["benchmark"]
    configurations = benchmark["configurations"]
    warmup = float(benchmark["warmup_seconds"])
    duration = float(benchmark["test_duration_seconds"])
    camera_index = int(config["camera"]["index"])

    print("\n======================================")
    print("       CAMERA FPS BENCHMARK")
    print("======================================")
    print(f"Configurations: {len(configurations)}")
    print(f"Test duration: {duration} seconds")
    print(f"Warmup: {warmup} seconds")
    print("\nMake sure no other application is using the camera.")

    results = []
    try:
        for index, (width, height, fps) in enumerate(configurations, start=1):
            print(f"\nTest {index}/{len(configurations)}")
            result = benchmark_configuration(camera_index, width, height, fps, warmup, duration)
            if result is not None:
                results.append(result)
    except KeyboardInterrupt:
        print("\nBenchmark interrupted by user.")

    if not results:
        print("\nNo valid test results obtained.")
        return None

    output_file = new_run_files(
        config["logging"]["output_directory"], "camera_benchmark"
    ).path(".csv")
    with output_file.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    results.sort(key=lambda x: x["average_fps"], reverse=True)

    print("\n======================================")
    print("           FINAL RESULTS")
    print("======================================")
    print(f"{'Resolution':<15}{'Target FPS':<13}{'Actual FPS':<13}{'Jitter (ms)':<13}")
    for result in results:
        resolution = f"{int(result['width'])}x{int(result['height'])}"
        print(
            f"{resolution:<15}"
            f"{result['requested_fps']:<13}"
            f"{result['average_fps']:<13.2f}"
            f"{result['std_interval_ms']:<13.2f}"
        )

    print("\nResults saved to:", output_file)
    return output_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark camera FPS and frame jitter.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()

    run_benchmark(load_video_config(args.config))


if __name__ == "__main__":
    main()
