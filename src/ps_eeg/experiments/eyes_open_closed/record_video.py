"""Videoaufnahme mit Unix-Zeitstempel pro Frame für den EC/EO-Versuch.

Ausgabe (Tagesordner, gleiche Namenskonvention wie die Event-Logs)::

    data/video/2026-12-03/video_01_2026-12-03_10-15-42_123456Z.mp4
    data/video/2026-12-03/video_01_2026-12-03_10-15-42_123456Z_frames.csv

Die Frame-Zeitstempel kommen aus ``UnixClock.now_ns()`` und damit aus derselben
Uhr wie die Event-Logs; Video und EEG lassen sich so direkt ausrichten.

Bedienung: SPACE startet die Aufnahme, Q beendet sie (bzw. bricht vor dem Start ab).
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2

from ps_eeg.common.storage.run_files import new_run_files
from ps_eeg.common.timing.clock import UnixClock
from ps_eeg.experiments.eyes_open_closed.camera import (
    DEFAULT_CONFIG_PATH,
    load_video_config,
    open_camera,
    reported_settings,
)


FRAME_FIELDNAMES = ["frame_index", "unix_timestamp_ns", "unix_timestamp_seconds"]


def record(config: dict) -> tuple[Path, Path] | None:
    """Record one video; return (video_path, frames_csv_path) or None if cancelled."""
    camera = config["camera"]
    video_settings = config["video"]
    window_title = video_settings.get("window_title", "EEG Experiment - Camera")

    print("\nInitializing camera...")
    cap = open_camera(
        int(camera["index"]),
        int(camera["width"]),
        int(camera["height"]),
        float(camera["fps"]),
    )
    if not cap.isOpened():
        raise RuntimeError(
            "Could not open camera. Check camera permissions and connection."
        )

    width, height, actual_fps = reported_settings(cap)
    print(f"Resolution: {width} x {height}")
    print(f"Reported FPS: {actual_fps}")

    try:
        print("\n===================================")
        print("Recording is ready!")
        print("Press SPACE to start recording.")
        print("Press Q to stop recording.")
        print("===================================\n")

        # Wait for the user to start recording (preview only, nothing written).
        while True:
            ret, frame = cap.read()
            if not ret:
                raise RuntimeError("Failed to read camera frame.")

            cv2.imshow(window_title, frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord(" "):
                break
            if key == ord("q"):
                print("Recording cancelled.")
                return None

        # Files are only created once recording actually starts,
        # so a cancelled run leaves no empty files and uses no run number.
        run_files = new_run_files(config["logging"]["output_directory"], "video")
        video_path = run_files.path(".mp4")
        frames_path = run_files.path("_frames.csv")

        # Use reported FPS for playback; fall back to 30 FPS if invalid.
        output_fps = actual_fps if actual_fps > 0 else 30.0
        fourcc = cv2.VideoWriter_fourcc(*video_settings.get("codec", "avc1"))
        video = cv2.VideoWriter(str(video_path), fourcc, output_fps, (width, height))

        if not video.isOpened():
            raise RuntimeError(
                "Could not initialize H.264 video writer. "
                "Check whether your OpenCV installation supports this codec."
            )

        print("Recording started!")
        print("Press Q to stop.\n")

        frame_number = 0
        start_time = time.monotonic()

        with frames_path.open("x", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=FRAME_FIELDNAMES)
            writer.writeheader()

            try:
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        print("Warning: Failed to capture frame.")
                        break

                    # Unix timestamp immediately after frame retrieval.
                    timestamp_ns = UnixClock.now_ns()

                    video.write(frame)
                    writer.writerow({
                        "frame_index": frame_number,
                        "unix_timestamp_ns": timestamp_ns,
                        "unix_timestamp_seconds": timestamp_ns / 1_000_000_000,
                    })
                    frame_number += 1

                    cv2.imshow(window_title, frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

            except KeyboardInterrupt:
                print("\nRecording interrupted by user.")
            finally:
                video.release()

        duration = time.monotonic() - start_time
        average_fps = (
            (frame_number - 1) / duration
            if duration > 0 and frame_number > 1
            else 0
        )

        print("\n===================================")
        print("Recording completed!")
        print("===================================")
        print(f"Frames recorded: {frame_number}")
        print(f"Recording duration: {duration:.2f} seconds")
        print(f"Average FPS: {average_fps:.2f}")
        print(f"Video saved: {video_path}")
        print(f"CSV saved: {frames_path}")
        print("===================================\n")

        return video_path, frames_path

    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Record EC/EO video with frame timestamps.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()

    record(load_video_config(args.config))


if __name__ == "__main__":
    main()
