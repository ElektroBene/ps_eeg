"""Verfügbare Kameraindizes auflisten (z. B. um die iPhone-Continuity-Kamera zu finden).

Zeigt für jede gefundene Kamera kurz ein Vorschaubild.
"""

from __future__ import annotations

import argparse

import cv2

from ps_eeg.experiments.eyes_open_closed.camera import open_camera, reported_settings


def list_cameras(max_index: int = 5, preview_ms: int = 1500) -> None:
    for index in range(max_index):
        cap = open_camera(index)

        if not cap.isOpened():
            print(f"Camera {index}: unavailable")
            continue

        try:
            ret, frame = cap.read()
            if ret:
                width, height, fps = reported_settings(cap)
                print(f"\nCamera index: {index}")
                print(f"Resolution: {width} x {height}")
                print(f"Reported FPS: {fps}")

                cv2.imshow(f"Camera {index}", frame)
                cv2.waitKey(preview_ms)
                cv2.destroyAllWindows()
        finally:
            cap.release()


def main() -> None:
    parser = argparse.ArgumentParser(description="List available camera indices.")
    parser.add_argument("--max-index", type=int, default=5)
    args = parser.parse_args()

    list_cameras(args.max_index)


if __name__ == "__main__":
    main()
