"""Gemeinsame Kamera-Hilfsfunktionen (OpenCV, macOS-AVFoundation-Backend)."""

from __future__ import annotations

from pathlib import Path

import cv2

from ps_eeg.common.config import load_config, resolve_project_path


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"

# macOS backend; also required for iPhone Continuity Camera.
CAPTURE_BACKEND = cv2.CAP_AVFOUNDATION


def load_video_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict:
    """Load the EC/EO config and resolve the output directory against the repo root."""
    config = load_config(config_path, {"camera", "video", "logging"})
    config["logging"]["output_directory"] = resolve_project_path(
        config["logging"]["output_directory"]
    )
    return config


def open_camera(
    index: int,
    width: int | None = None,
    height: int | None = None,
    fps: float | None = None,
) -> cv2.VideoCapture:
    """Open a camera, request resolution/FPS and return the capture object.

    Returns the capture even if it could not be opened; check ``isOpened()``.
    """
    cap = cv2.VideoCapture(index, CAPTURE_BACKEND)

    if cap.isOpened():
        if width is not None:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height is not None:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if fps is not None:
            cap.set(cv2.CAP_PROP_FPS, fps)

    return cap


def reported_settings(cap: cv2.VideoCapture) -> tuple[int, int, float]:
    """Return (width, height, fps) as reported by the camera driver."""
    return (
        int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        cap.get(cv2.CAP_PROP_FPS),
    )
