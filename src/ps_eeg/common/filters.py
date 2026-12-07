"""Digitale Filter für EEG-Signale."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt


def butter_lowpass_sos(cutoff_hz: float, fs: float, order: int = 4) -> np.ndarray:
    """Design a Butterworth low-pass filter in second-order sections."""
    if cutoff_hz >= fs / 2:
        raise ValueError(
            f"Grenzfrequenz ({cutoff_hz} Hz) muss unter der "
            f"Nyquist-Frequenz ({fs / 2:.2f} Hz) liegen."
        )
    return butter(order, cutoff_hz, btype="lowpass", fs=fs, output="sos")


def lowpass_zero_phase(
    signal: np.ndarray,
    fs: float,
    cutoff_hz: float,
    order: int = 4,
) -> np.ndarray:
    """Zero-phase Butterworth low-pass (``sosfiltfilt``, forward-backward).

    Assumes approximately uniform sampling at ``fs``.
    """
    sos = butter_lowpass_sos(cutoff_hz, fs, order)
    return sosfiltfilt(sos, np.asarray(signal))
