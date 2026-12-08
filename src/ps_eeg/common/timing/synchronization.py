"""Fitted time base for Muse EEG samples.

The Muse samples with its own crystal at a fixed rate; only the host
timestamps (set when a BLE packet arrives) jitter. Fitting host time against
the sample index (corrected for lost samples) gives an evenly spaced time
base on the host clock, ``time_fitted``, that removes this jitter.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


NOMINAL_FS = 256.0  # Hz, Muse S Athena EEG


def _unique_intervals(t: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Start index of each timestamp group, intervals between groups, samples per group."""
    starts = np.flatnonzero(np.r_[True, np.diff(t) != 0])
    samples_per_stamp = float(np.median(np.diff(np.r_[starts, len(t)])))
    return starts, np.diff(t[starts]), samples_per_stamp


def find_gaps(t: np.ndarray, factor: float = 1.5) -> pd.DataFrame:
    """Find sample loss: intervals between unique timestamps > ``factor`` × median.

    A packet that is only *delayed* is followed by a short interval (the host
    receives two packets in a burst); a *lost* packet is not. Therefore the
    long interval is added to the next one before counting missing samples:
    ``round((Δt_i + Δt_i+1) / median - 2) × samples per timestamp``.
    Returns one row per gap with ``index`` (first sample after the gap),
    ``time_unix`` (gap start), ``gap_ms`` and ``missing_samples``.
    """
    starts, dt_u, samples_per_stamp = _unique_intervals(t)
    t_unique = t[starts]
    typical = np.median(dt_u[dt_u > 0])

    idx = np.flatnonzero(dt_u > factor * typical)
    following = dt_u[np.minimum(idx + 1, len(dt_u) - 1)]
    following[idx == len(dt_u) - 1] = typical  # last interval has no successor
    missing = np.round((dt_u[idx] + following) / typical - 2) * samples_per_stamp
    gaps = pd.DataFrame({
        "index": starts[idx + 1],
        "time_unix": t_unique[idx],
        "gap_ms": dt_u[idx] * 1e3,
        "missing_samples": missing.astype(int),
    })
    return gaps.loc[gaps["missing_samples"] > 0].reset_index(drop=True)


def fit_clock(t: np.ndarray, gaps: pd.DataFrame | None = None) -> dict:
    """Fit host time against sample index: ``t ≈ t0 + i / fs_fit``.

    The slope gives the true sampling rate of the device clock as seen by the
    host clock, i.e. the drift between both. Missing samples (``gaps``, found
    with :func:`find_gaps` if not given) are added to the index first, so that
    sample loss is not mistaken for drift.
    The residuals show how far the host timestamps are shifted by buffering/BLE.
    With per-packet timestamps every sample gets the residual of its packet's
    timestamp (the regular spacing inside a packet is not counted as jitter).

    Returns ``time_fitted`` (Unix s per sample, same order as ``t``),
    ``fs_fit``, ``drift_ppm``, ``index`` (loss-corrected sample index) and two
    residuals in ms:
    ``residual_ms``: jitter of the host timestamps themselves (per packet),
    ``raw_residual_ms``: raw sample timestamp minus fitted time, i.e. the error
    made when using raw timestamps (includes the sawtooth inside a packet).
    """
    index = np.arange(len(t), dtype=np.float64)
    if gaps is None:
        gaps = find_gaps(t)
    if len(gaps):
        shift = np.zeros(len(t))
        np.add.at(shift, gaps["index"].to_numpy(), gaps["missing_samples"].to_numpy())
        index += np.cumsum(shift)

    # Fit only the first sample of each timestamp group: with one timestamp
    # per BLE packet the samples inside a packet carry no own time, and fitting
    # the resulting staircase would bias the slope.
    starts, _, _ = _unique_intervals(t)
    slope, intercept = np.polyfit(index[starts], t[starts] - t[0], 1)
    time_fitted = t[0] + intercept + slope * index
    fs_fit = 1.0 / slope
    # Residual of each sample = deviation of its group's timestamp
    group_start = starts[np.searchsorted(starts, np.arange(len(t)), side="right") - 1]
    return {
        "time_fitted": time_fitted,
        "drift_ppm": (fs_fit / NOMINAL_FS - 1.0) * 1e6,
        "fs_fit": fs_fit,
        "residual_ms": (t - time_fitted[group_start]) * 1e3,
        "raw_residual_ms": (t - time_fitted) * 1e3,
        "index": index,
    }
