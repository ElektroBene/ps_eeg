"""Timing quality of Muse EEG recordings: sampling rate, jitter, irregularities,
sample loss and clock drift.

All functions work on the EEG timestamps in *file order* (as written by the
recording app), because sorting would hide backwards jumps. Times are Unix
seconds; intervals are reported in milliseconds.

The Muse stamps samples on the host, usually per BLE packet. Several samples
can therefore share one timestamp. Functions that detect gaps work on the
intervals between *unique* timestamps, so they handle both per-sample and
per-packet timestamps.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ps_eeg.common.timing.synchronization import (  # noqa: F401  (re-exported)
    NOMINAL_FS,
    _unique_intervals,
    find_gaps,
    fit_clock,
)


def load_eeg_timestamps(path: str | Path) -> np.ndarray:
    """Return the timestamps (Unix s) of all EEG rows of a Muse CSV, in file order."""
    raw = pd.read_csv(path, usecols=["PacketType", "Timestamp"])
    stamps = pd.to_numeric(
        raw.loc[raw["PacketType"].eq("EEG"), "Timestamp"], errors="coerce"
    ).dropna()
    return stamps.to_numpy(dtype=np.float64) / 1e6  # µs -> s


def interval_stats(t: np.ndarray) -> pd.Series:
    """Descriptive statistics of the sample intervals Δt in ms."""
    dt_ms = np.diff(t) * 1e3
    q = np.percentile(dt_ms, [0, 1, 5, 50, 95, 99, 100])
    return pd.Series({
        "mean": dt_ms.mean(), "std": dt_ms.std(ddof=1),
        "min": q[0], "p1": q[1], "p5": q[2], "median": q[3],
        "p95": q[4], "p99": q[5], "max": q[6],
    }, name="dt_ms")


def packet_structure(t: np.ndarray) -> pd.Series:
    """How many samples share one timestamp: counts per group size.

    Mostly 1 -> timestamps per sample; a constant value k > 1 -> one host
    timestamp per BLE packet of k samples.
    """
    # Runs of identical consecutive timestamps
    starts = np.flatnonzero(np.r_[True, np.diff(t) != 0])
    sizes = np.diff(np.r_[starts, len(t)])
    return pd.Series(sizes).value_counts().sort_index().rename("n_timestamps")


def irregularities(t: np.ndarray, fs: float = NOMINAL_FS) -> pd.Series:
    """Count timing irregularities.

    backwards: timestamp jumps back (Δt < 0)
    early/late: interval between successive timestamps < 0.5 × or > 1.5 × the
                expected interval (k / fs for k samples per timestamp)
    """
    _, dt_u, k = _unique_intervals(t)
    expected = k / fs
    return pd.Series({
        "backwards": int(np.sum(np.diff(t) < 0)),
        "early": int(np.sum((dt_u > 0) & (dt_u < 0.5 * expected))),
        "late": int(np.sum(dt_u > 1.5 * expected)),
    }, name="count")


def quality_report(t: np.ndarray, fs: float = NOMINAL_FS) -> pd.Series:
    """One-line summary of all timing metrics for a recording."""
    duration = t[-1] - t[0]
    gaps = find_gaps(t)
    clock = fit_clock(t, gaps)
    _, dt_u, k = _unique_intervals(t)
    lost = int(gaps["missing_samples"].sum())
    res = clock["residual_ms"]
    raw = clock["raw_residual_ms"]
    return pd.Series({
        "n_samples": len(t),
        "duration_s": duration,
        "fs_mean": (len(t) - 1) / duration,
        "fs_median": k / np.median(dt_u),
        "fs_fit": clock["fs_fit"],
        "drift_ppm": clock["drift_ppm"],
        "samples_per_stamp": k,
        "jitter_std_ms": res.std(ddof=1),
        "jitter_p99_ms": np.percentile(np.abs(res), 99),
        "jitter_max_ms": np.abs(res).max(),
        "raw_jitter_std_ms": raw.std(ddof=1),
        "raw_jitter_p99_ms": np.percentile(np.abs(raw), 99),
        "raw_jitter_max_ms": np.abs(raw).max(),
        **{f"n_{k}": v for k, v in irregularities(t, fs).items()},
        "n_gaps": len(gaps),
        "lost_samples": lost,
        "loss_percent": 100.0 * lost / (len(t) + lost),
    })
