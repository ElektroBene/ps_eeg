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


NOMINAL_FS = 256.0  # Hz, Muse S Athena EEG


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


def _unique_intervals(t: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Start index of each timestamp group, intervals between groups, samples per group."""
    starts = np.flatnonzero(np.r_[True, np.diff(t) != 0])
    samples_per_stamp = float(np.median(np.diff(np.r_[starts, len(t)])))
    return starts, np.diff(t[starts]), samples_per_stamp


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
    host clock, i.e. the drift between both. Missing samples from ``gaps`` are
    added to the index first, so that sample loss is not mistaken for drift.
    The residuals show how far single samples are shifted by buffering/BLE.
    """
    index = np.arange(len(t), dtype=np.float64)
    if gaps is not None and len(gaps):
        shift = np.zeros(len(t))
        np.add.at(shift, gaps["index"].to_numpy(), gaps["missing_samples"].to_numpy())
        index += np.cumsum(shift)

    slope, intercept = np.polyfit(index, t - t[0], 1)
    residual_ms = (t - t[0] - (intercept + slope * index)) * 1e3
    fs_fit = 1.0 / slope
    return {
        "fs_fit": fs_fit,
        "drift_ppm": (fs_fit / NOMINAL_FS - 1.0) * 1e6,
        "residual_ms": residual_ms,
        "index": index,
    }


def quality_report(t: np.ndarray, fs: float = NOMINAL_FS) -> pd.Series:
    """One-line summary of all timing metrics for a recording."""
    duration = t[-1] - t[0]
    gaps = find_gaps(t)
    clock = fit_clock(t, gaps)
    _, dt_u, k = _unique_intervals(t)
    lost = int(gaps["missing_samples"].sum())
    res = clock["residual_ms"]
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
        **{f"n_{k}": v for k, v in irregularities(t, fs).items()},
        "n_gaps": len(gaps),
        "lost_samples": lost,
        "loss_percent": 100.0 * lost / (len(t) + lost),
    })
