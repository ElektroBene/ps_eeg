"""Timing quality of Muse EEG recordings: sampling rate, packet structure,
jitter, irregularities, lost packets, clock drift and stability of the fit.

All functions take the EEG timestamps in *file order* (Unix s), as returned by
:func:`load_eeg_timestamps`. The time base itself (packet detection, clock fit,
loss detection) lives in :mod:`ps_eeg.common.timing.synchronization`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ps_eeg.common.timing.synchronization import (  # noqa: F401  (re-exported)
    NOMINAL_FS,
    Z95,
    _block_fit,
    _line_fit,
    detect_packets,
    find_losses,
    fit_clock,
)


def load_eeg_timestamps(path: str | Path) -> np.ndarray:
    """Return the timestamps (Unix s) of all EEG rows of a Muse CSV, in file order."""
    raw = pd.read_csv(path, usecols=["PacketType", "Timestamp"])
    stamps = pd.to_numeric(
        raw.loc[raw["PacketType"].eq("EEG"), "Timestamp"], errors="coerce"
    ).dropna()
    return stamps.to_numpy(dtype=np.float64) / 1e6  # µs -> s


def _stats_ms(values_ms: np.ndarray) -> dict:
    q = np.percentile(values_ms, [0, 1, 50, 99, 100])
    return {"mean": values_ms.mean(), "std": values_ms.std(ddof=1),
            "min": q[0], "p1": q[1], "median": q[2], "p99": q[3], "max": q[4]}


def interval_stats(t: np.ndarray, clock: dict | None = None) -> pd.DataFrame:
    """Statistics (ms) of the row intervals Δt and of the packet intervals."""
    clock = clock or fit_clock(t)
    return pd.DataFrame({
        "row Δt": _stats_ms(np.diff(t) * 1e3),
        "packet interval": _stats_ms(np.diff(clock["packet_time"]) * 1e3),
    }).T


def irregularities(t: np.ndarray, clock: dict | None = None,
                   fs: float = NOMINAL_FS) -> pd.Series:
    """Count timing irregularities.

    backwards:    a timestamp is earlier than the one before
    odd_packets:  packets whose number of rows differs from k (usually 4)
    late_packets: packet interval longer than two packet durations (> 31 ms)
    """
    clock = clock or fit_clock(t)
    k = clock["k"]
    return pd.Series({
        "backwards": int(np.sum(np.diff(t) < 0)),
        "odd_packets": int(np.sum(clock["packet_lengths"][:-1] != k)),
        "late_packets": int(np.sum(np.diff(clock["packet_time"]) > 2 * k / fs)),
    }, name="count")


def rolling_residual(clock: dict, window_s: float = 2.0) -> pd.DataFrame:
    """Moving mean and std of the packet jitter over the recording.

    The mean should stay near 0: a slow trend or curvature means the rate
    changes, a lasting step means lost (or extra) samples.
    """
    t_rel = clock["packet_time"] - clock["packet_time"][0]
    packets_per_window = max(int(window_s * clock["fs_fit"] / clock["k"]), 3)
    jitter = pd.Series(clock["jitter_ms"])
    return pd.DataFrame({
        "time_s": t_rel,
        "mean_ms": jitter.rolling(packets_per_window, center=True, min_periods=3).mean(),
        "std_ms": jitter.rolling(packets_per_window, center=True, min_periods=3).std(),
    })


def segment_rates(clock: dict, segment_s: float = 10.0, block: int = 16) -> pd.DataFrame:
    """Fit the sampling rate separately per segment of ``segment_s`` seconds.

    If the device clock is stable, all segment rates agree with the overall
    ``fs_fit`` within their 95 % interval (``consistent``). As in the overall
    fit, the interval comes from block means (``block`` packets ≈ 0.25 s), so
    slow wander of the transmission delay widens it.
    """
    t_rel = clock["packet_time"] - clock["packet_time"][0]
    rows = []
    for start in np.arange(0.0, t_rel[-1], segment_s):
        sel = (t_rel >= start) & (t_rel < start + segment_s)
        if sel.sum() < 10:
            continue
        x = clock["packet_index"][sel]
        y = clock["packet_time"][sel] - clock["packet_time"][0]
        fs = 1.0 / _line_fit(x, y)["b"]
        unc = _block_fit(x, y, block)
        ci = Z95 * unc["sigma"] / np.sqrt(unc["sxx"]) / unc["b"] ** 2
        rows.append({"start_s": start, "n_packets": int(sel.sum()), "fs": fs, "fs_ci95": ci})
    seg = pd.DataFrame(rows)
    seg["deviation_ppm"] = (seg["fs"] / clock["fs_fit"] - 1.0) * 1e6
    seg["consistent"] = (seg["fs"] - clock["fs_fit"]).abs() <= seg["fs_ci95"] + clock["fs_ci95"]
    return seg


def quality_report(t: np.ndarray, fs: float = NOMINAL_FS) -> pd.Series:
    """One-line summary of all timing metrics for a recording."""
    clock = fit_clock(t, fs)
    duration = t[-1] - t[0]
    jit, raw = clock["jitter_ms"], clock["raw_jitter_ms"]
    lost = int(clock["losses"]["missing_samples"].sum())
    seg = segment_rates(clock)
    return pd.Series({
        "n_samples": len(t),
        "duration_s": duration,
        "samples_per_packet": clock["k"],
        "fs_mean": (len(t) - 1) / duration,
        "fs_fit": clock["fs_fit"],
        "fs_ci95": clock["fs_ci95"],
        "drift_ppm": clock["drift_ppm"],
        "jitter_std_ms": jit.std(ddof=1),
        "jitter_p99_ms": np.percentile(np.abs(jit), 99),
        "jitter_max_ms": np.abs(jit).max(),
        "raw_jitter_std_ms": raw.std(ddof=1),
        "raw_jitter_p99_ms": np.percentile(np.abs(raw), 99),
        "raw_jitter_max_ms": np.abs(raw).max(),
        "fit_error_max_ms": clock["fit_error_ms"].max(),
        "segments_consistent": f"{int(seg['consistent'].sum())}/{len(seg)}",
        **{f"n_{key}": v for key, v in irregularities(t, clock, fs).items()},
        "n_losses": len(clock["losses"]),
        "lost_samples": lost,
        "loss_percent": 100.0 * lost / (len(t) + lost),
    })
