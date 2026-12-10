"""Fitted time base for Muse EEG samples.

Structure of the Muse CSV (one row = one sample with 4 channels):
the headband sends 4 samples per BLE packet (4 / 256 Hz = 15.6 ms of signal).
The recording app stamps each packet when it arrives on the computer and
spreads the time until the next packet evenly over the packet's 4 rows. So
only the first row of each packet carries a measured time; the other three
are interpolated. Packets arrive in an irregular ~11 ms / ~21 ms rhythm.

The headband itself samples with a crystal at a fixed rate. Fitting the packet
times against the sample index (corrected for lost packets) therefore gives an
evenly spaced time base on the computer clock, ``time_fitted``, that removes
the transmission jitter.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


NOMINAL_FS = 256.0  # Hz, Muse S Athena EEG
Z95 = 1.96  # two-sided 95 % normal quantile


def detect_packets(t: np.ndarray, tol_s: float = 5e-6) -> tuple[np.ndarray, int, np.ndarray]:
    """Find the BLE packets in the sample timestamps.

    Rows of one packet are evenly spaced, so a packet is a run of constant Δt
    (within ``tol_s``). Runs that are a multiple of the typical length k are
    split into packets of k rows (two packets that happened to arrive with the
    same spacing). Returns ``(starts, k, lengths)``: index of the first row of
    each packet, the typical packet size and the length of every packet.
    """
    if len(t) < 3:
        return np.arange(len(t)), 1, np.ones(len(t), dtype=int)
    dt = np.diff(t)
    run_starts = np.r_[0, np.flatnonzero(np.abs(np.diff(dt)) > tol_s) + 1]
    run_lengths = np.diff(np.r_[run_starts, len(t)])
    k = int(pd.Series(run_lengths[:-1] if len(run_lengths) > 1 else run_lengths).mode().iloc[0])

    starts = []
    for start, length in zip(run_starts, run_lengths):
        n_split = length // k if length % k == 0 else 1
        starts.extend(start + k * np.arange(n_split))
    starts = np.asarray(starts)
    return starts, k, np.diff(np.r_[starts, len(t)])


def _line_fit(x: np.ndarray, y: np.ndarray) -> dict:
    """Least-squares line y = a + b·x with standard errors."""
    x_mean = x.mean()
    sxx = np.sum((x - x_mean) ** 2)
    b = np.sum((x - x_mean) * (y - y.mean())) / sxx
    a = y.mean() - b * x_mean
    resid = y - (a + b * x)
    sigma = np.sqrt(np.sum(resid**2) / max(len(x) - 2, 1))
    return {"a": a, "b": b, "resid": resid, "sigma": sigma,
            "x_mean": x_mean, "sxx": sxx, "n": len(x)}


def _block_fit(x: np.ndarray, y: np.ndarray, block: int) -> dict:
    """Line fit on means over blocks of ``block`` points, with honest errors.

    The packet jitter is not independent from packet to packet: besides the
    fast 11/21 ms scatter the transmission delay wanders slowly (a few tenths
    of a ms over seconds). Standard errors from a fit over single packets would
    be far too optimistic. Therefore the fit is repeated on block means and its
    errors are widened by the usual AR(1) factor sqrt((1 + ρ) / (1 − ρ)), where
    ρ is the lag-1 autocorrelation of the block residuals.
    """
    n_blocks = len(x) // block
    if n_blocks < 4:
        return _line_fit(x, y)
    xb = x[: n_blocks * block].reshape(n_blocks, block).mean(axis=1)
    yb = y[: n_blocks * block].reshape(n_blocks, block).mean(axis=1)
    fit = _line_fit(xb, yb)
    r = fit["resid"]
    rho = np.clip(np.corrcoef(r[:-1], r[1:])[0, 1], 0.0, 0.9) if n_blocks > 4 else 0.0
    fit["sigma"] *= np.sqrt((1 + rho) / (1 - rho))
    fit["rho"] = rho
    return fit


def find_losses(packet_index: np.ndarray, residual_s: np.ndarray, k: int,
                fs: float, window: int = 32) -> pd.DataFrame:
    """Detect lost packets as lasting steps in the fit residual.

    A lost packet makes all following packets arrive one packet duration
    (k / fs ≈ 15.6 ms) later than the sample index predicts, i.e. the residual
    jumps up and stays there. The median over ``window`` packets before and
    after each packet boundary is compared; steps above half a packet duration
    count as loss, rounded to whole packets. Single late packets or the normal
    11/21 ms rhythm do not shift the median and are ignored. ``step_packets``
    shows the unrounded step: values far from a whole number mean that the
    transmission delay changed at the same time, so the loss count is uncertain.
    """
    r = pd.Series(residual_s)
    before = r.rolling(window).median().to_numpy()                    # ends at j
    after = r[::-1].rolling(window).median()[::-1].to_numpy()         # starts at j
    step = np.full(len(r), np.nan)
    step[1:] = after[1:] - before[:-1]
    packet_s = k / fs
    # avoid counting the same step twice: only local maxima of the step curve
    candidate = np.nan_to_num(step) > 0.5 * packet_s

    rows = []
    j = 0
    while j < len(candidate):
        if candidate[j]:
            end = j
            while end + 1 < len(candidate) and candidate[end + 1]:
                end += 1
            best = j + int(np.nanargmax(step[j:end + 1]))
            step_packets = step[best] / packet_s
            rows.append({"packet": best, "index": int(packet_index[best]),
                         "step_ms": step[best] * 1e3, "step_packets": step_packets,
                         "missing_samples": int(round(step_packets)) * k})
            j = end + 1
        else:
            j += 1
    return pd.DataFrame(rows, columns=["packet", "index", "step_ms", "step_packets",
                                       "missing_samples"])


def fit_clock(t: np.ndarray, fs_nominal: float = NOMINAL_FS, block: int = 64) -> dict:
    """Fit the packet times against the sample index: ``t ≈ t0 + i / fs_fit``.

    Steps: detect packets → line fit through the first row of each packet →
    detect lost packets → add them to the index → fit again.

    Returns a dict with
    ``time_fitted``      evenly spaced time per row (Unix s, file order),
    ``fs_fit``, ``fs_ci95`` sampling rate on the computer clock and its 95 % CI,
    ``drift_ppm``        deviation of ``fs_fit`` from 256 Hz,
    ``fit_error_ms``     95 % uncertainty of ``time_fitted`` per row (from
                         ~1 s block means, so slow delay wander is included),
    ``k``, ``packet_starts``, ``packet_lengths``  packet structure,
    ``packet_time``, ``packet_index``  measured packet times and their (loss-
                         corrected) sample index,
    ``jitter_ms``        packet time − fitted time, per packet (transmission),
    ``raw_jitter_ms``    row timestamp − fitted time, per row (what raw
                         timestamps get wrong),
    ``losses``           table of detected lost packets,
    ``index``            loss-corrected sample index per row.
    """
    starts, k, lengths = detect_packets(t)
    if len(starts) < 8:  # too short for packet statistics: use every row
        starts, k, lengths = np.arange(len(t)), 1, np.ones(len(t), dtype=int)
    index = np.arange(len(t), dtype=np.float64)
    t0 = t[0]

    fit = _line_fit(index[starts], t[starts] - t0)
    if len(starts) >= 4 * 32 and fit["b"] > 0:
        losses = find_losses(index[starts], fit["resid"], k, 1.0 / fit["b"])
    else:  # too short to see lasting steps
        losses = pd.DataFrame(columns=["packet", "index", "step_ms", "step_packets",
                                       "missing_samples"])
    if len(losses):
        shift = np.zeros(len(t))
        np.add.at(shift, losses["index"].to_numpy(), losses["missing_samples"].to_numpy())
        index += np.cumsum(shift)
        fit = _line_fit(index[starts], t[starts] - t0)

    a, b = fit["a"], fit["b"]
    time_fitted = t0 + a + b * index
    # uncertainty from ~1 s block means (see _block_fit)
    unc = _block_fit(index[starts], t[starts] - t0, block)
    se_b = unc["sigma"] / np.sqrt(unc["sxx"])
    se_line = unc["sigma"] * np.sqrt(1.0 / unc["n"] + (index - unc["x_mean"]) ** 2 / unc["sxx"])
    fs_fit = 1.0 / b
    return {
        "time_fitted": time_fitted,
        "fs_fit": fs_fit,
        "fs_ci95": Z95 * se_b / b**2,
        "drift_ppm": (fs_fit / fs_nominal - 1.0) * 1e6,
        "fit_error_ms": Z95 * se_line * 1e3,
        "k": k,
        "packet_starts": starts,
        "packet_lengths": lengths,
        "packet_time": t[starts],
        "packet_index": index[starts],
        "jitter_ms": (t[starts] - time_fitted[starts]) * 1e3,
        "raw_jitter_ms": (t - time_fitted) * 1e3,
        "losses": losses,
        "index": index,
    }
