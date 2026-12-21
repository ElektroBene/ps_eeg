"""ERP processing: pairing runs, filtering, epochs, artefact rejection, statistics.

Notation used below: x_c(t) is the continuous signal of channel c,
t_k the onset of trial k, e_kc(τ) = x_c(t_k + τ) the epoch at latency τ,
K the number of (clean) trials.

- ERP:            ERP_c(τ) = 1/K · Σ_k e_kc(τ)
- baseline:       e_kc(τ) ← e_kc(τ) − mean_{τ∈[−200,0) ms} e_kc(τ)
- noise estimate: ± average  1/K · Σ_k (−1)^k e_kc(τ)  (stimulus-locked part cancels,
                  noise of the same size as in the ERP remains)
- difference:     D_c(τ) = ERP_c^A(τ) − ERP_c^B(τ)
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import butter, iirnotch, sosfiltfilt, filtfilt

from ps_eeg.common.loading import load_event_log, load_muse_eeg
from ps_eeg.common.timing.synchronization import NOMINAL_FS

#: Muse S electrode order in the CSV (ch1…ch4).
CHANNELS = {"ch1": "TP9", "ch2": "AF7", "ch3": "AF8", "ch4": "TP10"}

#: Latency windows (s) and expected polarity (−1 negative, +1 positive peak).
COMPONENTS = {
    "N1": ((0.08, 0.15), -1),
    "P2": ((0.15, 0.25), +1),
    "N2": ((0.20, 0.35), -1),
    "P3": ((0.30, 0.60), +1),
}

#: Pattern-reversal VEP (ISCEV standard, occipital Oz): N75, P100, N135.
#: The Muse has no occipital electrode; at AF7/AF8/TP9/TP10 against the Fpz reference
#: the VEP is small and may appear with inverted polarity, so read |amplitude| as well.
VEP_COMPONENTS = {
    "N75": ((0.060, 0.090), -1),
    "P100": ((0.090, 0.130), +1),
    "N135": ((0.130, 0.180), -1),
}

#: Component windows used for each experiment variant.
PARADIGM_COMPONENTS = {"checkerboard": VEP_COMPONENTS}


def stimulus_period(onsets_unix: np.ndarray, max_spread_s: float = 0.02) -> float | None:
    """Regular stimulus interval (s) if the onsets come at a fixed rate, else None.

    The median interval of a run is returned when 90 % of the intervals lie within
    ±``max_spread_s`` of it (checkerboard: 500 ms ± 1 frame at 60 Hz; black/white:
    5 s). Variable intervals (traffic signs: 3–5 s) give None. Used to mark the
    following stimuli on the time axis of epochs that are longer than one interval.
    """
    d = np.diff(np.sort(np.asarray(onsets_unix, float)))
    if len(d) < 2:
        return None
    med = float(np.median(d))
    return med if np.mean(np.abs(d - med) <= max_spread_s) >= 0.9 else None


# --------------------------------------------------------------------------- runs

def _span(path: Path) -> tuple[float, float]:
    t = pd.read_csv(path, usecols=["Timestamp"])["Timestamp"].to_numpy() / 1e6
    return float(t[0]), float(t[-1])


def pair_runs(event_files: list[Path], eeg_files: list[Path], margin_s: float = 1.0) -> pd.DataFrame:
    """Match every event log to the Muse CSV that covers all of its onsets.

    Returns ``run``, ``events``, ``eeg`` (None if no recording covers the run).
    Hidden files (``._*.csv`` from macOS on external drives) are ignored; files that
    are not a readable event log or Muse CSV are skipped with a warning that names
    them, so one stray file does not stop the analysis.
    """
    def readable(paths, reader, kind):
        out = {}
        for p in map(Path, paths):
            if p.name.startswith("."):
                continue
            try:
                out[p] = reader(p)
            except (ValueError, KeyError, UnicodeDecodeError, pd.errors.ParserError) as err:
                warnings.warn(f"skipped {p.name}: not readable as {kind} ({err})", stacklevel=3)
        return out

    spans = readable(eeg_files, _span, "Muse EEG CSV")
    logs = readable(event_files, load_event_log, "event log")
    rows = []
    for ev_path, log in logs.items():
        onsets = log.loc[log["event"].eq("stimulus_onset"), "event_time_unix"]
        if onsets.empty:
            warnings.warn(f"skipped {ev_path.name}: no stimulus onsets", stacklevel=2)
            continue
        eeg = next((p for p, (a, b) in spans.items()
                    if a <= onsets.min() - margin_s and b >= onsets.max() + margin_s), None)
        rows.append({"run": ev_path.stem, "events": ev_path, "eeg": eeg})
    return pd.DataFrame(rows, columns=["run", "events", "eeg"])


# --------------------------------------------------------------------- filtering

def aliased_mains(fs: float, mains: float = 50.0, harmonics: tuple[int, ...] = (5,)) -> list[float]:
    """Frequencies at which mains harmonics appear after sampling at ``fs``.

    A harmonic f = h·mains above the Nyquist frequency folds back to
    f_alias = |f − round(f / fs)·fs|. The 5th harmonic (250 Hz) sampled at
    fs ≈ 256.5 Hz lands at fs − 250 ≈ 6.5 Hz, in the theta band, and is
    clearly visible at TP9/TP10 (bad contact → large mains pickup).
    """
    return [abs(h * mains - round(h * mains / fs) * fs) for h in harmonics]


def filter_eeg(x: np.ndarray, fs: float, band: tuple[float, float] = (0.1, 30.0),
               notch: tuple[float, ...] = (50.0, 100.0), alias_notch: bool = True) -> np.ndarray:
    """Zero-phase filter the continuous signal (samples × channels).

    1. Notch at the mains frequency and harmonic (Q = 30, ~1.7 Hz wide) and,
       with ``alias_notch``, at the aliased 5th mains harmonic (fs − 250 Hz,
       Q = 8, ~0.8 Hz wide), see :func:`aliased_mains`.
    2. Butterworth band-pass, high-pass order 2 (12 dB/oct, keeps slow ERP parts),
       low-pass order 4. Applied forward and backward (``sosfiltfilt``), so the
       phase shift is zero and peak latencies are not delayed.
    """
    y = np.asarray(x, float) - np.mean(x, axis=0)
    for f0 in notch:
        if f0 < fs / 2:
            b, a = iirnotch(f0, Q=30, fs=fs)
            y = filtfilt(b, a, y, axis=0)
    for f0 in aliased_mains(fs) if alias_notch else []:
        if 1.0 < f0 < band[1]:
            b, a = iirnotch(f0, Q=8, fs=fs)
            y = filtfilt(b, a, y, axis=0)
    hp = butter(2, band[0], "highpass", fs=fs, output="sos")
    lp = butter(4, band[1], "lowpass", fs=fs, output="sos")
    pad = min(len(y) - 1, int(10 * fs))
    return sosfiltfilt(lp, sosfiltfilt(hp, y, axis=0, padlen=pad), axis=0, padlen=pad)


def load_filtered(path: Path, **filter_kwargs) -> tuple[np.ndarray, np.ndarray, float]:
    """Load a Muse CSV and filter it. Returns ``(time_fitted, x, fs)``, x in µV."""
    eeg = load_muse_eeg(path)
    t = eeg["time_fitted"].to_numpy()
    fs = (len(t) - 1) / (t[-1] - t[0])
    x = filter_eeg(eeg[list(CHANNELS)].to_numpy(), fs, **filter_kwargs)
    return t, x, fs


# ------------------------------------------------------------------------ epochs

def epochs(t: np.ndarray, x: np.ndarray, fs: float, events_unix: np.ndarray,
           tmin: float, tmax: float) -> tuple[np.ndarray, np.ndarray]:
    """Cut epochs around event times.

    The event is put on the nearest sample n_k = argmin |t_n − t_k| (error ≤ ½ sample
    = 2 ms); the epoch covers samples n_k + round(tmin·fs) … n_k + round(tmax·fs).
    Returns ``(times, ep)`` with ep of shape (trials, channels, times); epochs that
    do not fit into the recording are NaN.

    The number of samples is fixed by the nominal 256 Hz, so epochs of recordings
    with slightly different fitted rates can be stacked; their sample times differ
    by < 0.25 % of τ (≤ 2 ms at τ = 0.8 s, ≤ 5 ms at 2 s).
    """
    lags = round(tmin * fs) + np.arange(round((tmax - tmin) * NOMINAL_FS) + 1)
    idx = np.searchsorted(t, events_unix)
    idx = np.clip(idx, 1, len(t) - 1)
    idx -= (events_unix - t[idx - 1]) < (t[idx] - events_unix)  # nearest sample
    ep = np.full((len(events_unix), x.shape[1], len(lags)), np.nan)
    for k, n in enumerate(idx):
        if np.isfinite(events_unix[k]) and n + lags[0] >= 0 and n + lags[-1] < len(t):
            ep[k] = x[n + lags].T
    return lags / fs, ep


def baseline(ep: np.ndarray, times: np.ndarray, window: tuple[float, float] = (-0.2, 0.0)) -> np.ndarray:
    """Subtract the mean of ``window`` per trial and channel."""
    m = (times >= window[0]) & (times < window[1])
    return ep - ep[..., m].mean(axis=-1, keepdims=True)


def reject(ep: np.ndarray, threshold_uv: float = 100.0) -> np.ndarray:
    """Artefact mask (trials × channels): True = keep.

    A trial is dropped *per channel* if its peak-to-peak amplitude
    max_τ e(τ) − min_τ e(τ) exceeds ``threshold_uv`` (blinks, movement, bad contact).
    Per channel, so a noisy temporal electrode does not remove frontal trials.
    """
    with warnings.catch_warnings():          # all-NaN epochs (outside the recording) → dropped below
        warnings.simplefilter("ignore", RuntimeWarning)
        ptp = np.nanmax(ep, axis=-1) - np.nanmin(ep, axis=-1)
    return np.isfinite(ptp) & (ptp <= threshold_uv)


def masked(ep: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Copy of ``ep`` with rejected trial/channel pairs set to NaN."""
    out = ep.copy()
    out[~keep] = np.nan
    return out


# -------------------------------------------------------------------- statistics

def erp(ep: np.ndarray) -> np.ndarray:
    """Average over trials, ignoring rejected (NaN) epochs → (channels, times)."""
    return np.nanmean(ep, axis=0)


def bootstrap_ci(ep: np.ndarray, n_boot: int = 2000, ci: float = 95, seed: int = 0) -> np.ndarray:
    """Percentile bootstrap CI of the ERP: resample trials with replacement.

    Returns (2, channels, times) with the lower and upper bound.
    """
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot,) + ep.shape[1:])
    for b in range(n_boot):
        out[b] = np.nanmean(ep[rng.integers(0, len(ep), len(ep))], axis=0)
    q = (100 - ci) / 2
    return np.nanpercentile(out, [q, 100 - q], axis=0)


def plus_minus(ep: np.ndarray) -> np.ndarray:
    """± average: alternate signs over the clean trials → residual noise (channels, times)."""
    out = np.empty(ep.shape[1:])
    for c in range(ep.shape[1]):
        e = ep[:, c][np.isfinite(ep[:, c, 0])]
        sign = np.where(np.arange(len(e)) % 2 == 0, 1.0, -1.0)
        out[c] = (sign[:, None] * e).mean(axis=0) if len(e) > 1 else np.nan
    return out


def _welch_t(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return stats.ttest_ind(a, b, axis=0, equal_var=False, nan_policy="omit").statistic


def cluster_test(a: np.ndarray, b: np.ndarray, n_perm: int = 2000, alpha: float = 0.05,
                 seed: int = 0) -> list[dict]:
    """Cluster-based permutation test (Maris & Oostenveld 2007) for one channel.

    a, b: trials × times of two conditions. Steps:
    1. Welch t(τ) per time point; neighbouring points with |t| > t_crit (two-sided
       p < alpha) form clusters, cluster mass = Σ t(τ) inside.
    2. Shuffle the condition labels n_perm times, keep the largest |mass| each time.
    3. p = share of shuffles whose max |mass| ≥ |observed mass|.
    Controls the family-wise error over all time points.
    Returns a list of clusters with ``start``/``stop`` (sample index, stop exclusive),
    ``mass`` and ``p``.
    """
    a, b = a[np.isfinite(a[:, 0])], b[np.isfinite(b[:, 0])]
    if len(a) < 3 or len(b) < 3:
        return []
    t_crit = stats.t.ppf(1 - alpha / 2, len(a) + len(b) - 2)

    def clusters(t):
        out, start = [], None
        for i, above in enumerate(np.r_[np.abs(t) > t_crit, False]):
            if above and start is None:
                start = i
            elif not above and start is not None:
                out.append((start, i, t[start:i].sum()))
                start = None
        return out

    observed = clusters(_welch_t(a, b))
    if not observed:
        return []
    rng = np.random.default_rng(seed)
    pooled, na = np.vstack([a, b]), len(a)
    null = np.zeros(n_perm)
    for i in range(n_perm):
        p = rng.permutation(len(pooled))
        c = clusters(_welch_t(pooled[p[:na]], pooled[p[na:]]))
        null[i] = max((abs(m) for *_, m in c), default=0.0)
    return [{"start": s, "stop": e, "mass": m, "p": (np.sum(null >= abs(m)) + 1) / (n_perm + 1)}
            for s, e, m in observed]


def component_table(ep: np.ndarray, times: np.ndarray, n_boot: int = 1000, seed: int = 0,
                    components: dict | None = None) -> pd.DataFrame:
    """Mean amplitude and peak latency per component window and channel.

    - mean amplitude  A = mean_{τ∈window} ERP(τ)   (robust against noise)
    - peak latency    τ_peak = argmax_τ s·ERP(τ), s = expected polarity
    95 % CIs from the trial bootstrap (same resampling for A and τ_peak).
    ``components`` defaults to :data:`COMPONENTS` (N1…P3); use :data:`VEP_COMPONENTS`
    for the checkerboard.
    """
    rng = np.random.default_rng(seed)
    boots = [np.nanmean(ep[rng.integers(0, len(ep), len(ep))], axis=0) for _ in range(n_boot)]
    rows = []
    for name, ((lo, hi), sign) in (components or COMPONENTS).items():
        m = (times >= lo) & (times <= hi)
        for c, ch in enumerate(CHANNELS.values()):
            def measure(avg):
                seg = avg[c, m]
                return seg.mean(), times[m][np.argmax(sign * seg)] * 1e3
            amp, lat = measure(np.nanmean(ep, axis=0))
            ba, bl = np.array([measure(b) for b in boots]).T
            rows.append({"component": name, "channel": ch, "n_trials": int(np.isfinite(ep[:, c, 0]).sum()),
                         "mean_uV": amp, "mean_ci_low": np.percentile(ba, 2.5),
                         "mean_ci_high": np.percentile(ba, 97.5), "peak_ms": lat,
                         "peak_ci_low": np.percentile(bl, 2.5), "peak_ci_high": np.percentile(bl, 97.5)})
    return pd.DataFrame(rows)
