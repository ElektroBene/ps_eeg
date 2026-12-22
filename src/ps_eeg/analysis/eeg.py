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

#: Limits of the Muse S raw signal (µV); samples at or beyond them are clipped.
ADC_LOW_UV, ADC_HIGH_UV = 0.0, 1449.0
#: Largest share of clipped raw samples an epoch may contain (per channel).
MAX_CLIPPED = 0.01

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


def _readable(paths, reader, kind):
    """{path: reader(path)} for the files that can be read; hidden files are ignored."""
    out = {}
    for p in map(Path, paths):
        if p.name.startswith("."):
            continue
        try:
            out[p] = reader(p)
        except (ValueError, KeyError, UnicodeDecodeError, pd.errors.ParserError) as err:
            warnings.warn(f"skipped {p.name}: not readable as {kind} ({err})", stacklevel=4)
    return out


def _onset_span(log: pd.DataFrame) -> tuple[float, float] | None:
    onsets = log.loc[log["event"].eq("stimulus_onset"), "event_time_unix"].dropna()
    return None if onsets.empty else (float(onsets.min()), float(onsets.max()))


def _pair(logs: dict, spans: dict, margin_s: float) -> pd.DataFrame:
    rows = []
    for ev_path, log in logs.items():
        span = _onset_span(log)
        if span is None:
            warnings.warn(f"skipped {ev_path.name}: no stimulus onsets", stacklevel=3)
            continue
        eeg = next((p for p, (a, b) in spans.items() if a <= span[0] - margin_s and b >= span[1] + margin_s), None)
        rows.append({"run": ev_path.stem, "events": ev_path, "eeg": eeg, "start_unix": span[0], "end_unix": span[1]})
    runs = pd.DataFrame(rows, columns=["run", "events", "eeg", "start_unix", "end_unix"])
    return runs.sort_values("start_unix", kind="stable").reset_index(drop=True)


def pair_runs(event_files: list[Path], eeg_files: list[Path], margin_s: float = 1.0) -> pd.DataFrame:
    """Match every event log to the Muse CSV that covers all of its onsets.

    Returns ``run``, ``events``, ``eeg`` (None if no recording covers the run),
    ``start_unix``/``end_unix`` (first/last onset), sorted by time.
    Hidden files (``._*.csv`` from macOS on external drives) are ignored; files that
    are not a readable event log or Muse CSV are skipped with a warning that names
    them, so one stray file does not stop the analysis.
    """
    return _pair(_readable(event_files, load_event_log, "event log"),
                 _readable(eeg_files, _span, "Muse EEG CSV"), margin_s)


def _utc_day(t: float) -> str:
    return pd.Timestamp(t, unit="s", tz="UTC").strftime("%Y-%m-%d")


def find_runs(date: str | None = None, events_dir: Path | None = None, eeg_dir: Path | None = None,
              margin_s: float = 1.0) -> pd.DataFrame:
    """All runs of one day with their Muse recording, wherever the files are stored.

    Searches *every* CSV below ``events_dir`` (default ``data/events``) and ``eeg_dir``
    (default ``data/eeg``), in any subfolder, so day folders (``data/events/2026-11-30/``),
    files directly in ``data/events/`` and old (``experiment_20261130T140517_…``) or new
    (``experiment_2026-11-30_14-05-20_…``) file names all work. The day is taken from the
    time stamps *inside* the files (UTC date of the first stimulus onset), not from folder
    or file names. ``date=None`` keeps all days.

    Returns the table of :func:`pair_runs`. ``runs.attrs`` keeps what is needed to explain
    a missing recording (see :func:`require_eeg`).
    """
    from ps_eeg.common.config import EEG_DIR, EVENTS_DIR
    from ps_eeg.common.loading import list_csv

    events_dir, eeg_dir = Path(events_dir or EVENTS_DIR), Path(eeg_dir or EEG_DIR)
    logs = _readable(list_csv(events_dir) if events_dir.is_dir() else [], load_event_log, "event log")
    days = {p: _utc_day(sp[0]) for p, sp in ((p, _onset_span(log)) for p, log in logs.items()) if sp}
    selected = {p: log for p, log in logs.items() if p in days and (date is None or days[p] == date)}
    spans = _readable(list_csv(eeg_dir) if eeg_dir.is_dir() else [], _span, "Muse EEG CSV")
    runs = _pair(selected, spans, margin_s)
    runs.attrs.update(date=date, events_dir=str(events_dir), eeg_dir=str(eeg_dir),
                      log_days=sorted(set(days.values())), eeg_spans={p.name: sp for p, sp in spans.items()})
    return runs


def require_eeg(runs: pd.DataFrame, margin: float = 1.0) -> pd.DataFrame:
    """Runs that have a recording; if there is none, stop with an explanation of why.

    The message says which logs were found for the day, which recordings exist on that
    day and how they relate in time to the runs (e.g. recording started after the first
    onset), so the cause (wrong ``DATE``, files in another folder, recording too short)
    can be seen directly.
    """
    with_eeg = runs.loc[runs["eeg"].notna()]
    if not with_eeg.empty:
        return with_eeg
    a = runs.attrs
    date = a.get("date")
    lines = [f"No run with a matching EEG recording for DATE = {date!r}."]
    if runs.empty:
        lines.append(f"No event log with stimulus onsets on that day below {a.get('events_dir')}.")
        if a.get("log_days"):
            lines.append("Days with event logs: " + ", ".join(a["log_days"]))
        lines.append("Check DATE (UTC date of the run) and that the experiment_*.csv files are in data/events/.")
        raise RuntimeError("\n".join(lines))
    fmt = lambda t: pd.Timestamp(t, unit="s", tz="UTC").strftime("%H:%M:%S")
    lines.append(f"{len(runs)} event logs found, but no Muse CSV below {a.get('eeg_dir')} covers any of them "
                 "(from 1 s before the first to 1 s after the last onset).")
    day_rec = {n: sp for n, sp in a.get("eeg_spans", {}).items()
               if date is None or _utc_day(sp[0]) == date or _utc_day(sp[1]) == date}
    if not a.get("eeg_spans"):
        lines.append("No readable Muse CSV was found at all: put the MuseS-*.csv files into data/eeg/ (any subfolder).")
    elif not day_rec:
        days = sorted({_utc_day(sp[0]) for sp in a["eeg_spans"].values()})
        lines.append("No recording on that day. Days with recordings: " + ", ".join(days))
    else:
        lines.append("Runs (UTC) and the recording that overlaps them most:")
        for _, r in runs.iterrows():
            best, overlap = None, 0.0
            for n, (s0, s1) in day_rec.items():
                ov = min(s1, r["end_unix"]) - max(s0, r["start_unix"])
                if ov > overlap:
                    best, overlap = n, ov
            if best is None:
                lines.append(f"  {r['run']}: {fmt(r['start_unix'])}–{fmt(r['end_unix'])}  no overlapping recording")
            else:
                s0, s1 = day_rec[best]
                lead, tail = r["start_unix"] - s0, s1 - r["end_unix"]
                problems = ([f"starts {-lead:.1f} s after the first onset"] if lead < margin else []) + \
                           ([f"ends {-tail:.1f} s before the last onset"] if tail < margin else [])
                lines.append(f"  {r['run']}: {fmt(r['start_unix'])}–{fmt(r['end_unix'])}  {best} "
                             f"{fmt(s0)}–{fmt(s1)}: recording {' and '.join(problems)}")
    raise RuntimeError("\n".join(lines))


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


def clip_fraction(path: Path, events_unix: np.ndarray, tmin: float, tmax: float,
                  low_uv: float = ADC_LOW_UV, high_uv: float = ADC_HIGH_UV) -> np.ndarray:
    """Share of clipped raw samples per epoch and channel (trials × channels), 0…1.

    With bad electrode contact the mains hum drives the amplifier to its limits
    (0 / 1450 µV) and the EEG in between is lost. After the notch and band-pass such an
    epoch looks small and clean, so the peak-to-peak test in :func:`reject` does *not*
    find it; it has to be checked on the raw signal. Epochs outside the recording are NaN.
    """
    raw = load_muse_eeg(path)
    t = raw["time_fitted"].to_numpy()
    x = raw[list(CHANNELS)].to_numpy()
    clipped = ((x <= low_uv) | (x >= high_uv)).astype(float)
    _, ep = epochs(t, clipped, (len(t) - 1) / (t[-1] - t[0]), events_unix, tmin, tmax)
    return ep.mean(axis=-1)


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


# ------------------------------------------------------- latency per run, steady state

def peak_latency(ep: np.ndarray, times: np.ndarray, channels: list[int],
                 window: tuple[float, float]) -> float:
    """Latency (s) of the largest positive value of the ERP, averaged over ``channels``."""
    m = (times >= window[0]) & (times <= window[1])
    return float(times[m][np.argmax(np.nanmean(np.nanmean(ep[:, channels], axis=0), axis=0)[m])])


def peak_latency_ci(ep: np.ndarray, times: np.ndarray, channels: list[int], window: tuple[float, float],
                    n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95 % bootstrap interval (trials resampled) of :func:`peak_latency`."""
    rng = np.random.default_rng(seed)
    b = [peak_latency(ep[rng.integers(0, len(ep), len(ep))], times, channels, window) for _ in range(n_boot)]
    lo, hi = np.percentile(b, [2.5, 97.5])
    return float(lo), float(hi)


def harmonic_snr(t: np.ndarray, x: np.ndarray, fs: float, onsets_unix: np.ndarray, period_s: float,
                 harmonics: tuple[int, ...], cycles: int = 20) -> np.ndarray:
    """Steady-state response: power at multiples of the stimulus rate / power beside them.

    Segments of ``cycles`` stimulus periods, each starting at a stimulus, are averaged in the
    time domain (keeps what is locked to the stimulation) and Fourier transformed with a Hann
    window. The SNR of harmonic h is the power at h/period_s divided by the mean power of 6
    neighbouring bins on each side (3…8 bins away). Expected value 1 without a response. A
    constant delay of a recording only turns the phase, so the SNR does not depend on it.
    Returns (harmonics, channels).
    """
    n = int(round(cycles * period_s * fs))
    starts = np.searchsorted(t, np.asarray(onsets_unix)[:-cycles:cycles])
    seg = np.mean([x[i:i + n] for i in starts if i + n <= len(x)], axis=0)
    p = np.abs(np.fft.rfft((seg - seg.mean(axis=0)) * np.hanning(n)[:, None], axis=0)) ** 2
    f = np.fft.rfftfreq(n, 1 / fs)
    out = []
    for h in harmonics:
        i = int(np.argmin(np.abs(f - h / period_s)))
        beside = np.r_[i - 8:i - 2, i + 3:i + 9]
        out.append(p[i] / p[beside[beside > 0]].mean(axis=0))
    return np.array(out)
