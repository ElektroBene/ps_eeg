"""Time-frequency analysis: Morlet wavelets, ERSP and cluster tests.

Notation: e_k(t) epoch of trial k (one channel), f frequency, t time after the event.

- complex Morlet wavelet  w_f(t) = A · exp(2πi f t) · exp(−t² / 2σ_t²),  σ_t = n_f / (2π f)
  (n_f cycles; frequency resolution σ_f = f / n_f)
- power                   P_k(f, t) = |(e_k * w_f)(t)|²
- single-trial dB change  d_k(f, t) = 10·log10 P_k(f, t) − mean_{t∈baseline} 10·log10 P_k(f, t)
- ERSP                    ERSP(f, t) = mean_k d_k(f, t)   [dB]

The baseline is removed per trial in the log domain (single-trial baseline,
Grandchamp & Delorme 2011). Unlike 10·log10(mean P / mean B) this is not
dominated by single trials with very high power, and without an effect
d_k has mean 0, so it can be tested directly against 0.
0 dB = same power as before the stimulus, +3 dB = doubled (synchronisation, ERS),
−3 dB = halved (desynchronisation, ERD).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage, stats
from scipy.signal import butter, fftconvolve, hilbert, sosfiltfilt

#: Frequency bands [Hz] for band courses.
BANDS = {"theta": (4.0, 7.0), "alpha": (8.0, 12.0), "beta": (13.0, 30.0)}
#: Low gamma, used as indicator of muscle activity (EMG is broadband and strongest above ~25 Hz).
GAMMA = (30.0, 40.0)


def default_freqs(fmin: float = 3.0, fmax: float = 40.0, n: int = 30) -> np.ndarray:
    """Log-spaced frequencies: equal resolution relative to f."""
    return np.geomspace(fmin, fmax, n)


def n_cycles(freqs: np.ndarray, n_min: float = 3.0, f_ref: float = 3.0) -> np.ndarray:
    """Cycles per wavelet, n_f = 3 · sqrt(f / 3 Hz): 3 cycles at 3 Hz, ≈ 11 at 40 Hz.

    Few cycles at low f keep the time resolution usable (σ_t ≈ 160 ms at 3 Hz),
    more cycles at high f give a narrower frequency band (σ_f ≈ 3.6 Hz at 40 Hz).
    """
    return n_min * np.sqrt(np.asarray(freqs, float) / f_ref)


def resolution(freqs: np.ndarray, cycles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Time and frequency resolution (1 σ) of each wavelet: σ_t [s], σ_f [Hz]."""
    sigma_t = cycles / (2 * np.pi * freqs)
    return sigma_t, 1 / (2 * np.pi * sigma_t)


def morlet_power(ep: np.ndarray, fs: float, freqs: np.ndarray, cycles: np.ndarray) -> np.ndarray:
    """Wavelet power of every epoch: (trials, channels, times) → (trials, channels, freqs, times).

    Wavelets are normalised to unit energy (Σ|w|² = 1), so a sine of amplitude a
    gives about the same power at every frequency. Rejected (NaN) epochs stay NaN.
    """
    x = np.nan_to_num(ep)
    out = np.empty(ep.shape[:2] + (len(freqs), ep.shape[-1]), dtype=np.float32)
    for i, (f, n) in enumerate(zip(freqs, cycles)):
        sigma_t = n / (2 * np.pi * f)
        t = np.arange(-3.5 * sigma_t, 3.5 * sigma_t, 1 / fs)
        w = np.exp(2j * np.pi * f * t) * np.exp(-t ** 2 / (2 * sigma_t ** 2))
        w /= np.sqrt(np.sum(np.abs(w) ** 2))
        out[:, :, i] = np.abs(fftconvolve(x, w[None, None], mode="same", axes=-1)) ** 2
    out[~np.isfinite(ep[..., 0])] = np.nan
    return out


def single_trial_db(power: np.ndarray, times: np.ndarray, window: tuple[float, float]) -> np.ndarray:
    """d_k(f, t) in dB relative to the trial's own baseline → (trials, channels, freqs, times)."""
    logp = 10 * np.log10(power)
    m = (times >= window[0]) & (times < window[1])
    return logp - logp[..., m].mean(axis=-1, keepdims=True)


def ersp(db: np.ndarray) -> np.ndarray:
    """ERSP = mean over clean trials of d_k → (channels, freqs, times)."""
    return np.nanmean(db, axis=0)


def band_course(db: np.ndarray, freqs: np.ndarray, band: tuple[float, float]) -> np.ndarray:
    """Mean single-trial dB inside a band: (trials, ch, freqs, times) → (trials, ch, times)."""
    m = (freqs >= band[0]) & (freqs <= band[1])
    return np.nanmean(db[:, :, m], axis=2)


def cluster_test_nd(a: np.ndarray, b: np.ndarray | None = None, n_perm: int = 1000,
                    alpha: float = 0.05, seed: int = 0) -> tuple[np.ndarray, list[dict]]:
    """Cluster permutation test over time (1-D) or time × frequency (2-D) for one channel.

    - one sample (b is None): is mean_k d_k ≠ 0, i.e. power differs from the baseline?
      Null: random sign flips of whole trials (a trial without effect is as likely
      +d as −d).
    - two samples: do conditions a and b differ? Null: shuffled condition labels.
    Points with |t| > t_crit (two-sided p < alpha) form clusters of neighbours,
    cluster mass = Σ t; p = share of permutations whose largest |mass| ≥ |mass|.
    Returns the boolean mask of significant points (p < 0.05) and all clusters.
    """
    a = a[np.isfinite(a.reshape(len(a), -1)[:, 0])]
    rng = np.random.default_rng(seed)
    if b is None:
        if len(a) < 3:
            return np.zeros(a.shape[1:], bool), []
        df = len(a) - 1
        tstat = lambda x: stats.ttest_1samp(x, 0, axis=0).statistic
        data = a

        def shuffled():
            return tstat(data * rng.choice([-1.0, 1.0], len(data)).reshape((-1,) + (1,) * (data.ndim - 1)))
    else:
        b = b[np.isfinite(b.reshape(len(b), -1)[:, 0])]
        if len(a) < 3 or len(b) < 3:
            return np.zeros(a.shape[1:], bool), []
        df = len(a) + len(b) - 2
        tstat = lambda x, y: stats.ttest_ind(x, y, axis=0, equal_var=False).statistic
        pooled, na = np.concatenate([a, b]), len(a)

        def shuffled():
            p = rng.permutation(len(pooled))
            return tstat(pooled[p[:na]], pooled[p[na:]])

    t_crit = stats.t.ppf(1 - alpha / 2, df)

    def clusters(t):
        out = []
        for sign in (1, -1):
            labels, n = ndimage.label(sign * t > t_crit)
            for i in range(1, n + 1):
                region = labels == i
                out.append((region, t[region].sum()))
        return out

    t_obs = tstat(a) if b is None else tstat(a, b)
    observed = clusters(t_obs)
    mask = np.zeros(t_obs.shape, bool)
    if not observed:
        return mask, []
    null = np.array([max((abs(m) for _, m in clusters(shuffled())), default=0.0) for _ in range(n_perm)])
    result = []
    for region, mass in observed:
        p = (np.sum(null >= abs(mass)) + 1) / (n_perm + 1)
        result.append({"mask": region, "mass": mass, "p": p})
        if p < 0.05:
            mask |= region
    return mask, result


def realign(x: np.ndarray, times: np.ndarray, shift_s: np.ndarray, tmin: float, tmax: float):
    """Re-cut stimulus-locked data (trials, …, times) around a later event per trial.

    Trial k is read at stimulus time shift_s[k] + τ for τ ∈ [tmin, tmax], e.g. the
    reaction time to get response-locked maps. Because the wavelet power was
    computed on the long stimulus-locked epoch, the new window has no filter
    edges and keeps the pre-stimulus baseline of its own trial.
    Returns ``(new_times, y)``; parts outside the epoch are NaN.
    """
    dt = times[1] - times[0]
    lags = np.arange(round(tmin / dt), round(tmax / dt) + 1)
    y = np.full(x.shape[:-1] + (len(lags),), np.nan, dtype=float)
    for k, s in enumerate(shift_s):
        if not np.isfinite(s):
            continue
        idx = np.argmin(np.abs(times - s)) + lags
        ok = (idx >= 0) & (idx < len(times))
        y[k][..., ok] = x[k][..., idx[ok]]
    return lags * dt, y


# ------------------------------------------------------------------ ERD / ERS (%)

def band_power(ep: np.ndarray, fs: float, band: tuple[float, float], smooth_s: float = 0.2) -> np.ndarray:
    """Instantaneous band power per trial (Pfurtscheller & Lopes da Silva 1999).

    1. zero-phase Butterworth band-pass (order 4) of every epoch,
    2. squared envelope |hilbert(x)|² (= power, smoother than x² alone),
    3. moving average over ``smooth_s`` (200 ms) to reduce the variance.
    (trials, channels, times) → same shape, µV². Rejected (NaN) epochs stay NaN.
    """
    sos = butter(4, band, "bandpass", fs=fs, output="sos")
    x = sosfiltfilt(sos, np.nan_to_num(ep), axis=-1)
    p = np.abs(hilbert(x, axis=-1)) ** 2
    n = max(1, int(round(smooth_s * fs)))
    p = ndimage.uniform_filter1d(p, n, axis=-1, mode="nearest")
    p[~np.isfinite(ep[..., 0])] = np.nan
    return p


def erd_ers(power: np.ndarray, times: np.ndarray, reference: tuple[float, float],
            ref_power: np.ndarray | None = None, ref_times: np.ndarray | None = None) -> np.ndarray:
    """ERD/ERS in percent: 100 · (A(t) − R) / R → (channels, times).

    A(t) = mean band power over trials, R = mean of A in the reference window.
    Negative = ERD (desynchronisation, less power), positive = ERS (more power).
    The trial average is taken first (classic definition), so −50 % means the
    average power is halved. For re-cut data (e.g. response-locked) whose time axis
    does not contain the reference, pass the stimulus-locked power of the same trials
    as ``ref_power`` with its ``ref_times``.
    """
    a = np.nanmean(power, axis=0)
    rp, rt = (power, times) if ref_power is None else (ref_power, ref_times)
    m = (rt >= reference[0]) & (rt < reference[1])
    r = np.nanmean(rp[..., m], axis=(0, -1))[:, None]
    return 100 * (a - r) / r


def erd_ers_bootstrap(power: np.ndarray, times: np.ndarray, reference: tuple[float, float],
                      n_boot: int = 1000, seed: int = 0, ref_power: np.ndarray | None = None,
                      ref_times: np.ndarray | None = None) -> np.ndarray:
    """ERD/ERS curves of trial-resampled data → (n_boot, channels, times).

    Each channel is resampled from its own clean trials (the same trials for
    ``ref_power``). Percentiles give the 95 % interval, the peak of every curve
    the uncertainty of peak value and latency.
    """
    rng = np.random.default_rng(seed)
    ref = power if ref_power is None else ref_power
    out = np.full((n_boot,) + power.shape[1:], np.nan)
    for c in range(power.shape[1]):
        good = np.flatnonzero(np.isfinite(ref[:, c, 0]))
        if len(good) < 2:
            continue
        for b in range(n_boot):
            k = good[rng.integers(0, len(good), len(good))]
            out[b, c] = erd_ers(power[k][:, [c]], times, reference,
                                None if ref_power is None else ref_power[k][:, [c]], ref_times)[0]
    return out


def erd_ers_peaks(curve: np.ndarray, boot: np.ndarray, times: np.ndarray,
                  window: tuple[float, float] = (0.0, 1.0)) -> list[dict]:
    """Strongest ERD (minimum) and ERS (maximum) per channel inside ``window``.

    Value [%] and latency [ms] with 95 % bootstrap intervals (peak searched in each
    bootstrap curve). A peak whose value interval includes 0 is not distinguishable
    from no change.
    """
    from ps_eeg.analysis.eeg import CHANNELS

    m = (times >= window[0]) & (times <= window[1])
    rows = []
    for c, ch in enumerate(CHANNELS.values()):
        for kind, pick in [("ERD", np.argmin), ("ERS", np.argmax)]:
            if not np.isfinite(curve[c, m]).any():
                continue
            i = pick(curve[c, m])
            valid = boot[:, c, m][np.isfinite(boot[:, c, m]).all(axis=1)]
            bi = pick(valid, axis=1)
            bv = valid[np.arange(len(valid)), bi]
            rows.append({"channel": ch, "type": kind, "peak_%": curve[c, m][i],
                         "peak_ci_low": np.percentile(bv, 2.5), "peak_ci_high": np.percentile(bv, 97.5),
                         "latency_ms": times[m][i] * 1e3,
                         "lat_ci_low": np.percentile(times[m][bi], 2.5) * 1e3,
                         "lat_ci_high": np.percentile(times[m][bi], 97.5) * 1e3})
    return rows
