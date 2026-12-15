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
from scipy.signal import fftconvolve

#: Frequency bands [Hz] for band courses.
BANDS = {"theta": (4.0, 7.0), "alpha": (8.0, 12.0), "beta": (13.0, 30.0)}


def default_freqs(fmin: float = 3.0, fmax: float = 40.0, n: int = 30) -> np.ndarray:
    """Log-spaced frequencies: equal resolution relative to f."""
    return np.geomspace(fmin, fmax, n)


def n_cycles(freqs: np.ndarray, n_min: float = 3.0) -> np.ndarray:
    """Cycles per wavelet, n_f = 3 · sqrt(f / 3 Hz): 3 cycles at 3 Hz, ≈ 11 at 40 Hz.

    Few cycles at low f keep the time resolution usable (σ_t ≈ 160 ms at 3 Hz),
    more cycles at high f give a narrower frequency band (σ_f ≈ 3.6 Hz at 40 Hz).
    """
    return n_min * np.sqrt(np.asarray(freqs) / freqs[0])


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
