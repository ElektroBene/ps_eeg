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

import warnings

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


def morlet_transform(ep: np.ndarray, fs: float, freqs: np.ndarray, cycles: np.ndarray) -> np.ndarray:
    """Complex wavelet coefficients W_k(f, t) = (e_k * w_f)(t).

    (trials, channels, times) → (trials, channels, freqs, times), complex64.
    Wavelets are normalised to unit energy (Σ|w|² = 1). Rejected (NaN) epochs stay NaN.
    |W|² is the power (ERSP), W/|W| the phase (ITC).
    """
    x = np.nan_to_num(ep)
    out = np.empty(ep.shape[:2] + (len(freqs), ep.shape[-1]), dtype=np.complex64)
    for i, (f, n) in enumerate(zip(freqs, cycles)):
        sigma_t = n / (2 * np.pi * f)
        half = int(np.ceil(3.5 * sigma_t * fs))
        t = np.arange(-half, half + 1) / fs          # odd length, centred on t = 0 → no time shift
        w = np.exp(2j * np.pi * f * t) * np.exp(-t ** 2 / (2 * sigma_t ** 2))
        w /= np.sqrt(np.sum(np.abs(w) ** 2))
        out[:, :, i] = fftconvolve(x, w[None, None], mode="same", axes=-1)
    out[~np.isfinite(ep[..., 0])] = np.nan
    return out


def morlet_power(ep: np.ndarray, fs: float, freqs: np.ndarray, cycles: np.ndarray) -> np.ndarray:
    """Wavelet power |W|²: (trials, channels, times) → (trials, channels, freqs, times)."""
    return (np.abs(morlet_transform(ep, fs, freqs, cycles)) ** 2).astype(np.float32)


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
    with warnings.catch_warnings():          # rejected trials are all-NaN and stay NaN
        warnings.simplefilter("ignore", RuntimeWarning)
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
    shape = a.shape[1:]
    if b is None:
        if len(a) < 3:
            return np.zeros(shape, bool), []
        df = len(a) - 1
        t_obs = stats.ttest_1samp(a, 0, axis=0).statistic
        # random ±1 per trial, drawn in the same order as one call per permutation
        draws = (rng.choice([-1.0, 1.0], len(a)) for _ in range(n_perm))
        null_t = _sign_flip_t(a.reshape(len(a), -1), draws, n_perm)
    else:
        b = b[np.isfinite(b.reshape(len(b), -1)[:, 0])]
        if len(a) < 3 or len(b) < 3:
            return np.zeros(shape, bool), []
        df = len(a) + len(b) - 2
        t_obs = stats.ttest_ind(a, b, axis=0, equal_var=False).statistic
        pooled = np.concatenate([a, b]).reshape(len(a) + len(b), -1)
        draws = (rng.permutation(len(pooled))[:len(a)] for _ in range(n_perm))
        null_t = _shuffle_welch_t(pooled, len(a), draws, n_perm)

    t_crit = stats.t.ppf(1 - alpha / 2, df)

    def clusters(t):
        out = []
        for sign in (1, -1):
            labels, n = ndimage.label(sign * t > t_crit)
            for i in range(1, n + 1):
                region = labels == i
                out.append((region, t[region].sum()))
        return out

    observed = clusters(t_obs)
    mask = np.zeros(t_obs.shape, bool)
    if not observed:
        return mask, []
    null = np.array([max((abs(m) for _, m in clusters(t.reshape(shape))), default=0.0) for t in null_t])
    result = []
    for region, mass in observed:
        p = (np.sum(null >= abs(mass)) + 1) / (n_perm + 1)
        result.append({"mask": region, "mass": mass, "p": p})
        if p < 0.05:
            mask |= region
    return mask, result


# Permutation statistics as matrix products: a sign flip or a relabelling only changes the
# weights of the trials, so the sums Σ w_k x_k of all permutations are one product W @ X.
# This gives the same values as recomputing the test per permutation, but stays fast for
# the ~1600 reversals of the checkerboard runs. Permutations are processed in chunks.
_CHUNK = 64


def _chunks(draws, n_perm):
    batch = []
    for d in draws:
        batch.append(d)
        if len(batch) == _CHUNK:
            yield np.array(batch)
            batch = []
    if batch:
        yield np.array(batch)


def _sign_flip_t(x, draws, n_perm):
    """One-sample t of x (trials × points) for every row of ±1 weights → (n_perm, points)."""
    x = np.asarray(x, np.float64)                          # cast once, not per chunk
    n = len(x)
    sumsq = np.sum(x * x, axis=0)
    out = []
    for w in _chunks(draws, n_perm):
        mean = (w @ x) / n
        var = (sumsq - n * mean ** 2) / (n - 1)          # Σx² is unchanged by sign flips
        out.append(mean / np.sqrt(var / n))
    return np.concatenate(out)


def _shuffle_welch_t(x, na, draws, n_perm):
    """Welch t between the trials picked by each draw (indices of group a) and the rest."""
    x = np.asarray(x, np.float64)
    n, nb = len(x), len(x) - na
    total, total_sq = x.sum(axis=0), np.sum(x * x, axis=0)
    out = []
    for idx in _chunks(draws, n_perm):
        w = np.zeros((len(idx), n))
        np.put_along_axis(w, idx, 1.0, axis=1)
        sa, qa = w @ x, w @ (x * x)
        sb, qb = total - sa, total_sq - qa
        ma, mb = sa / na, sb / nb
        va, vb = (qa - na * ma ** 2) / (na - 1), (qb - nb * mb ** 2) / (nb - 1)
        out.append((ma - mb) / np.sqrt(va / na + vb / nb))
    return np.concatenate(out)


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
    y = np.full(x.shape[:-1] + (len(lags),), np.nan, dtype=np.result_type(x.dtype, float))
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
            ci = (lambda v: np.percentile(v, [2.5, 97.5])) if len(valid) else (lambda v: (np.nan, np.nan))
            (vlo, vhi), (llo, lhi) = ci(bv), ci(times[m][bi] * 1e3)    # NaN if < 2 clean trials
            rows.append({"channel": ch, "type": kind, "peak_%": curve[c, m][i],
                         "peak_ci_low": vlo, "peak_ci_high": vhi, "latency_ms": times[m][i] * 1e3,
                         "lat_ci_low": llo, "lat_ci_high": lhi})
    return rows


# ------------------------------------------------------------------- ITC

def unit_phase(coef: np.ndarray) -> np.ndarray:
    """Phase as unit vectors u_k = W_k / |W_k| (amplitude removed)."""
    return coef / np.abs(coef)


def itc(u: np.ndarray) -> np.ndarray:
    """Inter-trial coherence ITC = |1/N Σ_k u_k| over clean trials → (…) without trial axis.

    0 = random phase across trials, 1 = identical phase in every trial.
    """
    return np.abs(np.nanmean(u, axis=0))


def n_clean(u: np.ndarray) -> np.ndarray:
    """Number of clean trials per channel: (trials, channels, …) → (channels,)."""
    return np.isfinite(u.reshape(u.shape[0], u.shape[1], -1)[..., 0]).sum(axis=0)


def itc_bias(n: int | np.ndarray) -> np.ndarray:
    """Expected ITC for random phases: E[ITC] ≈ sqrt(π / 4N) (≈ 0.89/√N)."""
    return np.sqrt(np.pi / (4 * np.asarray(n, float)))


def rayleigh_p(itc_value: np.ndarray, n: int | np.ndarray) -> np.ndarray:
    """Rayleigh test p-value for uniform phases (Zar 1999, small-sample formula).

    R = N·ITC, p ≈ exp(√(1 + 4N + 4(N² − R²)) − (1 + 2N)).
    """
    n = np.asarray(n, float)
    r = n * np.asarray(itc_value)
    return np.clip(np.exp(np.sqrt(1 + 4 * n + 4 * (n ** 2 - r ** 2)) - (1 + 2 * n)), 0, 1)


def itc_threshold(n: int | np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """ITC above which a single point is significant (Rayleigh, uncorrected).

    Solved numerically from :func:`rayleigh_p`; ≈ sqrt(−ln α / N) for large N.
    """
    grid = np.linspace(0, 1, 10001)
    return np.array([grid[np.argmax(rayleigh_p(grid, k) < alpha)] for k in np.atleast_1d(n)]).squeeze()


def ppc(u: np.ndarray) -> np.ndarray:
    """Pairwise phase consistency (Vinck et al. 2010), unbiased version of ITC²:

    PPC = (N² · ITC² − N) / (N (N − 1)) = (|Σ u_k|² − N) / (N (N − 1)).
    Expected value 0 for random phases whatever N is, so conditions with different
    trial numbers can be compared (ITC itself is larger for fewer trials).
    """
    # N counted per point, so trials rejected in only one channel drop out there only
    n = np.isfinite(u).sum(axis=0).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (np.abs(np.nansum(u, axis=0)) ** 2 - n) / (n * (n - 1))
    return np.where(n >= 2, out, np.nan)


def itc_cluster_test(u: np.ndarray, n_perm: int = 1000, alpha: float = 0.05,
                     seed: int = 0) -> tuple[np.ndarray, list[dict]]:
    """Cluster test for ITC > chance for one channel: u is trials × freqs × times (unit phases).

    Points with Rayleigh p < alpha form clusters, mass = Σ Rayleigh Z (Z = N·ITC²).
    Null: each trial's phase vector multiplied by a random ±1 (a rotation by 0 or π),
    which leaves random phases unchanged but destroys a common phase.
    Returns the mask of clusters with p < 0.05 and all clusters.
    """
    u = u[np.isfinite(u.reshape(len(u), -1)[:, 0])]
    n = len(u)
    if n < 5:
        return np.zeros(u.shape[1:], bool), []
    z_crit = n * itc_threshold(n, alpha) ** 2
    rng = np.random.default_rng(seed)

    def clusters(v):
        z = n * itc(v) ** 2
        labels, k = ndimage.label(z > z_crit)
        return [(labels == i, z[labels == i].sum()) for i in range(1, k + 1)]

    observed = clusters(u)
    mask = np.zeros(u.shape[1:], bool)
    if not observed:
        return mask, []
    flat = u.reshape(n, -1).astype(np.complex128)
    draws = (rng.choice([-1.0, 1.0], n) for _ in range(n_perm))

    def null_masses():
        for w in _chunks(draws, n_perm):
            for z in n * (np.abs(w @ flat) / n) ** 2:           # Rayleigh Z of the flipped trials
                labels, k = ndimage.label(z.reshape(u.shape[1:]) > z_crit)
                yield ndimage.sum(z.reshape(u.shape[1:]), labels, range(1, k + 1)).max() if k else 0.0

    null = np.fromiter(null_masses(), float, n_perm)
    result = []
    for region, mass in observed:
        p = (np.sum(null >= mass) + 1) / (n_perm + 1)
        result.append({"mask": region, "mass": mass, "p": p})
        if p < 0.05:
            mask |= region
    return mask, result


def ppc_difference_test(ua: np.ndarray, ub: np.ndarray, n_perm: int = 1000, alpha: float = 0.05,
                        seed: int = 0) -> tuple[np.ndarray, list[dict]]:
    """Cluster test for a PPC difference between two conditions (one channel).

    Statistic D = PPC_a − PPC_b per point; the threshold is the (1 − alpha/2) quantile
    of |D| under shuffled condition labels (pooled over points), clusters are
    neighbouring points above it, mass = Σ D, null = largest |mass| per shuffle.
    """
    ua = ua[np.isfinite(ua.reshape(len(ua), -1)[:, 0])]
    ub = ub[np.isfinite(ub.reshape(len(ub), -1)[:, 0])]
    if len(ua) < 5 or len(ub) < 5:
        return np.zeros(ua.shape[1:], bool), []
    rng = np.random.default_rng(seed)
    pooled, na = np.concatenate([ua, ub]), len(ua)
    flat, nb = pooled.reshape(len(pooled), -1).astype(np.complex128), len(pooled) - na
    total = flat.sum(axis=0)
    draws = (rng.permutation(len(pooled))[:na] for _ in range(n_perm))
    shuffles = []
    for idx in _chunks(draws, n_perm):                     # PPC of both groups from Σ u_k as W @ U
        w = np.zeros((len(idx), len(pooled)))
        np.put_along_axis(w, idx, 1.0, axis=1)
        sa = w @ flat
        sb = total - sa
        shuffles.append((np.abs(sa) ** 2 - na) / (na * (na - 1)) - (np.abs(sb) ** 2 - nb) / (nb * (nb - 1)))
    shuffles = np.concatenate(shuffles).reshape((n_perm,) + ua.shape[1:])
    thr = np.quantile(np.abs(shuffles[: min(200, n_perm)]), 1 - alpha / 2)

    def clusters(d):
        out = []
        for sign in (1, -1):
            labels, k = ndimage.label(sign * d > thr)
            out += [(labels == i, d[labels == i].sum()) for i in range(1, k + 1)]
        return out

    observed = clusters(ppc(ua) - ppc(ub))
    mask = np.zeros(ua.shape[1:], bool)
    if not observed:
        return mask, []
    null = np.array([max((abs(m) for _, m in clusters(d)), default=0.0) for d in shuffles])
    result = []
    for region, mass in observed:
        p = (np.sum(null >= abs(mass)) + 1) / (n_perm + 1)
        result.append({"mask": region, "mass": mass, "p": p})
        if p < 0.05:
            mask |= region
    return mask, result
