"""Unit tests for ``ps_eeg.analysis.tf`` (Morlet/ERSP, ERD/ERS %, ITC/PPC).

The expected values follow from the definitions in the module docstring:

- Morlet: a sine of frequency f gives the power maximum at f, power ∝ amplitude²,
  the phase of the coefficient is the phase of the signal; σ_t·σ_f = 1/2π;
- single-trial dB: ×2 power = +3.01 dB, the baseline window averages to exactly 0 dB;
- ERD/ERS: amplitude ×2 = power ×4 = +300 %, halved amplitude = −75 %;
- ITC: identical phases → 1, random phases → E[ITC] ≈ √(π/4N) (0.22 at N = 16 targets,
  0.14 at N = 38 black/white trials), ≈ 5 % of points above the Rayleigh threshold
  (0.43 / 0.28), PPC ≈ 0 for any N; ITC does not depend on the amplitude.

Edge cases from the recordings: rejected (NaN) trials, trials rejected in one channel
only, very few trials (≤ 4 hits per run), a flat channel (railing → constant), response
times beyond the epoch (realign), wavelets that reach the epoch ends.
"""

import warnings

import numpy as np
import pytest

from ps_eeg.analysis import tf

FS = 256.0


def epoch_times(tmin=-1.2, tmax=2.2, fs=FS):
    return np.arange(round(tmin * fs), round(tmax * fs) + 1) / fs


# ---------------------------------------------------------- frequencies, cycles

def test_default_freqs_log_spaced():
    f = tf.default_freqs()
    assert len(f) == 30 and np.isclose(f[0], 3) and np.isclose(f[-1], 40)
    assert np.allclose(f[1:] / f[:-1], f[1] / f[0])


def test_n_cycles_and_resolution():
    f = np.array([3.0, 12.0, 40.0])
    c = tf.n_cycles(f)
    assert np.allclose(c, [3, 6, 3 * np.sqrt(40 / 3)])
    sigma_t, sigma_f = tf.resolution(f, c)
    assert np.allclose(sigma_t * sigma_f, 1 / (2 * np.pi))       # uncertainty limit of a Gaussian
    assert np.isclose(sigma_t[0], 3 / (2 * np.pi * 3))             # ≈ 160 ms at 3 Hz
    assert np.isclose(tf.n_cycles(np.array([3.0]), f_ref=3.0)[0], 3) # independent of fmin


def test_wavelet_of_lowest_frequency_fits_the_epoch():
    """3.5 σ_t of the 3 Hz wavelet (≈ 0.56 s) must stay inside the padding of the −1.2…2.2 s epoch
    around the analysed −0.6…1.6 s window."""
    sigma_t, _ = tf.resolution(np.array([3.0]), tf.n_cycles(np.array([3.0])))
    assert 3.5 * sigma_t[0] <= 0.6


# --------------------------------------------------------------------- Morlet

def test_morlet_power_peaks_at_signal_frequency_and_baseline_db_is_zero():
    freqs = tf.default_freqs(3, 40, 30)
    t = epoch_times(-1, 2)
    rng = np.random.default_rng(0)
    ep = np.sin(2 * np.pi * 10 * t)[None, None] + 0.1 * rng.normal(size=(20, 4, len(t)))
    power = tf.morlet_power(ep, FS, freqs, tf.n_cycles(freqs))
    mid = len(t) // 2
    assert abs(freqs[np.argmax(power[0, 0, :, mid])] - 10) < 1.0
    db = tf.single_trial_db(power, t, (-0.5, -0.1))
    m = (t >= -0.5) & (t < -0.1)
    assert np.allclose(db[..., m].mean(axis=-1), 0, atol=1e-4)


def test_morlet_power_scales_with_amplitude_squared():
    freqs = np.array([10.0])
    t = epoch_times(-1, 1)
    x = np.sin(2 * np.pi * 10 * t)[None, None]
    p1 = tf.morlet_power(x, FS, freqs, tf.n_cycles(freqs))
    p3 = tf.morlet_power(3 * x, FS, freqs, tf.n_cycles(freqs))
    assert np.allclose(p3[..., 200:-200], 9 * p1[..., 200:-200], rtol=1e-4)


def test_morlet_phase_follows_signal_phase():
    """Coefficient phase at t = 0 equals the phase of cos(2π f t + φ)."""
    freqs = np.array([8.0])
    t = epoch_times(-1, 1)
    zero = np.argmin(np.abs(t))
    for phi in (0.0, 1.0, -2.0):
        x = np.cos(2 * np.pi * 8 * t + phi)[None, None]
        coef = tf.morlet_transform(x, FS, freqs, tf.n_cycles(freqs))
        assert abs(np.angle(coef[0, 0, 0, zero] * np.exp(-1j * phi))) < 0.02


def test_morlet_keeps_rejected_trials_nan_and_returns_complex64():
    t = epoch_times(-1, 1)
    ep = np.random.default_rng(0).normal(size=(3, 4, len(t)))
    ep[1, 2] = np.nan
    coef = tf.morlet_transform(ep, FS, tf.default_freqs(n=5), tf.n_cycles(tf.default_freqs(n=5)))
    assert coef.dtype == np.complex64 and coef.shape == (3, 4, 5, len(t))
    assert np.isnan(coef[1, 2]).all()
    assert np.isfinite(coef[0]).all() and np.isfinite(coef[1, [0, 1, 3]]).all()


# ------------------------------------------------------------- dB, ERSP, bands

def test_single_trial_db_of_doubled_power_is_3db():
    t = np.arange(-0.6, 1.6, 1 / FS)
    power = np.ones((2, 4, 3, len(t)))
    power[..., t > 0.2] = 2.0
    db = tf.single_trial_db(power, t, (-0.5, -0.1))
    assert np.allclose(db[..., t > 0.2], 10 * np.log10(2))
    assert np.allclose(db[..., t < 0], 0)


def test_single_trial_db_is_not_biased_by_trial_variance():
    """Trial power varies 100-fold (as with EMG), no effect → mean dB stays 0 (no Jensen bias)."""
    rng = np.random.default_rng(0)
    t = np.arange(-0.6, 1.6, 1 / FS)
    scale = 10 ** rng.uniform(-1, 1, (200, 1, 1, 1))
    power = scale * rng.exponential(1.0, (200, 1, 1, len(t)))
    power = tf.ndimage.uniform_filter1d(power, 25, axis=-1)
    ersp = tf.ersp(tf.single_trial_db(power, t, (-0.5, -0.1)))
    assert abs(np.mean(ersp[..., t > 0.2])) < 0.3


def test_ersp_and_band_course_ignore_nan_trials():
    db = np.ones((3, 4, 5, 10))
    db[2] = np.nan
    assert np.allclose(tf.ersp(db), 1)
    freqs = np.array([4.0, 6.0, 9.0, 11.0, 20.0])
    db[0, :, 2:4] = 5.0
    course = tf.band_course(db, freqs, tf.BANDS["alpha"])
    assert course.shape == (3, 4, 10) and np.allclose(course[0], 5) and np.isnan(course[2]).all()


# -------------------------------------------------------------- cluster test nd

def test_cluster_test_nd_one_sample_finds_power_increase():
    rng = np.random.default_rng(0)
    d = rng.normal(0, 2, (16, 12, 80))
    d[:, 4:8, 30:50] += 3.0                                    # +3 dB patch in 16 trials
    mask, clusters = tf.cluster_test_nd(d, n_perm=200)
    assert mask[4:8, 30:50].mean() > 0.8 and mask.sum() - mask[4:8, 30:50].sum() < 10
    assert all(c["mass"] > 0 for c in clusters if c["p"] < 0.05)


def test_cluster_test_nd_two_samples_and_too_few_trials():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(16, 60)), rng.normal(size=(38, 60))
    a[:, 20:35] -= 1.5                                         # 1-D, negative effect (ERD)
    mask, clusters = tf.cluster_test_nd(a, b, n_perm=200)
    assert mask[20:35].mean() > 0.8
    assert any(c["mass"] < 0 and c["p"] < 0.05 for c in clusters)
    mask, clusters = tf.cluster_test_nd(a[:2], n_perm=10)
    assert not mask.any() and clusters == []


# ---------------------------------------------------------------------- realign

def test_realign_reads_each_trial_at_its_own_shift():
    times = np.arange(10) * 0.1
    x = np.tile(np.arange(10.0), (2, 1))
    new_t, y = tf.realign(x, times, np.array([0.3, 0.5]), -0.1, 0.1)
    assert np.allclose(new_t, [-0.1, 0, 0.1])
    assert y[0].tolist() == [2, 3, 4] and y[1].tolist() == [4, 5, 6]


def test_realign_outside_epoch_missing_rt_and_complex():
    """Trials without a press (rt NaN) and presses near the epoch end give NaN parts."""
    times = np.arange(10) * 0.1
    x = (np.arange(10.0) * (1 + 1j))[None].repeat(3, axis=0)
    new_t, y = tf.realign(x, times, np.array([np.nan, 0.86, 0.0]), -0.2, 0.2)
    assert np.iscomplexobj(y)
    assert np.isnan(y[0]).all()
    assert np.isnan(y[1, -1]) and y[1, 2] == 9 * (1 + 1j)       # nearest sample to 0.86 is 0.9
    assert np.isnan(y[2, :2]).all() and y[2, 2] == 0


# ------------------------------------------------------------------- ERD / ERS

def test_erd_ers_percent_of_doubled_amplitude():
    t = epoch_times(-1, 2)
    rng = np.random.default_rng(0)
    gain = np.where((t > 0.3) & (t < 0.9), 2.0, 1.0)          # amplitude ×2 → power ×4 → +300 %
    ep = rng.normal(size=(60, 4, len(t))) * gain
    p = tf.band_power(ep, FS, (8, 12))
    curve = tf.erd_ers(p, t, (-0.5, -0.1))
    assert 200 < curve[:, (t > 0.5) & (t < 0.7)].mean() < 400
    assert abs(curve[:, (t >= -0.5) & (t < -0.1)].mean()) < 1e-6


def test_erd_of_halved_alpha_amplitude():
    """Classic alpha ERD: amplitude ×0.5 → power ×0.25 → −75 %."""
    t = epoch_times(-1, 2)
    rng = np.random.default_rng(1)
    amp = np.where((t > 0.3) & (t < 0.9), 0.5, 1.0)
    phase = rng.uniform(0, 2 * np.pi, (40, 4, 1))
    ep = amp * np.sin(2 * np.pi * 10 * t + phase) + 0.05 * rng.normal(size=(40, 4, len(t)))
    curve = tf.erd_ers(tf.band_power(ep, FS, tf.BANDS["alpha"]), t, (-0.5, -0.1))
    assert -85 < curve[:, (t > 0.5) & (t < 0.7)].mean() < -65


def test_band_power_keeps_nan_trials():
    ep = np.random.default_rng(0).normal(size=(3, 4, 512))
    ep[0, 1] = np.nan
    p = tf.band_power(ep, FS, (8, 12))
    assert np.isnan(p[0, 1]).all() and np.isfinite(p[1]).all() and (p[1] >= 0).all()


def test_erd_ers_with_stimulus_locked_reference():
    """Response-locked power has no baseline window → reference from stimulus-locked power."""
    t = np.arange(-0.5, 1.0, 1 / FS)
    ref = np.full((5, 4, len(t)), 2.0)
    rtimes = np.arange(-0.3, 0.3, 1 / FS)
    resp = np.full((5, 4, len(rtimes)), 3.0)
    curve = tf.erd_ers(resp, rtimes, (-0.5, -0.1), ref_power=ref, ref_times=t)
    assert np.allclose(curve, 50)


def test_erd_ers_bootstrap_and_peaks():
    t = epoch_times(-1, 2)
    rng = np.random.default_rng(2)
    gain = np.where((t > 0.3) & (t < 0.6), 2.0, np.where((t > 0.8) & (t < 1.1), 0.5, 1.0))
    ep = rng.normal(size=(30, 4, len(t))) * gain
    ep[:29, 3] = np.nan                                    # TP10: only one clean trial
    p = tf.band_power(ep, FS, (8, 12))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        curve = tf.erd_ers(p, t, (-0.5, -0.1))
        boot = tf.erd_ers_bootstrap(p, t, (-0.5, -0.1), n_boot=100)
    assert boot.shape == (100, 4, len(t)) and np.isnan(boot[:, 3]).all()
    rows = {(r["channel"], r["type"]): r for r in tf.erd_ers_peaks(curve, boot, t)}
    ers, erd = rows[("AF7", "ERS")], rows[("AF7", "ERD")]
    assert ers["peak_%"] > 150 and 300 <= ers["latency_ms"] <= 650
    assert erd["peak_%"] < -50 and 750 <= erd["latency_ms"] <= 1150
    assert ers["peak_ci_low"] > 0 and erd["peak_ci_high"] < 0
    tp10 = rows[("TP10", "ERS")]                           # value from 1 trial, no interval
    assert np.isfinite(tp10["peak_%"]) and np.isnan(tp10["peak_ci_low"])


# ------------------------------------------------------------------------- ITC

def random_phases(n, shape, seed=0):
    return np.exp(1j * np.random.default_rng(seed).uniform(0, 2 * np.pi, (n,) + shape))


def test_itc_of_identical_phases_is_one_and_ignores_amplitude():
    rng = np.random.default_rng(0)
    coef = rng.uniform(0.1, 100, (16, 4, 3, 20)) * np.exp(1j * 0.7)   # amplitudes vary 1000-fold
    u = tf.unit_phase(coef)
    assert np.allclose(np.abs(u), 1)
    assert np.allclose(tf.itc(u), 1)
    assert np.allclose(tf.ppc(u), 1)


def test_itc_of_opposite_phases_is_zero():
    u = np.exp(1j * np.r_[np.zeros(8), np.full(8, np.pi)])[:, None]
    assert np.allclose(tf.itc(u), 0, atol=1e-12)


@pytest.mark.parametrize("n", [16, 38])
def test_itc_bias_threshold_and_ppc_under_random_phase(n):
    """Trial numbers of the 30 Nov data: 16 hits, 38 black/white onsets."""
    u = random_phases(n, (4000,), seed=n)
    values = tf.itc(u)
    assert abs(values.mean() - tf.itc_bias(n)) < 0.01
    assert 0.03 < np.mean(values > tf.itc_threshold(n)) < 0.07
    assert 0.03 < np.mean(tf.rayleigh_p(values, n) < 0.05) < 0.07
    assert abs(tf.ppc(u).mean()) < 0.005


def test_itc_reference_values():
    assert np.allclose(tf.itc_bias([16, 38]), [0.22, 0.14], atol=0.005)
    assert np.allclose(tf.itc_threshold([16, 38]), [0.43, 0.28], atol=0.01)
    assert np.isclose(tf.itc_threshold(400), np.sqrt(-np.log(0.05) / 400), rtol=0.05)
    assert np.isclose(tf.rayleigh_p(0.0, 16), 1.0) and tf.rayleigh_p(1.0, 16) < 1e-6
    p = tf.rayleigh_p(np.linspace(0, 1, 11), 16)
    assert np.all(np.diff(p) <= 0)                            # monotone in ITC


def test_itc_with_rejected_trials_and_n_clean():
    u = random_phases(20, (4, 3, 10), seed=3)
    u[:5, 3] = np.nan                                         # TP10 rejected in 5 trials
    u[:, 2] = u[0, 2]                                         # AF8 perfectly phase-locked
    assert tf.n_clean(u).tolist() == [20, 20, 20, 15]
    out = tf.itc(u)
    assert np.isfinite(out).all() and np.allclose(out[2], 1)


def test_unit_phase_of_flat_channel_is_nan():
    """A railing channel becomes constant after filtering → coefficient 0 → no phase."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        u = tf.unit_phase(np.zeros((3, 2), complex))
    assert np.isnan(u).all()


def test_ppc_handles_channel_wise_rejection():
    u = random_phases(30, (4, 5, 6), seed=3)
    u[:3, 3] = np.nan                                         # rejected only in the last channel
    out = tf.ppc(u)
    assert np.all(np.isfinite(out))
    assert np.allclose(out[3], tf.ppc(u[3:, 3]))


def test_ppc_is_unbiased_where_itc_is_not():
    """Same random phases, N = 16 vs. 38: ITC differs by its bias, PPC does not."""
    a, b = random_phases(16, (3000,), seed=1), random_phases(38, (3000,), seed=2)
    assert tf.itc(a).mean() - tf.itc(b).mean() > 0.07
    assert abs(tf.ppc(a).mean() - tf.ppc(b).mean()) < 0.01


def test_ppc_needs_two_trials():
    u = random_phases(3, (2, 4), seed=0)
    u[1:, 1] = np.nan
    out = tf.ppc(u)
    assert np.isnan(out[1]).all() and np.isfinite(out[0]).all()


def test_itc_cluster_test_finds_phase_locked_patch():
    rng = np.random.default_rng(2)
    phase = rng.uniform(0, 2 * np.pi, (20, 10, 60))
    phase[:, 3:6, 20:35] = 0.5 + rng.normal(0, 0.4, (20, 3, 15))   # common phase
    mask, clusters = tf.itc_cluster_test(np.exp(1j * phase), n_perm=200)
    assert mask[3:6, 20:35].mean() > 0.8
    assert mask.sum() - mask[3:6, 20:35].sum() < 10


def test_itc_cluster_test_quiet_on_random_phase_and_few_trials():
    hits = sum(tf.itc_cluster_test(random_phases(16, (10, 60), seed=s), n_perm=100, seed=s)[0].any()
               for s in range(20))
    assert hits <= 3
    mask, clusters = tf.itc_cluster_test(random_phases(4, (5, 5)))    # 4 hits in one run
    assert not mask.any() and clusters == []


def test_ppc_difference_test_finds_locking_in_one_condition_only():
    rng = np.random.default_rng(4)
    pa = rng.uniform(0, 2 * np.pi, (38, 10, 60))
    pa[:, 3:7, 20:40] = rng.normal(0, 0.5, (38, 4, 20))
    a, b = np.exp(1j * pa), random_phases(40, (10, 60), seed=5)
    mask, clusters = tf.ppc_difference_test(a, b, n_perm=200)
    assert mask[3:7, 20:40].mean() > 0.7
    assert any(c["mass"] > 0 and c["p"] < 0.05 for c in clusters)
    mask, _ = tf.ppc_difference_test(a[:4], b, n_perm=10)
    assert not mask.any()
