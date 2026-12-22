"""Unit tests for ``ps_eeg.analysis.eeg`` (runs, filtering, epochs, rejection, ERP statistics).

Each test builds a signal whose correct result is known in advance:

- filter: mains (50/100 Hz) and the aliased 5th harmonic (|250 − fs| ≈ 6.5 Hz) are
  removed at every rate measured on the host clock (256.4–256.6 Hz), ERP-relevant
  content (1–20 Hz) passes with its amplitude and *without* latency shift (zero phase),
  the ≈ 720 µV DC offset of the Muse is removed;
- epochs: an impulse lands on τ = 0 (± ½ sample), events at the recording edges give
  NaN epochs, recordings with different fitted rates give stackable epochs;
- rejection: per channel, so a TP9/TP10 electrode railing at 0/1450 µV (no skin
  contact, up to 20 % of the samples on 30 Nov) does not remove frontal trials;
- statistics: ERP = trial mean, ± average cancels the evoked part, bootstrap CI
  covers the mean, the cluster test finds an injected effect and keeps quiet on noise,
  component table finds a known P3/N1.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from ps_eeg.analysis import eeg
from ps_eeg.common.loading import list_csv
from ps_eeg.common.timing.synchronization import NOMINAL_FS

FS = 256.5
HOST_RATES = [256.44, 256.5, 256.62]       # range of fitted rates of the 30 Nov recordings


def sine(f, fs, seconds, amp=1.0, phase=0.0):
    n = np.arange(int(seconds * fs))
    return amp * np.sin(2 * np.pi * f * n / fs + phase)


def amplitude(y, f, fs):
    """Amplitude of the f component (least squares on the middle half, away from filter edges)."""
    mid = slice(len(y) // 4, 3 * len(y) // 4)
    n = np.arange(len(y))[mid]
    basis = np.c_[np.sin(2 * np.pi * f * n / fs), np.cos(2 * np.pi * f * n / fs)]
    coef, *_ = np.linalg.lstsq(basis, y[mid], rcond=None)
    return float(np.hypot(*coef))


# --------------------------------------------------------------------- pairing

def _event_log(path, onsets):
    pd.DataFrame({"unix_timestamp_ns": (np.asarray(onsets) * 1e9).astype(np.int64),
                  "event": "stimulus_onset"}).to_csv(path, index=False)


def _muse_span(path, start, stop):
    pd.DataFrame({"Timestamp": (np.arange(start, stop, 0.5) * 1e6).astype(np.int64),
                  "PacketType": "EEG", "Data": "1,1,1,1"}).to_csv(path, index=False)


def test_pair_runs_skips_hidden_and_foreign_files(tmp_path):
    """exFAT drive on macOS: ``._*.csv`` companions and a Muse CSV in the events folder."""
    ev_dir, eeg_dir = tmp_path / "events", tmp_path / "eeg"
    ev_dir.mkdir(), eeg_dir.mkdir()
    _event_log(ev_dir / "experiment_01.csv", [10, 12])
    (ev_dir / "._experiment_01.csv").write_bytes(b"\x00\x05\x16\x07Mac OS X\xb0\x00")    # AppleDouble
    pd.DataFrame({"Timestamp": [1, 2], "PacketType": ["EEG"] * 2, "Data": ["1,1,1,1"] * 2}
                 ).to_csv(ev_dir / "stray_muse.csv", index=False)                      # wrong folder
    _muse_span(eeg_dir / "muse.csv", 0, 20)

    files = list_csv(ev_dir)
    assert [f.name for f in files] == ["experiment_01.csv", "stray_muse.csv"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        runs = eeg.pair_runs(files + [ev_dir / "._experiment_01.csv"], list_csv(eeg_dir))
    assert runs["run"].tolist() == ["experiment_01"]
    assert runs["eeg"].iloc[0].name == "muse.csv"
    assert any("stray_muse.csv" in str(w.message) for w in caught)


def test_pair_runs_picks_the_covering_recording_or_none(tmp_path):
    """Several recordings per day; a run without EEG upload (e.g. 30 Nov 14:17) → None."""
    for name, (a, b) in {"rec_a.csv": (0, 100), "rec_b.csv": (200, 300)}.items():
        _muse_span(tmp_path / name, a, b)
    for name, onsets in {"run_in_a.csv": [10, 90], "run_in_b.csv": [210, 250],
                         "run_without_eeg.csv": [400, 420],
                         "run_overlapping_end.csv": [95, 99.5]}.items():    # within 1 s margin of the end
        _event_log(tmp_path / name, onsets)
    events = [tmp_path / n for n in ("run_in_a.csv", "run_in_b.csv", "run_without_eeg.csv",
                                     "run_overlapping_end.csv")]
    runs = eeg.pair_runs(events, [tmp_path / "rec_a.csv", tmp_path / "rec_b.csv"]).set_index("run")
    assert runs.loc["run_in_a", "eeg"].name == "rec_a.csv"
    assert runs.loc["run_in_b", "eeg"].name == "rec_b.csv"
    assert runs.loc["run_without_eeg", "eeg"] is None
    assert runs.loc["run_overlapping_end", "eeg"] is None


def test_pair_runs_warns_on_log_without_onsets(tmp_path):
    """A run aborted before the first stimulus has no onsets."""
    pd.DataFrame({"unix_timestamp_ns": [int(1e9)], "event": ["experiment_aborted"]}
                 ).to_csv(tmp_path / "aborted.csv", index=False)
    with pytest.warns(UserWarning, match="no stimulus onsets"):
        runs = eeg.pair_runs([tmp_path / "aborted.csv"], [])
    assert runs.empty and list(runs.columns) == ["run", "events", "eeg", "start_unix", "end_unix"]


# ------------------------------------------------- finding runs by date (any layout)

def _layout(root, events_sub, eeg_sub, write_log, write_muse_csv, t0=1_796_047_520.0):
    """One black/white run of 30 Nov and its recording, stored in the given subfolders."""
    ev_dir, eeg_dir = root / "events" / events_sub, root / "eeg" / eeg_sub
    ev_dir.mkdir(parents=True), eeg_dir.mkdir(parents=True)
    write_log(ev_dir / "experiment_20261130T140517_433523Z.csv",            # old file name
              [(1.0 + 5 * k, "stimulus_onset", "white" if k % 2 else "black", None) for k in range(4)],
              targets=(), stimulus_type="color", t0=t0)
    write_muse_csv(eeg_dir / "MuseS-F430_2026-11-30_14-05-10Z.csv", duration_s=40, t0=t0 - 10)
    return root / "events", root / "eeg"


@pytest.mark.parametrize("events_sub, eeg_sub", [
    ("2026-11-30", "2026-11-30"),          # day folders (current logger)
    ("", ""),                              # everything directly in data/events, data/eeg
    ("", "2026-11-30"),                    # mixed
    ("old/23_11_bis_30_11", "muse"),       # any other subfolder
])
def test_find_runs_independent_of_folder_layout(tmp_path, write_log, write_muse_csv, events_sub, eeg_sub):
    events_dir, eeg_dir = _layout(tmp_path, events_sub, eeg_sub, write_log, write_muse_csv)
    runs = eeg.find_runs("2026-11-30", events_dir, eeg_dir)
    assert runs["run"].tolist() == ["experiment_20261130T140517_433523Z"]
    assert runs["eeg"].iloc[0].name == "MuseS-F430_2026-11-30_14-05-10Z.csv"
    assert eeg.require_eeg(runs).equals(runs)
    assert eeg.find_runs("2026-11-23", events_dir, eeg_dir).empty      # day from the time stamps
    assert len(eeg.find_runs(None, events_dir, eeg_dir)) == 1


def test_require_eeg_explains_wrong_date(tmp_path, write_log, write_muse_csv):
    events_dir, eeg_dir = _layout(tmp_path, "2026-11-30", "2026-11-30", write_log, write_muse_csv)
    with pytest.raises(RuntimeError, match=r"(?s)No event log.*Days with event logs: 2026-11-30"):
        eeg.require_eeg(eeg.find_runs("2026-12-21", events_dir, eeg_dir))


def test_require_eeg_explains_missing_or_short_recording(tmp_path, write_log, write_muse_csv):
    """Logs present; recording missing, on another day, or started after the first onset."""
    events_dir, eeg_dir = _layout(tmp_path, "", "", write_log, write_muse_csv)
    rec = eeg_dir / "MuseS-F430_2026-11-30_14-05-10Z.csv"
    rec.unlink()
    with pytest.raises(RuntimeError, match="No readable Muse CSV was found at all"):
        eeg.require_eeg(eeg.find_runs("2026-11-30", events_dir, eeg_dir))
    write_muse_csv(rec, duration_s=30, t0=1_796_047_520.0 + 8)          # starts 7 s after the 1st onset
    with pytest.raises(RuntimeError, match=r"MuseS-F430_2026-11-30_14-05-10Z.csv .*recording starts 7.0 s after"):
        eeg.require_eeg(eeg.find_runs("2026-11-30", events_dir, eeg_dir))
    rec.unlink()
    write_muse_csv(eeg_dir / "MuseS-F430_2026-11-23.csv", duration_s=30, t0=1_795_435_893.0)
    with pytest.raises(RuntimeError, match="Days with recordings: 2026-11-23"):
        eeg.require_eeg(eeg.find_runs("2026-11-30", events_dir, eeg_dir))


# ------------------------------------------------------------------- filtering

@pytest.mark.parametrize("fs", HOST_RATES)
def test_aliased_mains_lands_in_theta(fs):
    (alias,) = eeg.aliased_mains(fs)
    assert np.isclose(alias, fs - 250)
    assert 6.0 < alias < 7.0


def test_aliased_mains_other_harmonics():
    assert np.allclose(eeg.aliased_mains(256.0, harmonics=(1, 2, 3, 5)), [50, 100, 106, 6])


@pytest.mark.parametrize("fs", HOST_RATES)
def test_filter_removes_mains_and_its_alias(fs):
    x = sine(50, fs, 60) + sine(100, fs, 60) + sine(fs - 250, fs, 60)
    y = eeg.filter_eeg(np.repeat(x[:, None], 4, axis=1), fs)
    assert amplitude(y[:, 0], 50, fs) < 0.01
    assert amplitude(y[:, 0], 100, fs) < 0.01
    assert amplitude(y[:, 0], fs - 250, fs) < 0.05


def test_filter_keeps_theta_without_alias_notch():
    """``alias_notch=False`` must leave 6.5 Hz untouched (e.g. to inspect the raw theta)."""
    x = sine(FS - 250, FS, 60)[:, None]
    y = eeg.filter_eeg(x, FS, alias_notch=False)
    assert 0.95 < amplitude(y[:, 0], FS - 250, FS) < 1.05


@pytest.mark.parametrize("f", [1.0, 3.0, 10.0, 20.0])
def test_filter_passes_erp_band(f):
    x = sine(f, FS, 60, amp=5.0)[:, None]
    y = eeg.filter_eeg(x, FS)
    assert 4.5 < amplitude(y[:, 0], f, FS) < 5.2


def test_filter_attenuates_above_lowpass():
    y = eeg.filter_eeg(sine(45.0, FS, 60, amp=5.0)[:, None], FS)
    assert amplitude(y[:, 0], 45.0, FS) < 0.5


def test_filter_removes_muse_dc_offset_and_is_zero_phase():
    """720 µV offset disappears and a Gaussian bump keeps its peak latency."""
    t = np.arange(int(20 * FS)) / FS
    bump = 5 * np.exp(-((t - 10.3) ** 2) / (2 * 0.04 ** 2))     # P3-like, σ = 40 ms
    y = eeg.filter_eeg((720 + bump)[:, None], FS)[:, 0]
    assert abs(np.median(y)) < 0.5
    assert abs(t[np.argmax(y)] - 10.3) <= 1 / FS


def test_filter_short_recording():
    """A recording shorter than the 10 s filter padding still works (aborted run)."""
    y = eeg.filter_eeg(np.random.default_rng(0).normal(size=(500, 4)), FS)
    assert y.shape == (500, 4) and np.isfinite(y).all()


def test_load_filtered_reads_muse_csv(tmp_path, write_muse_csv):
    """Real file structure (interleaved ACC packets, jitter, 256.5 Hz) → fitted rate and µV."""
    path, true_t = write_muse_csv(tmp_path / "muse.csv", duration_s=30, other_packets=True,
                                  signal=lambda t: np.c_[[5 * np.sin(2 * np.pi * 10 * t)] * 4].T)
    t, x, fs = eeg.load_filtered(path)
    assert abs(fs - 256.5) < 0.05
    assert x.shape == (len(true_t), 4)
    assert np.allclose(t - t[0], true_t - true_t[0], atol=2e-3)
    assert 4.5 < amplitude(x[:, 1], 10.0, fs) < 5.2


# ---------------------------------------------------------------------- epochs

def _impulse_recording(n=2560, fs=256.0, at=1000):
    t = 1000 + np.arange(n) / fs
    x = np.zeros((n, 4))
    x[at] = 1.0
    return t, x


def test_epochs_hit_the_nearest_sample():
    fs = 256.0
    t, x = _impulse_recording(fs=fs)
    times, ep = eeg.epochs(t, x, fs, np.array([t[1000] + 0.4 / fs, t[1000] - 0.4 / fs, 0.0]), -0.1, 0.2)
    zero = np.argmin(np.abs(times))
    assert ep[0, 0, zero] == 1.0 and ep[1, 0, zero] == 1.0
    assert np.isnan(ep[2]).all()           # event outside the recording


def test_epochs_at_recording_edges_are_nan():
    fs = 256.0
    t, x = _impulse_recording(fs=fs)
    events = np.array([t[0], t[25], t[26], t[-52], t[-51], t[-1], np.nan])
    times, ep = eeg.epochs(t, x, fs, events, -0.1, 0.2)
    first, last = round(-0.1 * fs), round(-0.1 * fs) + len(times) - 1    # −26 … +51 samples
    assert (first, last) == (-26, 51)
    assert np.isfinite(ep[:, 0, 0]).tolist() == [False, False, True, True, False, False, False]


@pytest.mark.parametrize("fs", HOST_RATES)
def test_epochs_have_nominal_length_at_every_host_rate(fs):
    t = np.arange(int(10 * fs)) / fs
    times, ep = eeg.epochs(t, np.zeros((len(t), 4)), fs, np.array([5.0]), -1.2, 2.2)
    assert ep.shape == (1, 4, round(3.4 * NOMINAL_FS) + 1)
    assert np.isclose(times[0], -1.2, atol=1 / fs)
    assert abs(times[-1] - 2.2) < 0.01                 # < 0.25 % of τ


def test_epochs_from_jittered_muse_file_are_aligned(tmp_path, write_muse_csv):
    """Packet jitter (std 3 ms, late packets) must not shift epochs: time_fitted is used."""
    onsets = np.array([3.0, 8.0, 13.0, 18.0])

    def signal(t):
        x = np.zeros((len(t), 4))
        for o in onsets:
            x += 20 * np.exp(-((t - o - 0.3) ** 2) / (2 * 0.03 ** 2))[:, None]
        return x
    path, true_t = write_muse_csv(tmp_path / "muse.csv", duration_s=25, signal=signal, jitter_ms=3.0)
    t, x, fs = eeg.load_filtered(path)
    times, ep = eeg.epochs(t, x, fs, t[0] + onsets, -0.2, 0.8)
    peaks = times[np.argmax(ep[:, 1], axis=-1)]
    assert np.all(np.abs(peaks - 0.3) <= 1.5 / fs)


# ------------------------------------------------------- baseline and rejection

def test_baseline_removes_prestimulus_offset_only():
    times = np.arange(-0.2, 0.5, 1 / 256)
    ep = np.ones((3, 4, len(times))) * 50
    ep[..., times >= 0] += 10
    out = eeg.baseline(ep, times)
    assert np.allclose(out[..., times < 0], 0)
    assert np.allclose(out[..., times >= 0], 10)


def test_reject_per_channel_threshold_and_nan():
    times = np.arange(100)
    ep = np.zeros((4, 4, 100))
    ep[0, 0, 50] = 150.0                   # blink in TP9 only
    ep[1, 2, :] = np.linspace(0, 100, 100)  # exactly at the threshold → kept
    ep[2] = np.nan                         # event outside the recording
    keep = eeg.reject(ep, threshold_uv=100)
    assert keep.tolist() == [[False, True, True, True], [True, True, True, True],
                             [False, False, False, False], [True, True, True, True]]


def test_railing_temporal_electrode_does_not_remove_frontal_trials():
    """TP10 rails between 0 and 1450 µV (no skin contact), AF7/AF8 are clean."""
    rng = np.random.default_rng(0)
    fs, n = FS, int(60 * FS)
    x = 720 + rng.normal(0, 5, (n, 4))
    x[int(20 * fs):int(35 * fs), 3] = np.where(rng.random(int(15 * fs)) < 0.5, 0, 1450)
    y = eeg.filter_eeg(x, fs)
    t = np.arange(n) / fs
    times, ep = eeg.epochs(t, y, fs, np.arange(5, 56, 5.0), -0.2, 0.8)
    keep = eeg.reject(eeg.baseline(ep, times), 150)
    railed = (np.arange(5, 56, 5.0) > 19) & (np.arange(5, 56, 5.0) < 36)
    assert keep[:, 1:3].all()
    assert not keep[railed, 3].any()


def test_masked_sets_nan_and_leaves_input_alone():
    ep = np.ones((2, 4, 5))
    keep = np.array([[True, False, True, True], [True, True, True, True]])
    out = eeg.masked(ep, keep)
    assert np.isnan(out[0, 1]).all() and np.isfinite(out[1]).all()
    assert np.isfinite(ep).all()


# ------------------------------------------------------------------ statistics

def test_erp_ignores_rejected_trials():
    ep = np.stack([np.full((4, 10), 2.0), np.full((4, 10), 4.0), np.full((4, 10), np.nan)])
    assert np.allclose(eeg.erp(ep), 3.0)


def test_erp_channel_with_all_trials_rejected_is_nan():
    ep = np.ones((5, 4, 10))
    ep[:, 3] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out = eeg.erp(ep)
    assert np.isnan(out[3]).all() and np.allclose(out[:3], 1)


def test_bootstrap_ci_covers_mean_and_shrinks_with_trials():
    rng = np.random.default_rng(0)
    small = rng.normal(0, 10, (16, 4, 50))
    large = rng.normal(0, 10, (64, 4, 50))
    ci_s, ci_l = eeg.bootstrap_ci(small, n_boot=500), eeg.bootstrap_ci(large, n_boot=500)
    m = eeg.erp(small)
    assert np.all((ci_s[0] <= m) & (m <= ci_s[1]))
    width_s, width_l = (ci_s[1] - ci_s[0]).mean(), (ci_l[1] - ci_l[0]).mean()
    assert 1.6 < width_s / width_l < 2.4                   # ∝ 1/√K
    assert np.isclose(width_s, 2 * 1.96 * 10 / 4, rtol=0.2)


def test_plus_minus_cancels_evoked_part_and_keeps_noise_level():
    rng = np.random.default_rng(1)
    evoked = 5 * np.sin(np.linspace(0, np.pi, 200))
    ep = evoked + rng.normal(0, 10, (40, 4, 200))
    pm = eeg.plus_minus(ep)
    assert abs(pm.mean()) < 0.5                            # evoked part gone
    assert np.isclose(pm.std(), 10 / np.sqrt(40), rtol=0.2)


def test_plus_minus_skips_rejected_and_needs_two_trials():
    ep = np.ones((3, 4, 5))
    ep[1, 0] = np.nan                                      # channel 0: 2 clean trials left
    ep[:2, 1] = np.nan                                     # channel 1: 1 clean trial
    out = eeg.plus_minus(ep)
    assert np.allclose(out[0], 0) and np.isnan(out[1]).all()


def test_cluster_test_finds_injected_effect():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(30, 100)), rng.normal(size=(30, 100))
    a[:, 40:60] += 1.5
    clusters = [c for c in eeg.cluster_test(a, b, n_perm=200) if c["p"] < 0.05]
    assert len(clusters) == 1 and 35 <= clusters[0]["start"] <= 45 and clusters[0]["mass"] > 0


def test_cluster_test_false_positive_rate_on_noise():
    """Without an effect, a significant cluster should appear in ≈ 5 % of the data sets."""
    rng = np.random.default_rng(2)
    hits = sum(any(c["p"] < 0.05 for c in eeg.cluster_test(rng.normal(size=(16, 80)),
                                                           rng.normal(size=(38, 80)), n_perm=200, seed=s))
               for s in range(40))
    assert hits <= 6


def test_cluster_test_too_few_trials_and_rejected_rows():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(5, 20))
    a[2:] = np.nan                                         # only 2 clean trials
    assert eeg.cluster_test(a, rng.normal(size=(10, 20))) == []


def test_component_table_finds_known_components():
    """N1 −4 µV at 110 ms and P3 +6 µV at 400 ms in AF7, small noise."""
    fs = 256.0
    times = np.arange(-0.2, 0.8, 1 / fs)
    wave = (-4 * np.exp(-((times - 0.11) ** 2) / (2 * 0.015 ** 2))
            + 6 * np.exp(-((times - 0.40) ** 2) / (2 * 0.05 ** 2)))
    rng = np.random.default_rng(0)
    ep = rng.normal(0, 1, (20, 4, len(times)))
    ep[:, 1] += wave
    ep[3, 0] = np.nan                                      # one rejected TP9 trial
    tab = eeg.component_table(ep, times, n_boot=200).set_index(["component", "channel"])
    p3, n1 = tab.loc[("P3", "AF7")], tab.loc[("N1", "AF7")]
    in_p3 = (times >= 0.30) & (times <= 0.60)
    assert abs(p3["peak_ms"] - 400) <= 8
    assert np.isclose(p3["mean_uV"], wave[in_p3].mean(), atol=0.3)      # window mean ≈ 2.5 µV
    assert p3["peak_ci_low"] <= 400 <= p3["peak_ci_high"]
    assert abs(n1["peak_ms"] - 110) <= 8
    assert p3["mean_ci_low"] < p3["mean_uV"] < p3["mean_ci_high"]
    assert tab.loc[("P3", "TP9"), "n_trials"] == 19 and tab.loc[("P3", "AF7"), "n_trials"] == 20
    assert len(tab) == len(eeg.COMPONENTS) * len(eeg.CHANNELS)


# --------------------------------------------------------- checkerboard (VEP)

@pytest.mark.parametrize("intervals, expected", [
    (np.full(199, 0.5), 0.5),                                               # checkerboard
    (np.r_[np.full(190, 0.5), np.full(6, 0.5 + 1 / 60), [0.485, 0.49, 0.51]], 0.5),   # late/dropped frames
    (np.full(12, 5.0), 5.0),                                                # black/white
    (np.array([3.4, 4.9, 3.1, 4.2, 3.7, 4.5]), None),                       # traffic signs: irregular
    (np.array([0.5]), None),                                                # too short
])
def test_stimulus_period(intervals, expected):
    onsets = 1000 + np.r_[0, np.cumsum(intervals)]
    period = eeg.stimulus_period(onsets)
    assert period == expected if expected is None else np.isclose(period, expected)


def test_vep_latencies_survive_the_pipeline(tmp_path, write_muse_csv):
    """Known pattern-reversal VEP every 500 ms (inverted at AF7/AF8 like at the frontal Muse
    electrodes) → after loading, filtering and epoching the P100 trough lies at 100 ms + display
    delay, and the next reversal's response starts after +500 ms, not before."""
    onsets = 2.0 + 0.5 * np.arange(100)
    delay = 0.015

    def vep(s):
        return (-2 * np.exp(-(s - 0.075) ** 2 / (2 * 0.012 ** 2)) + 3 * np.exp(-(s - 0.100) ** 2 / (2 * 0.015 ** 2))
                - 2.5 * np.exp(-(s - 0.140) ** 2 / (2 * 0.02 ** 2)))

    def signal(t):
        x = np.random.default_rng(0).normal(0, 2, (len(t), 4))
        for o in onsets:
            s = t - o - delay
            m = (s > 0) & (s < 0.4)
            x[m] += vep(s[m])[:, None] * np.array([0.6, -1, -1, 0.6])
        return x
    path, _ = write_muse_csv(tmp_path / "muse.csv", duration_s=55, signal=signal)
    t, x, fs = eeg.load_filtered(path)
    times, ep = eeg.epochs(t, x, fs, t[0] + onsets, -0.1, 0.6)
    avg = eeg.erp(eeg.baseline(ep, times, (-0.1, 0.0)))
    win = (times > 0.09) & (times < 0.14)
    assert abs(times[win][np.argmin(avg[1, win])] - (0.100 + delay)) <= 2 / fs       # inverted P100 at AF7
    assert abs(times[win][np.argmax(avg[0, win])] - (0.100 + delay)) <= 2 / fs       # upright at TP9
    quiet = (times > 0.25) & (times < 0.5)
    assert np.abs(avg[1, quiet]).max() < 0.6


def test_component_table_with_vep_windows():
    fs = 256.0
    times = np.arange(-0.1, 0.5, 1 / fs)
    wave = -3 * np.exp(-((times - 0.105) ** 2) / (2 * 0.012 ** 2))   # P100 with inverted polarity
    ep = np.random.default_rng(0).normal(0, 1, (200, 4, len(times))) + wave
    tab = eeg.component_table(ep, times, n_boot=100, components=eeg.VEP_COMPONENTS)
    assert set(tab["component"]) == {"N75", "P100", "N135"}
    p100 = tab.set_index(["component", "channel"]).loc[("P100", "AF7")]
    assert p100["mean_uV"] < -1 and p100["mean_ci_high"] < 0                # sign is kept, CI excludes 0


# ------------------------------------------- clipping, latency per run, steady state

def test_clip_fraction_finds_railed_channel_that_reject_keeps(tmp_path):
    fs, t0 = 256.0, 1_800_000_000.0
    n = int(20 * fs)
    t = np.arange(n) / fs
    x = np.full((n, 4), 720.0) + np.random.default_rng(0).normal(0, 5, (n, 4))
    x[:, 0] = np.clip(720 + 5000 * np.sin(2 * np.pi * 50 * t), 0, 1450)     # mains drives TP9 to the limits
    lines = ["Timestamp,PacketType,Data"] + [
        f'{int((t0 + ti) * 1e6)},EEG,"{",".join(f"{v:.3f}" for v in row)}"' for ti, row in zip(t, x)]
    path = tmp_path / "MuseS-test.csv"
    path.write_text("\n".join(lines))
    onsets = t0 + np.array([5.0, 10.0, 100.0])                              # last one outside the recording

    frac = eeg.clip_fraction(path, onsets, -0.2, 0.8)
    assert frac.shape == (3, 4)
    assert (frac[:2, 0] > 0.5).all() and (frac[:2, 1:] == 0).all()
    assert np.isnan(frac[2]).all()

    tt, y, fs_fit = eeg.load_filtered(path)
    _, ep = eeg.epochs(tt, y, fs_fit, onsets[:2], -0.2, 0.8)
    assert eeg.reject(ep)[:, 0].all()                                       # peak-to-peak test is blind for it


def test_peak_latency_and_ci():
    times = np.arange(-0.1, 0.6, 1 / 256)
    peak = np.exp(-((times - 0.24) / 0.02) ** 2)
    ep = np.random.default_rng(1).normal(0, 0.5, (200, 4, len(times)))
    ep[:, [0, 3]] += peak
    assert abs(eeg.peak_latency(ep, times, [0, 3], (0.15, 0.35)) - 0.24) < 0.01
    lo, hi = eeg.peak_latency_ci(ep, times, [0, 3], (0.15, 0.35), n_boot=100)
    assert lo <= 0.24 + 0.004 and hi >= 0.24 - 0.004 and hi - lo < 0.03


def test_harmonic_snr_detects_response_independent_of_delay():
    fs = 256.0
    t = np.arange(int(110 * fs)) / fs
    onsets = 5 + 0.5 * np.arange(200)
    noise = np.random.default_rng(2).normal(0, 1, (len(t), 2))
    snr = []
    for delay in (0.0, 0.08):
        x = noise.copy()
        x[:, 0] += 0.5 * np.cos(2 * np.pi * 8 * (t - delay))                 # 4th harmonic of 2 Hz
        snr.append(eeg.harmonic_snr(t, x, fs, onsets, 0.5, (3, 4, 5)))
    for s in snr:
        assert s.shape == (3, 2)
        assert s[1, 0] > 50 and s[1, 1] < 10
