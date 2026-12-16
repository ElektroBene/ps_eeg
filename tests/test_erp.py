"""Tests for trial tables and ERP processing."""

import numpy as np
import pandas as pd

from ps_eeg.analysis import behavioral, eeg


def _log(rows):
    df = pd.DataFrame(rows, columns=["t", "event", "stimulus_name", "key", "response_target_ids"])
    df["event_time_unix"] = df.pop("t")
    df["stimulus_type"] = "image"
    return df


def test_trial_table_assigns_presses_by_time():
    events = _log([
        (0.0, "experiment_start", None, None, "stop;red"),
        (1.0, "stimulus_onset", "stop", None, None),
        (1.6, "key_press", "stop", "space", None),
        (4.0, "stimulus_onset", "green", None, None),
        (4.05, "key_press", "green", "space", None),   # too fast: late press for "stop"
        (7.0, "stimulus_onset", "red", None, None),
        (9.0, "stimulus_onset", "green", None, None),
        (9.5, "key_press", "green", "space", None),
    ])
    t = behavioral.trial_table(events)
    assert t["transition"].tolist() == ["start→stop", "stop→green", "green→red", "red→green"]
    assert t["outcome"].tolist() == ["hit", "correct_rejection", "miss", "false_alarm"]
    assert np.isclose(t.loc[0, "rt_s"], 0.6)
    assert t.loc[0, "n_presses"] == 2
    assert (t["paradigm"] == "signs").all() and (t["task"] == "response").all()


def test_epochs_hit_the_nearest_sample():
    fs = 256.0
    t = 1000 + np.arange(2560) / fs
    x = np.zeros((len(t), 4))
    x[1000, :] = 1.0                       # impulse at sample 1000
    times, ep = eeg.epochs(t, x, fs, np.array([t[1000] + 0.4 / fs, 0.0]), -0.1, 0.2)
    assert ep[0, 0, np.argmin(np.abs(times))] == 1.0
    assert np.isnan(ep[1]).all()           # event outside the recording


def test_filter_removes_mains_and_its_alias():
    fs = 256.5
    n = np.arange(int(60 * fs))
    x = (np.sin(2 * np.pi * 50 * n / fs) + np.sin(2 * np.pi * (fs - 250) * n / fs))[:, None]
    y = eeg.filter_eeg(np.repeat(x, 4, axis=1), fs)
    mid = slice(len(n) // 4, 3 * len(n) // 4)
    assert np.std(y[mid, 0]) < 0.05


def test_cluster_test_finds_injected_effect():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(30, 100)), rng.normal(size=(30, 100))
    a[:, 40:60] += 1.5
    clusters = [c for c in eeg.cluster_test(a, b, n_perm=200) if c["p"] < 0.05]
    assert len(clusters) == 1 and 35 <= clusters[0]["start"] <= 45


def test_morlet_power_peaks_at_signal_frequency_and_baseline_db_is_zero():
    from ps_eeg.analysis import tf

    fs, freqs = 256.0, tf.default_freqs(3, 40, 30)
    t = np.arange(-1, 2, 1 / fs)
    rng = np.random.default_rng(0)
    ep = np.sin(2 * np.pi * 10 * t)[None, None] + 0.1 * rng.normal(size=(20, 4, len(t)))
    power = tf.morlet_power(ep, fs, freqs, tf.n_cycles(freqs))
    mid = len(t) // 2
    assert abs(freqs[np.argmax(power[0, 0, :, mid])] - 10) < 1.0
    db = tf.single_trial_db(power, t, (-0.5, -0.1))
    m = (t >= -0.5) & (t < -0.1)
    assert np.allclose(db[..., m].mean(axis=-1), 0, atol=1e-4)


def test_realign_reads_each_trial_at_its_own_shift():
    from ps_eeg.analysis import tf

    times = np.arange(10) * 0.1
    x = np.tile(np.arange(10.0), (2, 1))
    new_t, y = tf.realign(x, times, np.array([0.3, 0.5]), -0.1, 0.1)
    assert np.allclose(new_t, [-0.1, 0, 0.1])
    assert y[0].tolist() == [2, 3, 4] and y[1].tolist() == [4, 5, 6]


def test_pair_runs_skips_hidden_and_foreign_files(tmp_path):
    import warnings

    from ps_eeg.common.loading import list_csv

    ev_dir, eeg_dir = tmp_path / "events", tmp_path / "eeg"
    ev_dir.mkdir(), eeg_dir.mkdir()
    pd.DataFrame({"unix_timestamp_ns": [int(10e9), int(12e9)], "event": ["stimulus_onset"] * 2}
                 ).to_csv(ev_dir / "experiment_01.csv", index=False)
    (ev_dir / "._experiment_01.csv").write_bytes(b"\x00\x05\x16\x07Mac OS X\xb0\x00")    # AppleDouble
    pd.DataFrame({"Timestamp": [1, 2], "PacketType": ["EEG"] * 2, "Data": ["1,1,1,1"] * 2}
                 ).to_csv(ev_dir / "stray_muse.csv", index=False)                      # wrong folder
    pd.DataFrame({"Timestamp": np.arange(0, 20e6, 1e6), "PacketType": "EEG", "Data": "1,1,1,1"}
                 ).to_csv(eeg_dir / "muse.csv", index=False)

    files = list_csv(ev_dir)
    assert [f.name for f in files] == ["experiment_01.csv", "stray_muse.csv"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        runs = eeg.pair_runs(files + [ev_dir / "._experiment_01.csv"], list_csv(eeg_dir))
    assert runs["run"].tolist() == ["experiment_01"]
    assert runs["eeg"].iloc[0].name == "muse.csv"
    assert any("stray_muse.csv" in str(w.message) for w in caught)


def test_erd_ers_percent_of_doubled_amplitude():
    from ps_eeg.analysis import tf

    fs = 256.0
    t = np.arange(-1, 2, 1 / fs)
    rng = np.random.default_rng(0)
    gain = np.where((t > 0.3) & (t < 0.9), 2.0, 1.0)          # amplitude ×2 → power ×4 → +300 %
    ep = rng.normal(size=(60, 4, len(t))) * gain
    p = tf.band_power(ep, fs, (8, 12))
    curve = tf.erd_ers(p, t, (-0.5, -0.1))
    assert 200 < curve[:, (t > 0.5) & (t < 0.7)].mean() < 400
    assert abs(curve[:, (t >= -0.5) & (t < -0.1)].mean()) < 1e-6


def test_itc_bias_threshold_and_ppc_under_random_phase():
    from ps_eeg.analysis import tf
    rng = np.random.default_rng(1)
    for n in (16, 38):
        u = np.exp(1j * rng.uniform(0, 2 * np.pi, (n, 4000)))
        values = tf.itc(u)
        # mean ITC of random phases ≈ sqrt(π/4N), ≈ 5 % of points above the threshold
        assert abs(values.mean() - tf.itc_bias(n)) < 0.01
        assert 0.03 < np.mean(values > tf.itc_threshold(n)) < 0.07
        assert abs(tf.ppc(u).mean()) < 0.005
    assert np.isclose(tf.itc_threshold(16), 0.43, atol=0.01)
    assert np.isclose(tf.itc_threshold(38), 0.28, atol=0.01)


def test_itc_cluster_test_finds_phase_locked_patch():
    from ps_eeg.analysis import tf
    rng = np.random.default_rng(2)
    phase = rng.uniform(0, 2 * np.pi, (20, 10, 60))
    phase[:, 3:6, 20:35] = 0.5 + rng.normal(0, 0.4, (20, 3, 15))   # common phase
    mask, clusters = tf.itc_cluster_test(np.exp(1j * phase), n_perm=200)
    assert mask[3:6, 20:35].mean() > 0.8
    assert mask.sum() - mask[3:6, 20:35].sum() < 10


def test_ppc_handles_channel_wise_rejection():
    from ps_eeg.analysis import tf
    rng = np.random.default_rng(3)
    u = np.exp(1j * rng.uniform(0, 2 * np.pi, (30, 4, 5, 6)))
    u[:3, 3] = np.nan                                   # rejected only in the last channel
    out = tf.ppc(u)
    assert np.all(np.isfinite(out))
    assert np.allclose(out[3], tf.ppc(u[3:, 3]))
