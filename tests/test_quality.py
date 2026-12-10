"""Tests for the time base and timing quality metrics.

The synthetic recordings copy the structure of real Muse CSVs: 4 rows per BLE
packet, packets arriving alternately ~11 ms / ~21 ms apart with some scatter,
row timestamps interpolated linearly between packet arrivals.
"""

import numpy as np
import pandas as pd

from ps_eeg.analysis import quality

FS_TRUE = 256.5  # rate as seen on the host clock in the real recordings
K = 4


def muse_like(n_packets=4000, fs=FS_TRUE, noise_ms=2.0, lost_packets=(), late=None, seed=0):
    """Return (row timestamps, true sample times) with real Muse structure."""
    rng = np.random.default_rng(seed)
    p = np.arange(n_packets)
    true_packet = 1_796_000_000.0 + p * K / fs
    pattern = np.where(p % 2 == 0, 0.0, -0.005)  # gives ~10.6 / ~20.6 ms intervals
    arrival = true_packet + 0.010 + pattern + rng.normal(0, noise_ms / 1e3, n_packets)
    if late is not None:  # (packet, seconds): this packet arrives late
        arrival[late[0]] += late[1]
    keep = ~np.isin(p, lost_packets)
    arrival, true_packet = arrival[keep], true_packet[keep]

    # interpolate the 4 rows of each packet up to the next arrival
    nxt = np.r_[arrival[1:], arrival[-1] + K / fs]
    rows = arrival[:, None] + (nxt - arrival)[:, None] * np.arange(K) / K
    true_rows = true_packet[:, None] + np.arange(K) / fs
    return rows.ravel()[:-K], true_rows.ravel()[:-K]


def test_packet_structure_is_detected():
    t, _ = muse_like()
    starts, k, lengths = quality.detect_packets(t)
    assert k == 4
    assert np.all(starts % 4 == 0)
    assert np.all(lengths[:-1] == 4)


def test_rate_and_drift():
    t, _ = muse_like()
    clock = quality.fit_clock(t)
    assert abs(clock["fs_fit"] - FS_TRUE) < 3 * clock["fs_ci95"] + 1e-3
    assert abs(clock["drift_ppm"] - (FS_TRUE / 256 - 1) * 1e6) < 30


def test_jitter_metrics_and_fitted_time():
    t, true = muse_like(noise_ms=2.0)
    report = quality.quality_report(t)
    assert 1.5 < report["jitter_std_ms"] < 4.5  # 2 ms scatter + ±2.5 ms pattern
    assert report["n_losses"] == 0 and report["n_odd_packets"] == 0
    clock = quality.fit_clock(t)
    # fitted time differs from the true sample time only by a constant delay
    offset = clock["time_fitted"] - true
    assert np.std(offset) * 1e3 < 0.2


def test_lost_packet_is_counted_and_does_not_bias_rate():
    t, true = muse_like(lost_packets=[1500])
    clock = quality.fit_clock(t)
    assert clock["losses"]["missing_samples"].tolist() == [4]
    assert abs(clock["fs_fit"] - FS_TRUE) < 0.01
    assert np.std(clock["time_fitted"] - true) * 1e3 < 0.2


def test_late_packet_is_not_a_loss():
    t, _ = muse_like(noise_ms=0.5, late=(1000, 0.025))  # one packet 25 ms late
    clock = quality.fit_clock(t)
    assert clock["losses"].empty
    assert quality.irregularities(t, clock)["late_packets"] >= 1


def test_segment_rates_cover_recording():
    t, _ = muse_like(n_packets=6000)
    seg = quality.segment_rates(quality.fit_clock(t), segment_s=10)
    assert len(seg) >= 8
    assert seg["consistent"].mean() > 0.7


def test_load_keeps_file_order(tmp_path):
    path = tmp_path / "muse.csv"
    pd.DataFrame({
        "Timestamp": [3_000_000, 1_000_000, 2_000_000],
        "PacketType": ["EEG", "EEG", "EEG"],
        "Data": ["1,1,1,1", "2,2,2,2", "3,3,3,3"],
    }).to_csv(path, index=False)
    t = quality.load_eeg_timestamps(path)
    assert t.tolist() == [3.0, 1.0, 2.0]
    assert quality.irregularities(t)["backwards"] == 1


def test_loader_adds_fitted_time(tmp_path):
    from ps_eeg.common.loading import load_muse_eeg

    t, _ = muse_like(n_packets=200)
    path = tmp_path / "muse.csv"
    pd.DataFrame({
        "Timestamp": (t * 1e6).astype(np.int64),
        "PacketType": "EEG",
        "Data": "1,2,3,4",
    }).to_csv(path, index=False)
    eeg = load_muse_eeg(path)
    assert np.allclose(np.diff(eeg["time_fitted"]), 1 / FS_TRUE, rtol=1e-3)
    assert eeg["time_s"].iloc[0] == 0.0
