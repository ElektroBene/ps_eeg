"""Tests for the timing quality metrics."""

import numpy as np
import pandas as pd

from ps_eeg.analysis import quality


def _per_sample(n=256 * 60, fs=256.0):
    return 1_700_000_000.0 + np.arange(n) / fs


def test_ideal_stream_has_no_irregularities():
    t = _per_sample()
    report = quality.quality_report(t)
    assert abs(report["fs_fit"] - 256.0) < 1e-6
    assert report["n_gaps"] == 0 and report["lost_samples"] == 0
    assert report["n_backwards"] == 0 and report["n_late"] == 0
    assert abs(report["fs_median"] - 256.0) < 1e-6
    assert report["samples_per_stamp"] == 1


def test_drift_is_detected():
    t = _per_sample(fs=256.0 * (1 + 100e-6))  # device clock 100 ppm fast
    assert abs(quality.fit_clock(t)["drift_ppm"] - 100) < 0.1


def test_gap_counts_missing_samples_and_does_not_bias_drift():
    t = np.delete(_per_sample(), np.arange(1000, 1010))  # 10 samples lost
    gaps = quality.find_gaps(t)
    assert len(gaps) == 1 and gaps["missing_samples"].iloc[0] == 10
    assert abs(quality.fit_clock(t, gaps)["drift_ppm"]) < 0.1


def test_packet_timestamps_are_recognized():
    t = np.repeat(_per_sample(n=1200)[::12], 12)  # one stamp per 12 samples
    assert quality.packet_structure(t).idxmax() == 12
    t_lost = np.delete(t, np.arange(120, 132))  # one packet lost
    assert quality.find_gaps(t_lost)["missing_samples"].tolist() == [12]


def test_load_keeps_file_order(tmp_path):
    path = tmp_path / "muse.csv"
    pd.DataFrame({
        "PacketType": ["EEG", "ACC", "EEG", "EEG"],
        "Timestamp": [3_000_000, 1, 1_000_000, 2_000_000],
        "Data": ["1,1,1,1", "0,0,0", "2,2,2,2", "3,3,3,3"],
    }).to_csv(path, index=False)
    t = quality.load_eeg_timestamps(path)
    assert t.tolist() == [3.0, 1.0, 2.0]
    assert quality.irregularities(t)["backwards"] == 1


def test_delayed_packet_is_not_counted_as_loss():
    t = np.repeat(_per_sample(n=1200)[::12], 12)
    t[120:132] += 0.03  # packet arrives 30 ms late, next one on time
    assert quality.find_gaps(t).empty
