"""Tests for shared loading, path and filter helpers."""

import numpy as np
import pandas as pd

from ps_eeg.common.config import EVENTS_DIR, PROJECT_ROOT, resolve_project_path
from ps_eeg.common.filters import lowpass_zero_phase
from ps_eeg.common.loading import load_event_log, load_muse_eeg, stimulus_onsets


def test_project_paths():
    assert (PROJECT_ROOT / "pyproject.toml").is_file()
    assert EVENTS_DIR == PROJECT_ROOT / "data" / "events"
    assert resolve_project_path("data/events/x") == PROJECT_ROOT / "data" / "events" / "x"


def test_load_muse_eeg_keeps_timestamps_aligned_with_interleaved_packets(tmp_path):
    path = tmp_path / "muse.csv"
    pd.DataFrame({
        "PacketType": ["EEG", "ACC", "EEG", "PPG", "EEG"],
        "Timestamp": [1_000_000, 1_500_000, 2_000_000, 2_500_000, 3_000_000],
        "Data": ["1,1,1,1", "0,0,0", "2,2,2,2", "0,0,0", "3,3,3,3"],
    }).to_csv(path, index=False)

    eeg = load_muse_eeg(path)
    assert eeg["time_unix"].tolist() == [1.0, 2.0, 3.0]
    assert eeg["ch1"].tolist() == [1, 2, 3]
    assert eeg["time_s"].tolist() == [0.0, 1.0, 2.0]


def test_load_event_log_adds_color_columns(tmp_path):
    path = tmp_path / "events.csv"
    pd.DataFrame({
        "unix_timestamp_ns": [2_000_000_000, 1_000_000_000],
        "unix_timestamp_seconds": [2.0, 1.0],
        "event": ["stimulus_onset", "stimulus_onset"],
        "stimulus_type": ["color", "color"],
        "stimulus_name": ["white", "black"],
        "stimulus_value": ["#FFFFFF", "#000000"],
    }).to_csv(path, index=False)

    onsets = stimulus_onsets(load_event_log(path), eeg_start_unix=0.5)
    assert onsets["color_hex"].tolist() == ["#000000", "#FFFFFF"]
    assert onsets["time_s"].tolist() == [0.5, 1.5]


def test_lowpass_removes_50hz():
    fs = 256.0
    t = np.arange(0, 4, 1 / fs)
    signal = np.sin(2 * np.pi * 10 * t) + np.sin(2 * np.pi * 50 * t)
    filtered = lowpass_zero_phase(signal, fs, cutoff_hz=40.0, order=10)
    middle = slice(256, -256)
    assert np.allclose(filtered[middle], np.sin(2 * np.pi * 10 * t)[middle], atol=0.05)


def test_event_logger_day_folder_and_numbering(tmp_path):
    import re

    from ps_eeg.common.storage.event_logger import EventLogger

    paths = []
    for _ in range(3):
        with EventLogger(tmp_path) as logger:
            paths.append(logger.path)

    pattern = re.compile(
        r"^experiment_(\d{2})_(\d{4}-\d{2}-\d{2})_\d{2}-\d{2}-\d{2}_\d{6}Z\.csv$"
    )
    for expected_number, path in enumerate(paths, start=1):
        match = pattern.match(path.name)
        assert match, path.name
        assert int(match.group(1)) == expected_number
        assert path.parent.name == match.group(2)
        assert path.parent.parent == tmp_path
