"""Synthetic data for the unit tests of ``ps_eeg.analysis``.

The generators copy what the real recordings look like, so that edge cases of the
measurements can be reproduced with a known ground truth:

Muse CSV (``MuseS-F430_*.csv``)
    columns ``Timestamp`` (µs), ``PacketType``, ``Data`` (4 comma-separated values);
    4 samples per BLE packet, packets arrive ~11/21 ms apart with ~2 ms jitter and the
    app interpolates the timestamps of the 4 rows up to the next packet. The rate seen
    on the host clock is 256.4–256.6 Hz (not 256 Hz). The raw signal carries a DC offset
    of ≈ 720 µV; a channel without skin contact rails at 0 / 1450 µV.

Event log (``experiment_*.csv``)
    columns ``unix_timestamp_ns``, ``event`` (experiment_start, stimulus_onset,
    key_press, experiment_end/experiment_aborted), ``key`` (space, escape) and the
    stimulus columns of the old (``color_name``, ``response_target_color``) or new
    (``stimulus_type``, ``stimulus_name``, ``response_target_ids``) schema.

Channels are always ch1…ch4 = TP9, AF7, AF8, TP10.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

T0 = 1_796_047_510.0     # 30 Nov 2026, first EEG sample of a real recording (Unix s)
FS_HOST = 256.5          # typical fitted rate on the host clock
DC_UV = 720.0            # typical raw offset of the Muse signal


def muse_rows(n_samples: int, fs: float = FS_HOST, t0: float = T0, jitter_ms: float = 2.0,
              lost_packets: tuple[int, ...] = (), seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Row timestamps as written by the Muse app and the true sample times (both s).

    Packets of 4 samples, arrival = true time + 10 ms latency, alternating −5 ms
    (gives the ~11/21 ms rhythm), Gaussian jitter; lost packets are left out.
    """
    rng = np.random.default_rng(seed)
    n_packets = n_samples // 4 + 1
    p = np.arange(n_packets)
    true_packet = t0 + p * 4 / fs
    arrival = true_packet + 0.010 - 0.005 * (p % 2) + rng.normal(0, jitter_ms / 1e3, n_packets)
    keep = ~np.isin(p, lost_packets)
    arrival, true_packet = arrival[keep], true_packet[keep]
    nxt = np.r_[arrival[1:], arrival[-1] + 4 / fs]
    rows = (arrival[:, None] + (nxt - arrival)[:, None] * np.arange(4) / 4).ravel()
    true_rows = (true_packet[:, None] + np.arange(4) / fs).ravel()
    n = min(n_samples, len(rows))
    return rows[:n], true_rows[:n]


@pytest.fixture
def write_muse_csv():
    """Factory: write a realistic Muse CSV and return ``(path, true sample times)``.

    ``signal(t)`` gives the 4 channels in µV (samples × 4) at the *true* sample times;
    ``other_packets`` interleaves ACC/PPG rows like a full Muse export.
    """
    def write(path, duration_s=30.0, fs=FS_HOST, t0=T0, signal=None, other_packets=False, **kw):
        rows, true_t = muse_rows(int(duration_s * fs), fs=fs, t0=t0, **kw)
        x = DC_UV + (np.zeros((len(true_t), 4)) if signal is None else signal(true_t - t0))
        df = pd.DataFrame({"Timestamp": np.round(rows * 1e6).astype(np.int64), "PacketType": "EEG",
                           "Data": [",".join(f"{v:.4f}" for v in r) for r in x]})
        if other_packets:
            extra = df.iloc[::8].copy()
            extra["PacketType"], extra["Data"] = "ACC", "0.01,-0.98,0.02"
            df = pd.concat([df, extra]).sort_index(kind="stable")
        df.to_csv(path, index=False)
        return path, true_t
    return write


@pytest.fixture
def make_log():
    """Factory: event log as returned by ``load_event_log`` (new schema by default).

    ``rows`` are ``(t_s, event, stimulus, key)``; times are relative to ``t0``.
    ``targets`` go into ``experiment_start`` (``;``-separated in the new schema).
    """
    def make(rows, targets=("stop",), schema="new", stimulus_type="image", t0=T0):
        rows = [(0.0, "experiment_start", None, None)] + list(rows)
        df = pd.DataFrame(rows, columns=["t", "event", "stimulus", "key"])
        df["event_time_unix"] = t0 + df.pop("t")
        start = df["event"].eq("experiment_start")
        if schema == "new":
            df["stimulus_type"] = np.where(df["event"].eq("stimulus_onset"), stimulus_type, None)
            df["stimulus_name"] = df.pop("stimulus")
            df["response_target_ids"] = np.where(start, ";".join(targets), None)
        else:
            df["color_name"] = df.pop("stimulus")
            df["response_target_color"] = np.where(start, ";".join(targets), None)
        return df
    return make


@pytest.fixture
def write_log(make_log):
    """Factory: write an event log CSV like ``EventLogger`` does (``unix_timestamp_ns``)."""
    def write(path, rows, **kw):
        df = make_log(rows, **kw)
        df.insert(0, "unix_timestamp_ns", np.round(df.pop("event_time_unix") * 1e9).astype(np.int64))
        df.to_csv(path, index=False)
        return path
    return write

