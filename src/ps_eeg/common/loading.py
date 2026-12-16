"""Laden der aufgezeichneten CSV-Dateien (Event-Logs und Muse-EEG-Export).

Beide Loader normalisieren die Zeitstempel auf Unix-Zeit in Sekunden
(Spalte ``event_time_unix`` bzw. ``time_unix``), damit EEG und Events
direkt gegeneinander ausgerichtet werden können.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ps_eeg.common.timing.synchronization import fit_clock


EEG_CHANNELS = ["ch1", "ch2", "ch3", "ch4"]


def list_csv(directory: str | Path) -> list[Path]:
    """All ``*.csv`` files below ``directory``, sorted, without hidden files.

    macOS writes hidden companion files (``._name.csv``, AppleDouble) next to every
    file on external drives formatted with exFAT/FAT. They match ``*.csv`` but are
    not CSV data, so they are skipped here, as are other names starting with ``.``.
    """
    return sorted(p for p in Path(directory).rglob("*.csv")
                  if not any(part.startswith(".") for part in p.relative_to(directory).parts))


def load_muse_eeg(path: str | Path) -> pd.DataFrame:
    """Load a Muse CSV export and return only the EEG packets.

    Expected columns: ``PacketType``, ``Timestamp`` (Unix time in µs) and
    ``Data`` (four comma-separated channel values).

    Returns a DataFrame in file (= sample) order with
    ``time_unix``: raw host timestamp (s), jitters with BLE transmission,
    ``time_fitted``: evenly spaced time on the host clock (s), from a linear fit
    of the timestamps against the loss-corrected sample index (see
    :func:`ps_eeg.common.timing.synchronization.fit_clock`),
    ``ch1``..``ch4`` and ``time_s`` (seconds since the first sample, based on
    ``time_fitted``). Use ``time_fitted``/``time_s`` to align events and cut
    epochs.
    """
    eeg_raw = pd.read_csv(path)
    eeg_raw = eeg_raw.loc[eeg_raw["PacketType"].eq("EEG")].copy()

    channel_values = eeg_raw["Data"].astype(str).str.split(",", expand=True)
    if channel_values.shape[1] != len(EEG_CHANNELS):
        raise ValueError(
            f"Erwartet wurden {len(EEG_CHANNELS)} EEG-Kanäle, "
            f"gefunden: {channel_values.shape[1]}"
        )

    channel_values = channel_values.apply(pd.to_numeric, errors="coerce")
    channel_values.columns = EEG_CHANNELS

    eeg = pd.concat(
        [
            (pd.to_numeric(eeg_raw["Timestamp"], errors="coerce") / 1e6)
            .rename("time_unix")
            .reset_index(drop=True),
            channel_values.reset_index(drop=True),
        ],
        axis=1,
    ).dropna().reset_index(drop=True)

    t = eeg["time_unix"].to_numpy()
    eeg["time_fitted"] = fit_clock(t)["time_fitted"] if len(np.unique(t)) > 2 else t
    eeg["time_s"] = eeg["time_fitted"] - eeg["time_fitted"].iloc[0]
    return eeg


def load_event_log(path: str | Path) -> pd.DataFrame:
    """Load an experiment event log written by ``EventLogger``.

    Adds ``event_time_unix`` (Unix time in s). For logs written by the current
    logger (``stimulus_name``/``stimulus_value``), color stimuli additionally
    get ``color_name``/``color_hex`` so that older and newer logs can be
    analysed with the same code.
    """
    events = pd.read_csv(path)

    if "unix_timestamp_seconds" in events.columns:
        events["event_time_unix"] = pd.to_numeric(
            events["unix_timestamp_seconds"], errors="coerce"
        )
    elif "unix_timestamp_ns" in events.columns:
        events["event_time_unix"] = pd.to_numeric(
            events["unix_timestamp_ns"], errors="coerce"
        ) / 1e9
    else:
        raise ValueError("Keine unterstützte Event-Zeitspalte gefunden.")

    if "color_hex" not in events.columns and "stimulus_value" in events.columns:
        is_color = events.get("stimulus_type", pd.Series(dtype=str)).eq("color")
        events["color_name"] = events["stimulus_name"].where(is_color)
        events["color_hex"] = events["stimulus_value"].where(is_color)

    return events


def stimulus_onsets(events: pd.DataFrame, eeg_start_unix: float | None = None) -> pd.DataFrame:
    """Return the ``stimulus_onset`` rows sorted by time.

    If ``eeg_start_unix`` is given, ``time_s`` is added relative to it
    (e.g. ``eeg["time_unix"].iloc[0]``).
    """
    onsets = events.loc[events["event"].eq("stimulus_onset")].copy()
    onsets = onsets.dropna(subset=["event_time_unix"]).sort_values("event_time_unix")

    if eeg_start_unix is not None:
        onsets["time_s"] = onsets["event_time_unix"] - eeg_start_unix

    return onsets


def estimate_sampling_rate(time_unix: pd.Series) -> float:
    """Estimate the sampling rate (Hz) from the median timestamp difference.

    Pass ``eeg["time_fitted"]`` to get the fitted rate; raw timestamps that are
    shared by several samples (one per BLE packet) would give a median of 0.
    """
    dt = time_unix.diff().dropna()
    return 1.0 / dt.median()


def load_video_frames(path: str | Path) -> pd.DataFrame:
    """Load a frame timestamp CSV from the video recording (EC/EO experiment).

    Returns ``frame_index`` and ``time_unix`` (Unix time in s). Supports the
    current format (``frame_index``, ``unix_timestamp_ns``) and the older one
    (``Frame``, ``Unix_Time_ms``).
    """
    frames = pd.read_csv(path)

    if "unix_timestamp_ns" in frames.columns:
        time_unix = pd.to_numeric(frames["unix_timestamp_ns"], errors="coerce") / 1e9
        frame_index = frames["frame_index"]
    elif "Unix_Time_ms" in frames.columns:
        time_unix = pd.to_numeric(frames["Unix_Time_ms"], errors="coerce") / 1e3
        frame_index = frames["Frame"]
    else:
        raise ValueError("Keine unterstützte Frame-Zeitspalte gefunden.")

    return pd.DataFrame({"frame_index": frame_index, "time_unix": time_unix})
