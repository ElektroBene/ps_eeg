"""Unit tests for ``ps_eeg.analysis.behavioral`` (trial tables from event logs).

What has to hold for the ERP/ERSP analysis:

- one row per ``stimulus_onset``, in time order, with the correct transition;
- every key press belongs to the stimulus *on screen* at the time of the press
  (not to the logged ``sequence_index``), presses < MIN_RT_S after an onset belong
  to the stimulus before, presses > MAX_RT_S do not count as a response;
- outcome (hit/miss/false alarm/correct rejection/passive), paradigm and task are
  derived from the log alone, for the old (10./23.11.) and the new (30.11.) schema;
- condition masks of ``comparisons`` only contain trials of the requested paradigm.

Edge cases taken from the recordings: ``escape`` presses and ``experiment_aborted``
(runs stopped early), a run with only 4 trials, double presses, presses before the
first onset, unsorted rows, several targets (``stop;red``).
"""

import numpy as np
import pandas as pd
import pytest

from ps_eeg.analysis import behavioral
from ps_eeg.analysis.behavioral import MAX_RT_S, MIN_RT_S


def alternating(n, soa=5.0, first=2.0):
    """Black/white run as on 30 Nov: strict alternation, 5 s SOA, no presses."""
    return [(first + k * soa, "stimulus_onset", "white" if k % 2 == 0 else "black", None) for k in range(n)]


# ----------------------------------------------------------------- trial table

def test_trial_table_assigns_presses_by_time(make_log):
    """Typical response run: hit, late press of the previous stimulus, miss, false alarm."""
    events = make_log([
        (1.0, "stimulus_onset", "stop", None),
        (1.6, "key_press", "stop", "space"),
        (4.0, "stimulus_onset", "green", None),
        (4.05, "key_press", "green", "space"),     # 50 ms after onset: late press for "stop"
        (7.0, "stimulus_onset", "red", None),
        (9.0, "stimulus_onset", "green", None),
        (9.5, "key_press", "green", "space"),
    ], targets=("stop", "red"))
    t = behavioral.trial_table(events)
    assert t["transition"].tolist() == ["start→stop", "stop→green", "green→red", "red→green"]
    assert t["outcome"].tolist() == ["hit", "correct_rejection", "miss", "false_alarm"]
    assert np.isclose(t.loc[0, "rt_s"], 0.6)
    assert t.loc[0, "n_presses"] == 2              # both presses belong to "stop"
    assert (t["paradigm"] == "signs").all() and (t["task"] == "response").all()


def test_trial_table_columns_and_soa(make_log):
    """SOA is the time to the next onset; the last trial has none (run ends/aborts)."""
    t = behavioral.trial_table(make_log(alternating(4) + [(21.0, "experiment_end", None, None)]),
                               run="experiment_01")
    assert list(t.columns) == ["run", "trial", "onset_unix", "stimulus", "previous", "transition",
                               "soa_s", "is_target", "n_presses", "rt_s", "outcome", "paradigm", "task",
                               "frame_index", "check_deg", "eye"]
    assert t["trial"].tolist() == [1, 2, 3, 4] and (t["run"] == "experiment_01").all()
    assert np.allclose(t["soa_s"].iloc[:3], 5.0) and np.isnan(t["soa_s"].iloc[-1])


def test_black_white_run_is_passive(make_log):
    """30 Nov black/white: no space presses, aborted with escape → every trial passive."""
    events = make_log(alternating(13) + [(70.0, "key_press", None, "escape"),
                                         (70.0, "experiment_aborted", None, None)],
                      targets=(), stimulus_type="color")
    t = behavioral.trial_table(events)
    assert len(t) == 13
    assert (t["outcome"] == "passive").all() and (t["task"] == "passive").all()
    assert (t["paradigm"] == "black_white").all()
    assert (t["n_presses"] == 0).all()             # escape is not a response
    assert t["transition"].iloc[1:].isin(["white→black", "black→white"]).all()


def test_old_schema_colour_run(make_log):
    """10./23.11. logs: ``color_name`` + ``response_target_color``, red = rare target."""
    events = make_log([(1.0, "stimulus_onset", "green", None),
                       (3.0, "stimulus_onset", "red", None),
                       (3.45, "key_press", None, "space"),
                       (5.0, "stimulus_onset", "blue", None)],
                      targets=("red",), schema="old")
    t = behavioral.trial_table(events)
    assert t["paradigm"].iloc[0] == "colors"
    assert t["is_target"].tolist() == [False, True, False]
    assert t["outcome"].tolist() == ["correct_rejection", "hit", "correct_rejection"]
    assert np.isclose(t.loc[1, "rt_s"], 0.45)


def test_unsorted_rows_are_sorted_by_time(make_log):
    events = make_log([(5.0, "stimulus_onset", "B", None), (1.0, "stimulus_onset", "A", None)],
                      targets=("A",))
    t = behavioral.trial_table(events)
    assert t["stimulus"].tolist() == ["A", "B"]
    assert t["onset_unix"].is_monotonic_increasing


@pytest.mark.parametrize("rt, outcome", [
    (MIN_RT_S - 0.01, "miss"),        # too fast → belongs to the stimulus before
    (MIN_RT_S, "hit"),                # boundaries are inclusive
    (MAX_RT_S, "hit"),
    (MAX_RT_S + 0.01, "miss"),        # too slow → no response, but still counted as press
])
def test_reaction_time_limits(make_log, rt, outcome):
    events = make_log([(1.0, "stimulus_onset", "start_sign", None),
                       (4.0, "stimulus_onset", "stop", None),
                       (4.0 + rt, "key_press", None, "space")])
    t = behavioral.trial_table(events)
    assert t.loc[1, "outcome"] == outcome


def test_press_too_fast_after_first_onset_is_dropped(make_log):
    """A press 50 ms after the very first onset has no stimulus before it."""
    events = make_log([(1.0, "stimulus_onset", "stop", None), (1.05, "key_press", None, "space")])
    t = behavioral.trial_table(events)
    assert t.loc[0, "n_presses"] == 0 and t.loc[0, "outcome"] == "miss"


def test_press_before_first_onset_is_ignored(make_log):
    events = make_log([(0.5, "key_press", None, "space"), (1.0, "stimulus_onset", "stop", None),
                       (1.5, "key_press", None, "space")])
    t = behavioral.trial_table(events)
    assert t.loc[0, "n_presses"] == 1 and t.loc[0, "outcome"] == "hit"


def test_double_press_uses_first_reaction_time(make_log):
    events = make_log([(1.0, "stimulus_onset", "stop", None),
                       (1.4, "key_press", None, "space"), (1.7, "key_press", None, "space")])
    t = behavioral.trial_table(events)
    assert t.loc[0, "n_presses"] == 2 and np.isclose(t.loc[0, "rt_s"], 0.4)


def test_several_targets_from_one_start_row(make_log):
    events = make_log([(1.0, "stimulus_onset", "stop", None), (4.0, "stimulus_onset", "red", None),
                       (7.0, "stimulus_onset", "green", None)], targets=("stop", "red"))
    assert behavioral.trial_table(events)["is_target"].tolist() == [True, True, False]


def test_response_run_without_any_press_counts_as_passive(make_log):
    """Documented limitation: without a single press the task cannot be told from the log."""
    events = make_log([(1.0, "stimulus_onset", "stop", None), (4.0, "stimulus_onset", "green", None)])
    t = behavioral.trial_table(events)
    assert (t["task"] == "passive").all() and (t["outcome"] == "passive").all()


@pytest.mark.parametrize("stimuli, stype, expected", [
    ({"black", "white"}, "color", "black_white"),
    ({"white"}, "color", "black_white"),
    ({"red", "green", "blue"}, "color", "colors"),
    ({"black", "white", "red"}, "color", "colors"),
    ({"stop", "vorfahrt"}, "image", "signs"),
    ({"pattern_A", "pattern_B"}, "color", "checkerboard"),
    ({"pattern_A", "red"}, "color", "colors"),
])
def test_paradigm_of(stimuli, stype, expected):
    assert behavioral.paradigm_of(stimuli, stype) == expected


def test_load_trials_concatenates_runs(tmp_path, write_log):
    a = write_log(tmp_path / "experiment_01.csv", alternating(3), targets=(), stimulus_type="color")
    b = write_log(tmp_path / "experiment_02.csv", [(1.0, "stimulus_onset", "stop", None),
                                                   (1.5, "key_press", None, "space")])
    t = behavioral.load_trials([a, b])
    assert t["run"].tolist() == ["experiment_01"] * 3 + ["experiment_02"]
    assert t["paradigm"].tolist() == ["black_white"] * 3 + ["signs"]
    assert t.index.tolist() == [0, 1, 2, 3]


# ----------------------------------------------------------------- comparisons

def _trials(make_log):
    bw = behavioral.trial_table(make_log(alternating(6), targets=(), stimulus_type="color"), run="bw")
    rows = []
    for k in range(12):
        name = "stop" if k % 3 == 0 else "vorfahrt"
        rows.append((1.0 + 3 * k, "stimulus_onset", name, None))
        if name == "stop":
            rows.append((1.5 + 3 * k, "key_press", None, "space"))
    signs = behavioral.trial_table(make_log(rows), run="signs")
    return pd.concat([bw, signs], ignore_index=True)


def test_comparisons_black_white(make_log):
    trials = _trials(make_log)
    (title, masks), = behavioral.comparisons(trials, "black_white")
    assert title == "Luminance change"
    white, black = masks.values()
    assert white.sum() == black.sum() == 3
    assert not (white & black).any()
    assert (trials.loc[white | black, "paradigm"] == "black_white").all()


def test_comparisons_signs_with_presses(make_log):
    trials = _trials(make_log)
    out = dict(behavioral.comparisons(trials, "signs"))
    assert set(out) == {"Per stimulus", "Target vs. non-target (correct trials)"}
    assert set(out["Per stimulus"]) == {"stop", "vorfahrt"}
    hit, cr = out["Target vs. non-target (correct trials)"].values()
    assert hit.sum() == 4 and cr.sum() == 8
    assert (trials.loc[hit | cr, "paradigm"] == "signs").all()


def test_comparisons_add_task_contrast_with_enough_passive_targets(make_log):
    """Passive + response runs of one paradigm (needs ≥ 5 trials each) → task contrast."""
    trials = _trials(make_log)
    passive = behavioral.trial_table(make_log([(1.0 + 3 * k, "stimulus_onset", "stop", None)
                                               for k in range(5)]), run="passive")
    out = dict(behavioral.comparisons(pd.concat([trials, passive], ignore_index=True), "signs"))
    assert "Target with vs. without task" not in out          # only 4 hits
    more = pd.concat([trials, trials.assign(run="again"), passive], ignore_index=True)
    out = dict(behavioral.comparisons(more, "signs"))
    with_task, without = out["Target with vs. without task"].values()
    assert with_task.sum() == 8 and without.sum() == 5


def test_comparisons_limit_to_four_stimuli(make_log):
    rows = [(1.0 + k, "stimulus_onset", f"colour{k}", None) for k in range(6)]
    trials = behavioral.trial_table(make_log(rows, targets=(), stimulus_type="color"))
    (_, masks), = behavioral.comparisons(trials, "colors")
    assert len(masks) == 4


# ---------------------------------------------------------- checkerboard (VEP)

def vep_log(n=200, eye="beide", check_deg=1.0, period=0.5, late=(), t0=1_797_856_025.408):
    """Log like ``vep_*.csv`` of 21 Dec: old schema, pattern_A/B every 30 frames at 60 Hz.

    ``late`` = reversal numbers that came one frame (16.7 ms) late, as seen in the recordings.
    """
    k = np.arange(n)
    t = t0 + k * period + np.isin(k, late) / 60
    rows = {"event_time_unix": np.r_[t0 - 0.004, t, t[-1] + 0.48],
            "event": ["experiment_start"] + ["stimulus_onset"] * n + ["experiment_end"],
            "color_name": [None] + ["pattern_A" if i % 2 == 0 else "pattern_B" for i in k] + [None],
            "key": None, "response_target_color": None,
            "frame_index": np.r_[np.nan, 30 * k, np.nan], "phase": np.r_[np.nan, k % 2, np.nan],
            "check_deg": check_deg, "eye": eye}
    return pd.DataFrame(rows)


def test_checkerboard_trial_table():
    t = behavioral.trial_table(vep_log(late=(50,)), run="vep_20261221T132614")
    assert len(t) == 200 and (t["paradigm"] == "checkerboard").all()
    assert (t["task"] == "passive").all() and not t["is_target"].any()
    assert t["transition"].iloc[:3].tolist() == ["start→pattern_A", "pattern_A→pattern_B", "pattern_B→pattern_A"]
    assert t["frame_index"].iloc[:3].tolist() == [0, 30, 60]
    assert (t["check_deg"] == 1.0).all() and (t["eye"] == "beide").all()
    assert np.isclose(t["soa_s"].median(), 0.5)
    assert np.isclose(t.loc[49, "soa_s"], 0.5 + 1 / 60)               # late frame is visible in the SOA


def test_checkerboard_columns_are_nan_for_other_logs(make_log):
    t = behavioral.trial_table(make_log([(1.0, "stimulus_onset", "stop", None)]))
    assert t[["frame_index", "check_deg", "eye"]].isna().all().all()


def test_checkerboard_comparisons_skip_first_onset_and_add_control():
    trials = behavioral.trial_table(vep_log(), run="r1")
    out = dict(behavioral.comparisons(trials, "checkerboard"))
    assert list(out) == ["Pattern reversal", "Reversal to A vs. to B (control: should not differ)"]
    assert out["Pattern reversal"]["all reversals"].sum() == 199       # first onset = pattern appears
    a, b = out["Reversal to A vs. to B (control: should not differ)"].values()
    assert a.sum() == 99 and b.sum() == 100 and not (a & b).any()


def test_checkerboard_comparisons_per_eye_and_check_size():
    runs = [behavioral.trial_table(vep_log(20, eye=e, check_deg=d), run=f"{e}{d}")
            for e, d in [("links", 1.0), ("rechts", 1.0), ("beide", 0.25)]]
    trials = pd.concat(runs, ignore_index=True)
    out = dict(behavioral.comparisons(trials, "checkerboard"))
    assert {k: int(v.sum()) for k, v in out["Per eye"].items()} == {"eye: beide": 19, "eye: links": 19,
                                                                    "eye: rechts": 19}
    assert {k: int(v.sum()) for k, v in out["Per check size"].items()} == {"0.25° checks": 19, "1.0° checks": 38}


def test_checkerboard_log_from_file(tmp_path):
    """Round trip through ``load_event_log`` with the real column set of ``vep_*.csv``."""
    log = vep_log(10)
    log.insert(0, "unix_timestamp_ns", (log.pop("event_time_unix") * 1e9).astype(np.int64))
    log.to_csv(tmp_path / "vep_20261221T132614.csv", index=False)
    t = behavioral.load_trials([tmp_path / "vep_20261221T132614.csv"])
    assert (t["paradigm"] == "checkerboard").all() and len(t) == 10
