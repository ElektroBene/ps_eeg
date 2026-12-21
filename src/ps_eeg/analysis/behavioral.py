"""Trial tables from experiment event logs (stimuli, changes, responses).

One row per ``stimulus_onset``. Works with both log schemas:

- old (10./23.11.): ``color_name``, ``response_target_color``
- new (from 30.11.): ``stimulus_type``/``stimulus_name``, ``response_target_ids``
  (several targets separated by ``;``)
- checkerboard VEP (from 21.12., ``vep_*.csv``): old schema with ``color_name`` =
  ``pattern_A``/``pattern_B`` (the two phases of the checkerboard), plus
  ``frame_index`` (display frame of the reversal), ``phase``, ``check_deg`` (check
  size in degrees of visual angle) and ``eye`` (``beide``/``links``/``rechts``).
  Every onset is a pattern reversal; there is no task.

Key presses are assigned to the stimulus that was on screen at the time of
the press (last onset ``<=`` press), not to the logged ``sequence_index``:
a press can carry the index of the next stimulus although it happened
before its onset.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ps_eeg.common.loading import load_event_log

#: Earliest plausible reaction time; faster presses still belong to the previous stimulus.
MIN_RT_S = 0.15
#: Latest press that still counts as a response to the stimulus.
MAX_RT_S = 1.5
#: Extra per-onset columns of the checkerboard logs, copied into the trial table (NaN if absent).
STIMULUS_INFO = ("frame_index", "check_deg", "eye")


def _targets(events: pd.DataFrame) -> set[str]:
    start = events.loc[events["event"].eq("experiment_start")]
    for col in ("response_target_ids", "response_target_color"):
        if col in events.columns and len(start) and pd.notna(start[col].iloc[0]):
            return set(str(start[col].iloc[0]).split(";"))
    return set()


def paradigm_of(stimuli: set[str], stimulus_type: str) -> str:
    """Name of the experiment variant: ``black_white``, ``colors``, ``signs`` or ``checkerboard``."""
    if stimulus_type == "image":
        return "signs"
    if stimuli and all(s.startswith("pattern_") for s in stimuli):
        return "checkerboard"
    return "black_white" if stimuli <= {"black", "white"} else "colors"


def trial_table(events: pd.DataFrame, run: str = "") -> pd.DataFrame:
    """Build one row per stimulus onset of one event log.

    Columns: ``run``, ``trial`` (1…n), ``onset_unix``, ``stimulus``,
    ``previous`` (stimulus before, ``"start"`` for the first),
    ``transition`` (``"previous→stimulus"``), ``soa_s`` (time to the next onset),
    ``is_target``, ``n_presses``, ``rt_s`` (first press after onset, NaN if none),
    ``outcome`` (hit, miss, false_alarm, correct_rejection, or ``passive`` if the
    run has no presses at all), ``paradigm``, ``task`` (``response``/``passive``) and
    the checkerboard columns ``frame_index``, ``check_deg``, ``eye`` (NaN for other logs).
    """
    ev = events.sort_values("event_time_unix")
    onsets = ev.loc[ev["event"].eq("stimulus_onset")].copy()
    name_col = "stimulus_name" if "stimulus_name" in onsets.columns else "color_name"
    stype = onsets["stimulus_type"].iloc[0] if "stimulus_type" in onsets.columns else "color"

    trials = pd.DataFrame({
        "run": run,
        "trial": np.arange(1, len(onsets) + 1),
        "onset_unix": onsets["event_time_unix"].to_numpy(),
        "stimulus": onsets[name_col].astype(str).to_numpy(),
    })
    trials["previous"] = trials["stimulus"].shift(1, fill_value="start")
    trials["transition"] = trials["previous"] + "→" + trials["stimulus"]
    trials["soa_s"] = trials["onset_unix"].diff().shift(-1)
    targets = _targets(events)
    trials["is_target"] = trials["stimulus"].isin(targets)

    # Assign each press to the stimulus on screen: last onset <= press time.
    presses = ev.loc[ev["event"].eq("key_press") & ev["key"].eq("space"), ["event_time_unix"]]
    presses = presses.rename(columns={"event_time_unix": "press_unix"})
    assigned = pd.merge_asof(presses, trials[["onset_unix", "trial"]],
                             left_on="press_unix", right_on="onset_unix", direction="backward")
    assigned["rt_s"] = assigned["press_unix"] - assigned["onset_unix"]
    # Presses faster than MIN_RT_S are a late reaction to the stimulus before.
    early = assigned["rt_s"] < MIN_RT_S
    assigned.loc[early, "trial"] -= 1
    valid = assigned.loc[~early & (assigned["rt_s"] <= MAX_RT_S)]

    trials["n_presses"] = trials["trial"].map(assigned["trial"].value_counts()).fillna(0).astype(int)
    trials["rt_s"] = trials["trial"].map(valid.groupby("trial")["rt_s"].min())

    responded = trials["rt_s"].notna()
    trials["outcome"] = np.select(
        [trials["is_target"] & responded, trials["is_target"], responded],
        ["hit", "miss", "false_alarm"], "correct_rejection")
    has_presses = len(presses) > 0
    if not has_presses:
        trials["outcome"] = "passive"
    trials["paradigm"] = paradigm_of(set(trials["stimulus"]), stype)
    trials["task"] = "response" if has_presses else "passive"
    for col in STIMULUS_INFO:
        trials[col] = onsets[col].to_numpy() if col in onsets.columns else np.nan
    return trials


def load_trials(paths: list[Path]) -> pd.DataFrame:
    """Trial tables of several event logs, concatenated. ``run`` = file stem."""
    tables = [trial_table(load_event_log(p), run=Path(p).stem) for p in paths]
    return pd.concat(tables, ignore_index=True)


def comparisons(trials: pd.DataFrame, paradigm: str) -> list[tuple[str, dict[str, np.ndarray]]]:
    """Condition contrasts for one paradigm, built from what was recorded.

    Returns ``(title, {label: boolean mask over trials})`` pairs:
    black/white → white onset vs. black onset; checkerboard → all reversals
    (without the first onset of a run, which is the appearance of the pattern, not a
    reversal), per eye and per check size if several were recorded, and reversal to
    pattern A vs. to B as a control (both must give the same VEP);
    otherwise each stimulus (up to 4); with key presses → hit vs. correct rejection; with passive and response runs
    of the same paradigm → target with vs. without task.
    """
    def sel(**query):
        m = np.ones(len(trials), bool)
        for col, val in query.items():
            m &= trials[col].isin(val if isinstance(val, list) else [val]).to_numpy()
        return m

    p = sel(paradigm=paradigm)
    out = []
    if paradigm == "black_white":
        out.append(("Luminance change", {"white onset (dark→bright)": p & sel(stimulus="white"),
                                         "black onset (bright→dark)": p & sel(stimulus="black")}))
    elif paradigm == "checkerboard":
        rev = p & trials["previous"].ne("start").to_numpy()
        out.append(("Pattern reversal", {"all reversals": rev}))
        for col, title, fmt in [("eye", "Per eye", "eye: {}"), ("check_deg", "Per check size", "{}° checks")]:
            values = sorted(trials.loc[rev, col].dropna().unique())
            if len(values) > 1:
                out.append((title, {fmt.format(v): rev & sel(**{col: v}) for v in values}))
        stimuli = sorted(trials.loc[rev, "stimulus"].unique())
        if len(stimuli) == 2:
            out.append(("Reversal to A vs. to B (control: should not differ)",
                        {f"→ {s}": rev & sel(stimulus=s) for s in stimuli}))
    else:
        stimuli = sorted(trials.loc[p, "stimulus"].unique())[:4]
        out.append(("Per stimulus", {s: p & sel(stimulus=s) for s in stimuli}))
    if (p & sel(task="response")).any():
        out.append(("Target vs. non-target (correct trials)",
                    {"target (hit)": p & sel(outcome="hit"),
                     "non-target (correct rejection)": p & sel(outcome="correct_rejection")}))
    tgt_passive = p & sel(task="passive", is_target=True)
    if (p & sel(outcome="hit")).sum() >= 5 and tgt_passive.sum() >= 5:
        out.append(("Target with vs. without task",
                    {"target, with key press": p & sel(outcome="hit"), "target, passive": tgt_passive}))
    return out
