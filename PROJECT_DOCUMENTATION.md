# Project Seminar EEG Color Experiment — Technical Documentation

## 1. Purpose and scope

This first implementation presents a configured sequence of full-screen color
stimuli using PsychoPy. The sequence is generated before presentation. Every
experiment run creates a separate CSV event log containing Unix timestamps.

This version does **not** acquire EEG data, send LSL markers, or implement
manual stimulus advancement. Those functions are intentionally deferred.

## 2. Architecture

Repository layout (shared code vs. per-experiment code) is described in `README.md`.

The code separates four responsibilities:

1. **Entry point and configuration** — `run_experiment.py` loads YAML and
   assembles the experiment.
2. **Sequence generation** — `randomization.py` determines stimulus order.
3. **Presentation** — `engine.py` owns the PsychoPy window and stimulus loop.
4. **Timing and persistence** — `clock.py` provides Unix time; `event_logger.py`
   writes events to a run-specific CSV file.

The presentation engine orchestrates these modules but does not implement
randomization or CSV formatting itself.

## 3. Files and responsibilities

### `src/ps_eeg/experiments/visual_stimuli/config.yaml`

Human-editable experiment parameters:

- `experiment.number_of_stimuli`: number of color presentations.
- `experiment.stimulus_duration_seconds`: duration of each color.
- `experiment.random_seed`: optional seed for reproducible sequences; `null`
  produces a new pseudo-random sequence on each run.
- `display`: fullscreen mode, monitor index, and background color.
- `stimuli.colors`: named colors represented as six-digit hexadecimal values.
- `logging.output_directory`: base directory for event logs (default `data/events`); a per-day subfolder is created automatically.

### `src/ps_eeg/experiments/visual_stimuli/run_experiment.py`

Command-line entry point.

- `load_config(config_path)`: reads the YAML file and checks required sections.
- `main()`: parses command-line arguments, loads configuration, generates the
  sequence, resolves the log directory, and starts `ExperimentEngine`.

Run from the project root with:

```bash
python -m ps_eeg.experiments.visual_stimuli
```

Or provide another configuration:

```bash
python -m ps_eeg.experiments.visual_stimuli --config src/ps_eeg/experiments/visual_stimuli/config.yaml
```

### `src/ps_eeg/experiments/visual_stimuli/randomization.py`

- `create_stimulus_sequence(colors, number_of_stimuli, seed)`: creates the
  presentation sequence.
- One configured color is repeated.
- Exactly two colors alternate, with a randomized starting color.
- Three or more colors are selected randomly without immediate repetitions.
- Supplying a seed makes the sequence reproducible.

### `src/ps_eeg/experiments/visual_stimuli/engine.py`

- `hex_to_psychopy_rgb(hex_color)`: converts HTML hex colors to PsychoPy's
  normalized RGB range `[-1, 1]`.
- `ExperimentEngine(config, sequence)`: holds the configuration and sequence.
- `ExperimentEngine.run()`: opens the PsychoPy window, presents each stimulus,
  handles Escape as an abort key, and writes start, onset, abort, and end events.

Stimulus onset logging is scheduled with `Window.callOnFlip`, so the callback is
executed as part of the display flip. The logged wall-clock timestamp is taken
in that callback. This is a software timestamp, not a measurement of emitted
light. For precise physical onset validation, use a photodiode and suitable
acquisition hardware.

### `src/ps_eeg/common/timing/clock.py`

- `UnixClock.now_ns()`: returns Unix time in nanoseconds.
- `UnixClock.now_seconds()`: returns Unix time in seconds.

Unix wall-clock time is useful for cross-system alignment. It can be adjusted
by the operating system, so it should not be used to measure stimulus duration.
PsychoPy's clock is used for duration scheduling.

### `src/ps_eeg/common/storage/event_logger.py`

- `EventLogger(output_directory)`: creates a new CSV file for each run.
- `log_event(...)`: appends one event and flushes it to disk.
- `close()`: closes the file.
- Context-manager methods support safe use with `with` statements.

Logs are stored in a per-day subfolder (`YYYY-MM-DD`, UTC) of the output
directory. Filenames contain a run number that counts up per day folder and the
UTC date/time with microsecond precision, for example
`data/events/2026-11-30/experiment_01_2026-11-30_14-05-17_433523Z.csv`.
Files are opened in exclusive-create
mode, preventing accidental overwrite.

## 4. Event log schema

Each CSV row contains:

| Column | Meaning |
|---|---|
| `unix_timestamp_ns` | Unix timestamp in integer nanoseconds |
| `unix_timestamp_seconds` | Same timestamp as fractional seconds |
| `timestamp_utc` | Human-readable UTC ISO 8601 timestamp |
| `event` | `experiment_start`, `stimulus_onset`, `experiment_aborted`, or `experiment_end` |
| `sequence_index` | One-based stimulus position; empty for run-level events |
| `color_name` | Configured color name; empty when not applicable |
| `color_hex` | Configured hexadecimal color; empty when not applicable |

Each run writes to a new file in `data/events/` by default.

## 5. Installation and execution

Use the project's Python 3.11 virtual environment:

```bash
source .venv/bin/activate
python -m pip install -e .
python -m ps_eeg.experiments.visual_stimuli
```

Press **Escape** to abort the experiment. The log file is closed when the
window exits or the experiment is aborted.

## 6. Current limitations and next steps

- Timing is software-based. Display scan-out, monitor buffering, and panel
  response time are not measured.
- The current implementation uses a fixed stimulus duration and automatic
  transitions only.
- There is no EEG acquisition or LSL integration yet.
- The sequence is generated before the run but is not separately written to
  metadata; the stimulus onset rows in the CSV record the realized sequence.

Recommended next steps are to add automated tests for sequence generation and
configuration validation, then introduce LSL marker transmission and EEG
acquisition as separate modules.
