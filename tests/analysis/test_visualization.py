"""Smoke tests for ``ps_eeg.analysis.visualization``.

The figures are checked by eye in the notebooks; here we only make sure that every
plot function runs on data shaped like the real analysis, including the cases that
occur in the recordings: a channel whose trials were all rejected (TP10 railing),
a condition with very few trials (4 hits in one run), and more than two conditions
(no cluster bar then). Each test also checks the 2 × 2 head layout (4 data panels).
"""

import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from ps_eeg.analysis import tf, visualization as viz  # noqa: E402

FS = 256.0
TIMES = np.arange(round(-0.2 * FS), round(0.8 * FS) + 1) / FS
FREQS = tf.default_freqs(n=8)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def epochs(n, seed=0, dead_channel=None):
    ep = np.random.default_rng(seed).normal(0, 5, (n, 4, len(TIMES)))
    if dead_channel is not None:
        ep[:, dead_channel] = np.nan
    return ep


def panels(fig):
    return [ax for ax in fig.axes if ax.get_title(loc="left") in ("TP9", "AF7", "AF8", "TP10")
            or ax.get_title(loc="left").split(" ")[0] in ("TP9", "AF7", "AF8", "TP10")]


@pytest.fixture
def quiet():
    """Silence the expected 'Mean of empty slice' warnings of an all-NaN channel."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        yield


def test_plot_erps_two_conditions_and_dead_channel(quiet):
    fig, clusters = viz.plot_erps(TIMES, {"target": epochs(16, 0, dead_channel=3),
                                          "non-target": epochs(38, 1)}, "test", n_boot=50, n_perm=50)
    assert len(panels(fig)) == 4
    assert set(clusters) <= {"TP9", "AF7", "AF8", "TP10"}


def test_plot_erps_four_conditions_without_test():
    conds = {f"s{i}": epochs(8, i) for i in range(4)}
    fig, _ = viz.plot_erps(TIMES, conds, "per stimulus", test=False, n_boot=20)
    assert len(panels(fig)) == 4


def test_plot_difference_and_erp_image(quiet):
    fig = viz.plot_difference(TIMES, epochs(16, 0), epochs(4, 1), "few trials", n_boot=50)
    assert len(panels(fig)) == 4
    rt = np.random.default_rng(0).uniform(0.3, 0.7, 16)
    fig = viz.plot_erp_image(TIMES, epochs(16, 2, dead_channel=0), "image", order=rt, markers_s=rt)
    assert len(panels(fig)) == 4


def test_plot_ersp_and_band_courses(quiet):
    maps = np.random.default_rng(0).normal(0, 1, (4, len(FREQS), len(TIMES)))
    fig = viz.plot_ersp(TIMES, FREQS, maps, "ersp", significant=np.abs(maps) > 2)
    assert len(panels(fig)) == 4
    conds = {"a": epochs(16, 0, dead_channel=3) / 5, "b": epochs(38, 1) / 5, "c": epochs(10, 2) / 5}
    fig = viz.plot_band_courses(TIMES, conds, "alpha", baseline=(-0.2, -0.05), n_boot=20, n_perm=20)
    assert len(panels(fig)) == 4


def test_plot_erd_ers_with_huge_artefact_channel():
    curve = np.zeros((4, len(TIMES)))
    curve[0] = 3000 * np.exp(-((TIMES - 0.4) ** 2) / 0.01)         # EMG: thousands of %
    boot = curve + np.random.default_rng(0).normal(0, 10, (20, 4, len(TIMES)))
    fig = viz.plot_erd_ers(TIMES, {"hit": (curve, boot)}, "beta", reference=(-0.2, -0.05))
    tp9, af7 = (next(ax for ax in panels(fig) if ax.get_title(loc="left") == ch) for ch in ("TP9", "AF7"))
    assert tp9.get_ylim()[1] > 10 * af7.get_ylim()[1]               # own y-scale per panel


def test_plot_itc_and_courses():
    u = np.exp(1j * np.random.default_rng(0).uniform(0, 2 * np.pi, (16, 4, len(FREQS), len(TIMES))))
    maps = tf.itc(u)
    fig = viz.plot_itc(TIMES, FREQS, maps, np.array([16, 16, 15, 4]), "itc", significant=maps > 0.5)
    assert len(panels(fig)) == 4
    fig = viz.plot_itc_courses(TIMES, {"a": (maps[:, 2], np.array([16, 16, 15, 4])),
                                       "b": (maps[:, 3], np.array([38, 38, 38, 38]))}, "alpha ITC")
    assert len(panels(fig)) == 4


def test_vep_windows_and_event_markers():
    from ps_eeg.analysis import eeg

    times = np.arange(round(-0.1 * FS), round(0.6 * FS) + 1) / FS
    ep = np.random.default_rng(0).normal(0, 5, (40, 4, len(times)))
    fig, _ = viz.plot_erps(times, {"all reversals": ep}, "vep", windows=eeg.VEP_COMPONENTS, test=False, n_boot=20)
    labels = [t.get_text() for ax in panels(fig) for t in ax.texts]
    assert "P100 (+)" in labels and "P3 (+)" not in labels
    viz.mark_events(fig, 0.5, "next reversal")
    for ax in panels(fig):
        assert any(np.allclose(line.get_xdata(), 500) for line in ax.lines)
        assert not any(np.allclose(line.get_xdata(), 1000) for line in ax.lines)   # outside the axis
    n_lines = sum(len(ax.lines) for ax in fig.axes)
    viz.mark_events(fig, None)                                                  # irregular: nothing
    assert sum(len(ax.lines) for ax in fig.axes) == n_lines
