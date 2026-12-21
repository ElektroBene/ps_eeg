"""Plot helpers for ERPs (matplotlib). Positive voltage is plotted upwards."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

from ps_eeg.analysis.eeg import CHANNELS, COMPONENTS, bootstrap_ci, cluster_test, erp, plus_minus

#: Condition colours in fixed order (blue, orange, aqua, yellow).
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
NOISE = "0.55"
#: Component window tint by expected polarity (−1 negative, +1 positive).
COMPONENT_COLORS = {-1: "#7b4fc9", +1: "#2a9d3f"}
#: Background tints for power increase (ERS) and decrease (ERD).
ERS_COLOR, ERD_COLOR = "#c0392b", "#1f5fa8"

#: Panel position (row, column) that mirrors the head seen from above.
LAYOUT = {"AF7": (0, 0), "AF8": (0, 1), "TP9": (1, 0), "TP10": (1, 1)}


def _axes(title: str, sharey: bool = True):
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.5), sharex=True, sharey=sharey)
    fig.suptitle(title)
    return fig, {ch: axes[LAYOUT[ch]] for ch in CHANNELS.values()}


def _component_bands(ax, components: dict = COMPONENTS):
    """Shade the component windows over the full height of the panel.

    Negative components (N1, N2) violet, positive ones (P2, P3) green, so the
    expected polarity is visible at a glance; where windows overlap the tints
    mix. Each band is labelled at the top with its name, polarity and range.
    """
    tr = ax.get_xaxis_transform()
    for i, (name, ((lo, hi), sign)) in enumerate(components.items()):
        color = COMPONENT_COLORS[sign]
        ax.axvspan(lo * 1e3, hi * 1e3, color=color, alpha=0.13, linewidth=0, zorder=0)
        for edge in (lo, hi):
            ax.axvline(edge * 1e3, color=color, linewidth=0.6, alpha=0.6, linestyle=":", zorder=0)
        y = 0.98 if i % 2 == 0 else 0.90   # two rows, overlapping windows do not hide labels
        ax.text((lo + hi) / 2 * 1e3, y, f"{name} ({'−' if sign < 0 else '+'})", transform=tr,
                ha="center", va="top", fontsize=7.5, color=color, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.8))


def mark_events(fig, period_s: float | None, label: str = "next stimulus"):
    """Mark the other stimuli of a regular sequence on every panel of ``fig``.

    For a fixed interval T (e.g. checkerboard reversals every 500 ms) dashed grey lines
    are drawn at k·T (k ≠ 0) inside the time axis (in ms), labelled at the top, so that
    responses to the next and previous stimulus are not mistaken for late components.
    Does nothing if ``period_s`` is None (irregular intervals).
    """
    if not period_s:
        return fig
    for ax in fig.axes:
        if ax.get_label() == "<colorbar>":
            continue
        lo, hi = ax.get_xlim()
        k = np.arange(np.ceil(lo / (period_s * 1e3)), np.floor(hi / (period_s * 1e3)) + 1)
        for x in k[k != 0] * period_s * 1e3:
            ax.axvline(x, color="0.35", linestyle="--", linewidth=1.0, zorder=1)
        if (k == 1).any():   # one label at the first following stimulus (title sits on the left)
            ax.text(period_s * 1e3, 1.0, f" {label}", transform=ax.get_xaxis_transform(),
                    fontsize=7, color="0.35", va="bottom", ha="left")
    return fig


def _headroom(axes, frac: float = 0.25):
    """Extend the (shared) y-axis upwards so the component labels sit above the curves."""
    for ax in axes.values():
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + frac * (hi - lo))
        if ax.get_shared_y_axes().get_siblings(ax) != [ax]:
            break


def _decorate(ax, times, ch, windows: bool, xlabel: bool):
    ax.axvline(0, color="k", linewidth=0.8)
    ax.axhline(0, color="k", linewidth=0.5)
    if windows:   # True → N1…P3, or a dict of windows such as eeg.VEP_COMPONENTS
        _component_bands(ax, windows if isinstance(windows, dict) else COMPONENTS)
    ax.set_title(ch, loc="left", fontsize=10)
    ax.set_xlim(times[0] * 1e3, times[-1] * 1e3)
    ax.set_ylabel("µV")
    if xlabel:
        ax.set_xlabel("time after event [ms]")


def plot_erps(times: np.ndarray, conditions: dict[str, np.ndarray], title: str,
              windows: bool = True, test: bool = True, n_boot: int = 1000, n_perm: int = 1000,
              event: str = "stimulus"):
    """ERP per channel and condition with 95 % bootstrap band.

    - grey band: ± average (noise floor), ±2·std over time of the first condition
    - bar at the bottom: time ranges where the first two conditions differ
      (cluster permutation test, p < 0.05)
    Returns the figure and the cluster results per channel.
    """
    fig, axes = _axes(title)
    names = list(conditions)
    results = {}
    for c, ch in enumerate(CHANNELS.values()):
        ax = axes[ch]
        ms = times * 1e3
        noise = 2 * np.nanstd(plus_minus(conditions[names[0]])[c])
        ax.axhspan(-noise, noise, color=NOISE, alpha=0.15, linewidth=0,
                   label="noise floor (±2σ of ± average)" if c == 0 else None)
        for i, (name, ep) in enumerate(conditions.items()):
            n = int(np.isfinite(ep[:, c, 0]).sum())
            lo, hi = bootstrap_ci(ep[:, [c]], n_boot=n_boot)[:, 0]
            ax.fill_between(ms, lo, hi, color=COLORS[i], alpha=0.2, linewidth=0)
            ax.plot(ms, erp(ep)[c], color=COLORS[i], linewidth=1.5, label=f"{name} (n={n})")
        if test and len(names) >= 2:
            clusters = cluster_test(conditions[names[0]][:, c], conditions[names[1]][:, c], n_perm=n_perm)
            results[ch] = clusters
            for cl in clusters:
                if cl["p"] < 0.05:
                    ax.axvspan(ms[cl["start"]], ms[cl["stop"] - 1], ymin=0, ymax=0.03, color="k")
                    ax.text(ms[cl["start"]], 0.04, f"p={cl['p']:.3f}", transform=ax.get_xaxis_transform(),
                            fontsize=7)
        _decorate(ax, times, ch, windows, xlabel=LAYOUT[ch][0] == 1)
        if event != "stimulus":
            ax.set_xlabel(f"time after {event} [ms]" if LAYOUT[ch][0] == 1 else "")
        ax.legend(frameon=False, fontsize=7, loc="lower left")
    if windows:
        _headroom(axes)
    fig.tight_layout()
    return fig, results


def plot_difference(times: np.ndarray, a: np.ndarray, b: np.ndarray, title: str, n_boot: int = 1000,
                    windows: bool | dict = True):
    """Difference wave D(τ) = ERP_a − ERP_b with 95 % bootstrap band.

    Trials of a and b are resampled independently, so the band is the
    uncertainty of the difference itself.
    """
    fig, axes = _axes(title)
    rng = np.random.default_rng(0)
    boots = np.array([np.nanmean(a[rng.integers(0, len(a), len(a))], axis=0)
                      - np.nanmean(b[rng.integers(0, len(b), len(b))], axis=0) for _ in range(n_boot)])
    lo, hi = np.nanpercentile(boots, [2.5, 97.5], axis=0)
    diff = erp(a) - erp(b)
    for c, ch in enumerate(CHANNELS.values()):
        ax = axes[ch]
        ax.fill_between(times * 1e3, lo[c], hi[c], color="0.6", alpha=0.3, linewidth=0, label="95 % CI")
        ax.plot(times * 1e3, diff[c], color="k", linewidth=1.5, label="difference")
        _decorate(ax, times, ch, windows, xlabel=LAYOUT[ch][0] == 1)
        ax.legend(frameon=False, fontsize=7, loc="lower left")
    _headroom(axes)
    fig.tight_layout()
    return fig


def plot_erp_image(times: np.ndarray, ep: np.ndarray, title: str, order: np.ndarray | None = None,
                   markers_s: np.ndarray | None = None, vlim: float | None = None, smooth: int = 3):
    """ERP image: every row one trial, colour = voltage (red positive, blue negative).

    Rows are sorted by ``order`` (e.g. reaction time) and smoothed with a moving
    average over ``smooth`` neighbouring trials, which shows whether a deflection
    is present in single trials or only in the mean. ``markers_s`` (e.g. RT)
    are drawn as black dots. Rejected trials are left out per channel.
    """
    order = np.arange(len(ep)) if order is None else np.argsort(order, kind="stable")
    fig, axes = _axes(title, sharey=False)
    images = {}
    for c, ch in enumerate(CHANNELS.values()):
        rows = [k for k in order if np.isfinite(ep[k, c, 0])]
        img = ep[rows, c]
        if smooth > 1 and len(img) >= smooth:
            kernel = np.ones(smooth) / smooth
            img = np.apply_along_axis(lambda col: np.convolve(col, kernel, mode="same"), 0, img)
        images[ch] = (rows, img)
    # colour scale from the smoothed images, so heavy smoothing does not leave them pale
    shown = [img for _, img in images.values() if len(img)]
    lim = vlim or (np.nanpercentile(np.abs(np.concatenate(shown)), 98) if shown else 1.0)
    im = None
    for c, ch in enumerate(CHANNELS.values()):
        ax = axes[ch]
        rows, img = images[ch]
        ax.set_title(ch, loc="left", fontsize=10)
        if not rows:                                     # e.g. TP10 railing in every trial
            ax.text(0.5, 0.5, "no clean trials", transform=ax.transAxes, ha="center", color="0.4")
            continue
        im = ax.imshow(img, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, origin="lower",
                       extent=[times[0] * 1e3, times[-1] * 1e3, 0, len(rows)], interpolation="nearest")
        if markers_s is not None:
            ax.plot(markers_s[rows] * 1e3, np.arange(len(rows)) + 0.5, ".", color="k", ms=3)
        ax.axvline(0, color="k", linewidth=0.8)
        ax.set_ylabel("trial (sorted)")
        if LAYOUT[ch][0] == 1:
            ax.set_xlabel("time after stimulus [ms]")
    if im is not None:
        fig.colorbar(im, ax=list(axes.values()), label="µV", shrink=0.8)
    return fig


def plot_ersp(times: np.ndarray, freqs: np.ndarray, maps: np.ndarray, title: str,
              significant: np.ndarray | None = None, vlim: float | None = None, event: str = "stimulus"):
    """ERSP heat maps (channels, freqs, times) in dB, panels laid out like the head.

    Red = more power than in the baseline (ERS), blue = less (ERD), white = 0 dB.
    Log frequency axis; black contours enclose significant clusters (p < 0.05).
    Dotted white lines: band limits of theta/alpha/beta.
    """
    from ps_eeg.analysis.tf import BANDS

    fig, axes = _axes(title)
    lim = vlim or max(1.0, float(np.nanpercentile(np.abs(maps), 99)))
    for c, ch in enumerate(CHANNELS.values()):
        ax = axes[ch]
        im = ax.pcolormesh(times * 1e3, freqs, maps[c], cmap="RdBu_r", vmin=-lim, vmax=lim, shading="nearest")
        if significant is not None and significant[c].any():
            ax.contour(times * 1e3, freqs, significant[c].astype(float), levels=[0.5], colors="k", linewidths=1)
        for name, (lo, hi) in BANDS.items():
            ax.axhline(lo, color="w", linestyle=":", linewidth=0.7)
            ax.text(times[-1] * 1e3, np.sqrt(lo * hi), f" {name}", fontsize=7, va="center", ha="left",
                    clip_on=False)
        ax.axvline(0, color="k", linewidth=0.8)
        ax.set_yscale("log")
        ax.set_yticks([4, 8, 13, 20, 30, 40], ["4", "8", "13", "20", "30", "40"])
        ax.yaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_title(ch, loc="left", fontsize=10)
        ax.set_ylabel("frequency [Hz]")
        if LAYOUT[ch][0] == 1:
            ax.set_xlabel(f"time after {event} [ms]")
    fig.colorbar(im, ax=list(axes.values()), label="ERSP [dB]", shrink=0.8)
    return fig


def plot_band_courses(times: np.ndarray, conditions: dict[str, np.ndarray], title: str,
                      baseline: tuple[float, float] | None, n_boot: int = 1000, n_perm: int = 1000,
                      event: str = "stimulus", noise: np.ndarray | None = None):
    """Band power over time (single-trial dB, trials × channels × times) per condition.

    Coloured band: 95 % bootstrap CI over trials. Grey band: noise floor = ±2σ of the
    mean course inside the baseline window (how much it fluctuates without a stimulus);
    grey bar at the top: baseline window (only if it lies on this time axis).
    ``noise`` (one value per channel) replaces the noise floor, e.g. for response-locked
    data whose baseline lies before the stimulus and not on this axis.
    Black bar at the bottom: cluster p < 0.05, only drawn for exactly two conditions.
    """
    from ps_eeg.analysis.tf import cluster_test_nd

    fig, axes = _axes(title)
    names = list(conditions)
    ms = times * 1e3
    for c, ch in enumerate(CHANNELS.values()):
        ax = axes[ch]
        if noise is not None:
            nf = noise[c]
        else:
            bl = (times >= baseline[0]) & (times < baseline[1])
            nf = 2 * np.nanstd(np.nanmean(conditions[names[0]][:, c], axis=0)[bl])
            ax.axvspan(baseline[0] * 1e3, baseline[1] * 1e3, ymin=0.97, color=NOISE,
                       label="baseline window" if c == 0 else None)
        ax.axhspan(-nf, nf, color=NOISE, alpha=0.15, linewidth=0,
                   label="noise floor (±2σ in baseline)" if c == 0 else None)
        for i, (name, x) in enumerate(conditions.items()):
            n = int(np.isfinite(x[:, c, 0]).sum())
            lo, hi = bootstrap_ci(x[:, [c]], n_boot=n_boot)[:, 0]
            ax.fill_between(ms, lo, hi, color=COLORS[i], alpha=0.2, linewidth=0)
            ax.plot(ms, np.nanmean(x[:, c], axis=0), color=COLORS[i], linewidth=1.5, label=f"{name} (n={n})")
        if len(names) == 2:
            mask, _ = cluster_test_nd(conditions[names[0]][:, c], conditions[names[1]][:, c], n_perm=n_perm)
            labels, n_clusters = ndimage.label(mask)
            for lab in range(1, n_clusters + 1):
                idx = np.flatnonzero(labels == lab)
                ax.axvspan(ms[idx[0]], ms[idx[-1]], ymin=0, ymax=0.03, color="k")
        ax.axvline(0, color="k", linewidth=0.8)
        ax.axhline(0, color="k", linewidth=0.5)
        ax.set_title(ch, loc="left", fontsize=10)
        ax.set_xlim(ms[0], ms[-1])
        ax.set_ylabel("power [dB]")
        if LAYOUT[ch][0] == 1:
            ax.set_xlabel(f"time after {event} [ms]")
        ax.legend(frameon=False, fontsize=7, loc="lower left")
    fig.tight_layout()
    return fig


def plot_erd_ers(times: np.ndarray, conditions: dict[str, tuple[np.ndarray, np.ndarray]], title: str,
                 reference: tuple[float, float] | None, event: str = "stimulus"):
    """ERD/ERS [%] per channel and condition, laid out like the head.

    ``conditions``: label → (curve (channels, times), bootstrap curves (n_boot, channels, times)).
    Background: light red above 0 = ERS (more power than in the reference),
    light blue below 0 = ERD (less power). Coloured band: 95 % bootstrap interval.
    Grey bar at the top: reference window (if it lies on this time axis).
    Each panel has its own y-scale: percent values of a channel with a strong artefact
    (thousands of %) would otherwise flatten the other channels.
    """
    fig, axes = _axes(title, sharey=False)
    ms = times * 1e3
    for c, ch in enumerate(CHANNELS.values()):
        ax = axes[ch]
        for i, (name, (curve, boot)) in enumerate(conditions.items()):
            lo, hi = np.nanpercentile(boot[:, c], [2.5, 97.5], axis=0)
            ax.fill_between(ms, lo, hi, color=COLORS[i], alpha=0.2, linewidth=0)
            ax.plot(ms, curve[c], color=COLORS[i], linewidth=1.5, label=name)
        if reference is not None:
            ax.axvspan(reference[0] * 1e3, reference[1] * 1e3, ymin=0.97, color=NOISE,
                       label="reference window" if c == 0 else None)
        ax.axvline(0, color="k", linewidth=0.8)
        ax.axhline(0, color="k", linewidth=0.8)
        ax.set_title(ch, loc="left", fontsize=10)
        ax.set_xlim(ms[0], ms[-1])
        ax.set_ylabel("ERD/ERS [%]")
        if LAYOUT[ch][0] == 1:
            ax.set_xlabel(f"time after {event} [ms]")
        ax.legend(frameon=False, fontsize=7, loc="lower left")
    for ax in axes.values():  # shade once the final limits are known
        lo, hi = ax.get_ylim()
        lo, hi = min(lo, -10.0), max(hi, 10.0)
        ax.axhspan(0, hi, color=ERS_COLOR, alpha=0.06, linewidth=0, zorder=0)
        ax.axhspan(lo, 0, color=ERD_COLOR, alpha=0.06, linewidth=0, zorder=0)
        ax.text(0.995, 0.97, "ERS", transform=ax.transAxes, ha="right", va="top", fontsize=8, color=ERS_COLOR)
        ax.text(0.995, 0.03, "ERD", transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=ERD_COLOR)
        ax.set_ylim(lo, hi)
    fig.tight_layout()
    return fig


def plot_itc(times: np.ndarray, freqs: np.ndarray, maps: np.ndarray, n: np.ndarray, title: str,
             significant: np.ndarray | None = None, vmax: float | None = None, event: str = "stimulus"):
    """ITC heat maps (channels, freqs, times), panels laid out like the head.

    White = random phase, dark blue = consistent phase. The colour bar marks the
    chance level (bias ≈ 0.89/√N, dotted) and the Rayleigh threshold (p < 0.05
    per point, dashed) for the smallest trial number ``n`` of the four channels.
    Black contours: clusters significant after correction (p < 0.05).
    """
    from ps_eeg.analysis.tf import BANDS, itc_bias, itc_threshold

    fig, axes = _axes(title)
    top = vmax or max(0.5, float(np.nanpercentile(maps, 99.5)))
    for c, ch in enumerate(CHANNELS.values()):
        ax = axes[ch]
        im = ax.pcolormesh(times * 1e3, freqs, maps[c], cmap="Blues", vmin=0, vmax=top, shading="nearest")
        if significant is not None and significant[c].any():
            ax.contour(times * 1e3, freqs, significant[c].astype(float), levels=[0.5], colors="k", linewidths=1)
        for name, (lo, hi) in BANDS.items():
            ax.axhline(lo, color="0.5", linestyle=":", linewidth=0.7)
            ax.text(times[-1] * 1e3, np.sqrt(lo * hi), f" {name}", fontsize=7, va="center", ha="left",
                    clip_on=False)
        ax.axvline(0, color="k", linewidth=0.8)
        ax.set_yscale("log")
        ax.set_yticks([4, 8, 13, 20, 30, 40], ["4", "8", "13", "20", "30", "40"])
        ax.yaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_title(f"{ch} (N={int(n[c])})", loc="left", fontsize=10)
        ax.set_ylabel("frequency [Hz]")
        if LAYOUT[ch][0] == 1:
            ax.set_xlabel(f"time after {event} [ms]")
    cb = fig.colorbar(im, ax=list(axes.values()), label="ITC", shrink=0.8)
    n_min = int(np.min(n))
    cb.ax.axhline(itc_bias(n_min), color="k", linestyle=":", linewidth=1.5)
    cb.ax.axhline(itc_threshold(n_min), color="k", linestyle="--", linewidth=1.5)
    # labels left of the bar, so they never collide with the tick labels on the right
    cb.ax.text(-0.15, itc_threshold(n_min), "p<.05", transform=cb.ax.get_yaxis_transform(), fontsize=7,
               va="center", ha="right")
    cb.ax.text(-0.15, itc_bias(n_min), "chance", transform=cb.ax.get_yaxis_transform(), fontsize=7,
               va="center", ha="right")
    return fig


def plot_itc_courses(times: np.ndarray, conditions: dict[str, tuple[np.ndarray, np.ndarray]], title: str,
                     event: str = "stimulus"):
    """Band ITC over time per condition: label → (ITC (channels, times), N per channel).

    Dotted line: chance level ≈ 0.89/√N; dashed line: Rayleigh threshold (p < 0.05
    per point), both in the colour of the condition because they depend on N.
    """
    from ps_eeg.analysis.tf import itc_bias, itc_threshold

    fig, axes = _axes(title)
    ms = times * 1e3
    for c, ch in enumerate(CHANNELS.values()):
        ax = axes[ch]
        for i, (name, (curve, n)) in enumerate(conditions.items()):
            ax.plot(ms, curve[c], color=COLORS[i], linewidth=1.5, label=f"{name} (N={int(n[c])})")
            ax.axhline(itc_threshold(int(n[c])), color=COLORS[i], linestyle="--", linewidth=0.9)
            ax.axhline(itc_bias(int(n[c])), color=COLORS[i], linestyle=":", linewidth=0.9)
        ax.axvline(0, color="k", linewidth=0.8)
        ax.set_title(ch, loc="left", fontsize=10)
        ax.set_xlim(ms[0], ms[-1])
        ax.set_ylabel("ITC")
        if LAYOUT[ch][0] == 1:
            ax.set_xlabel(f"time after {event} [ms]")
        ax.legend(frameon=False, fontsize=7, loc="upper right")
    # shared y-axis from 0 to the highest curve or threshold of all panels
    top = max([np.nanmax(curve) for curve, _ in conditions.values() if np.isfinite(curve).any()]
              + [float(itc_threshold(int(max(1, np.nanmin(n))))) for _, n in conditions.values()], default=1.0)
    axes["AF7"].set_ylim(0, 1.1 * top)
    axes["AF7"].text(0.01, 0.97, "dashed: p < .05 (Rayleigh)   dotted: chance", transform=axes["AF7"].transAxes,
                     fontsize=7, va="top")
    fig.tight_layout()
    return fig
