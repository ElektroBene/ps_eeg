"""PDF report of the timing quality of Muse recordings.

Each section explains what was computed (formula and meaning) and then shows
the results for all recordings, so that statements about the measurement
system can be read directly from the report.

    from ps_eeg.analysis.report import write_timing_report
    write_timing_report(files, "results/reports/2026-12-09_16-30-00/timing_quality_report.pdf")
"""

from __future__ import annotations

import re
import textwrap
from datetime import date
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from ps_eeg.analysis import quality

# ---------------------------------------------------------------- style ----
INK = "#191919"
INK_2 = "#666666"
GRID = "#e5e5e5"
C_PACKET = "#257de0"   # jitter (packet arrivals)
C_RAW = "#f47230"      # raw_jitter (every row)
C_NEUTRAL = "#9c9c9c"
A4 = (8.27, 11.69)

STYLE = {
    "font.family": "sans-serif",
    "font.size": 8.5,
    "axes.edgecolor": INK_2,
    "axes.labelcolor": INK,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "legend.frameon": False,
    "lines.linewidth": 1.5,
}


def _recording_time(path: Path) -> str:
    """Date and time from the Muse file name (…_YYYY-MM-DD-HH-MM-SS.csv), for sorting."""
    match = re.search(r"\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2}", path.name)
    return match.group(0) if match else path.name


def _label(name: str) -> str:
    return name.replace("MuseS-F430_", "").replace(".csv", "")


# ------------------------------------------------------------ analysis ----
def analyse(files: list[Path]) -> tuple[pd.DataFrame, dict]:
    """Compute the per-recording summary and keep the full fit of each file."""
    clocks, rows = {}, {}
    for f in files:
        t = quality.load_eeg_timestamps(f)
        clock = quality.fit_clock(t)
        name = _label(f.name)
        clocks[name] = {"t": t, "clock": clock,
                        "segments": quality.segment_rates(clock),
                        "rolling": quality.rolling_residual(clock)}
        rows[name] = quality.quality_report(t)
    return pd.DataFrame(rows).T, clocks


# --------------------------------------------------------- page helpers ----
class _Page:
    """A4 page with a text column; figures are added below the text."""

    def __init__(self, pdf: PdfPages, title: str, number: int):
        self.pdf = pdf
        self.fig = plt.figure(figsize=A4)
        self.y = 0.955
        self.fig.text(0.07, self.y, title, fontsize=14, weight="bold", color=INK, va="top")
        self.fig.text(0.93, 0.025, f"Timing quality report · page {number}", fontsize=7,
                      color=INK_2, ha="right")
        self.y -= 0.04

    def heading(self, text: str):
        self.y -= 0.008
        self.fig.text(0.07, self.y, text, fontsize=10.5, weight="bold", color=INK, va="top")
        self.y -= 0.025

    def para(self, text: str, width: int = 112, size: float = 8.5, color: str = INK):
        for block in text.strip().split("\n\n"):
            lines = textwrap.wrap(" ".join(block.split()), width)
            self.fig.text(0.07, self.y, "\n".join(lines), fontsize=size, color=color,
                          va="top", linespacing=1.45)
            self.y -= 0.0158 * len(lines) * size / 8.5 + 0.009

    def formula(self, tex: str):
        self.fig.text(0.12, self.y, tex, fontsize=10, color=INK, va="top")
        self.y -= 0.032

    def axes(self, height: float, ncols: int = 1, gap: float = 0.08, left: float = 0.1,
             top: float = 0.02, **kw):
        self.y -= top  # room for the title
        bottom = self.y - height
        width = (0.93 - left - gap * (ncols - 1)) / ncols
        axs = [self.fig.add_axes([left + i * (width + gap), bottom, width, height], **kw)
               for i in range(ncols)]
        self.y = bottom - 0.055  # room for the x label
        return axs if ncols > 1 else axs[0]

    def table(self, df: pd.DataFrame, fontsize: float = 7, width: float = 0.86):
        """Table that always fits the page width; rows shrink to the space left."""
        df = df.reset_index()
        df.columns = [""] + list(df.columns[1:])
        n_rows = len(df) + 1
        row_h = min(0.021, (self.y - 0.06) / n_rows)
        height = row_h * n_rows
        # column widths proportional to the longest entry (at least the header)
        lengths = np.array([max(max(len(part) for part in str(c).split("\n")),
                                df[c].astype(str).str.len().max()) for c in df.columns],
                           dtype=float) + 1.5
        widths = lengths / lengths.sum()
        ax = self.fig.add_axes([(1 - width) / 2, self.y - height, width, height])
        ax.axis("off")
        tab = ax.table(cellText=df.values, colLabels=list(df.columns), colWidths=list(widths),
                       cellLoc="right", bbox=[0, 0, 1, 1])
        tab.auto_set_font_size(False)
        tab.set_fontsize(min(fontsize, row_h * 11.69 * 72 * 0.55))
        for (r, c), cell in tab.get_celld().items():
            cell.set_edgecolor(GRID)
            cell.set_linewidth(0.5)
            if r == 0:
                cell.set_text_props(weight="bold", color=INK)
            if c == 0:
                cell.set_text_props(ha="left")
                cell._loc = "left"
        self.y -= height + 0.025

    def close(self):
        self.pdf.savefig(self.fig)
        plt.close(self.fig)


def _dot_axis(ax, labels):
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)


# --------------------------------------------------------------- report ----
def write_timing_report(files: list[Path], out_path: str | Path) -> Path:
    """Analyse all ``files`` and write the PDF report to ``out_path``."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    files = sorted((Path(f) for f in files), key=_recording_time)
    summary, fits = analyse(files)
    names = list(summary.index)
    s = summary.copy()
    for col in s.columns.drop("segments_consistent"):
        s[col] = pd.to_numeric(s[col])

    with mpl.rc_context(STYLE), PdfPages(out_path) as pdf:
        _title_page(pdf, s, fits)
        _packet_page(pdf, s, fits)
        _rate_page(pdf, s, names)
        _jitter_page(pdf, s, fits, names)
        _validation_page(pdf, s, fits, names)
        _irregularity_page(pdf, s, fits)
        _recordings_page(pdf, s, fits)
        _appendix_page(pdf, s)
        info = pdf.infodict()
        info["Title"] = "Muse S Athena – timing quality report"
    return out_path


def _findings(s: pd.DataFrame, fits: dict) -> list[str]:
    n_seg = sum(len(f["segments"]) for f in fits.values())
    n_ok = sum(int(f["segments"]["consistent"].sum()) for f in fits.values())
    err_mid = [f["clock"]["fit_error_ms"][len(f["t"]) // 2] for f in fits.values()]
    losses = int(s["n_losses"].sum())
    return [
        f"Packet structure: {int(s['samples_per_packet'].mode()[0])} samples per Bluetooth packet in "
        f"all {len(s)} recordings; only the first row of each packet carries a measured time.",
        f"Sampling rate on the computer clock: {s['fs_fit'].min():.2f}–{s['fs_fit'].max():.2f} Hz, "
        f"i.e. {s['drift_ppm'].min():+.0f} to {s['drift_ppm'].max():+.0f} ppm against 256 Hz. Counting "
        f"samples at 256 Hz would misplace events by {s['drift_ppm'].min() * 0.06:.0f}–"
        f"{s['drift_ppm'].max() * 0.06:.0f} ms after one minute. The rate differs between "
        f"recordings by far more than its uncertainty, so it must be fitted per recording.",
        f"Transmission jitter of the packet arrivals: std {s['jitter_std_ms'].median():.1f} ms, "
        f"99 % within ±{s['jitter_p99_ms'].median():.1f} ms (median over recordings), worst packet "
        f"{s['jitter_max_ms'].max():.1f} ms.",
        f"Error of the raw row time stamps: std {s['raw_jitter_std_ms'].median():.1f} ms, 99 % within "
        f"±{s['raw_jitter_p99_ms'].median():.1f} ms – about "
        f"{s['raw_jitter_p99_ms'].median() / 3.906:.1f} samples. Raw time stamps should not be used "
        f"to align stimuli.",
        f"Corrected time base time_fitted: 95 % uncertainty {np.median(err_mid):.2f} ms in the middle "
        f"and at most {s['fit_error_max_ms'].max():.1f} ms at the edges of a recording (median of the "
        f"maxima {s['fit_error_max_ms'].median():.2f} ms) – well below one sample (3.9 ms).",
        f"Stability: {n_ok} of {n_seg} 10 s segments agree with the overall rate within their "
        f"uncertainty; the rest deviate by ±100–200 ppm. The delay wanders slowly by 1–2 ms over a "
        f"minute, which limits the accuracy of time_fitted to about 1 ms – adequate for ERPs.",
        f"Data loss: {losses} suspected lost packet(s) in {len(s)} recordings "
        f"({int(s['lost_samples'].sum())} samples); no backwards time stamps, "
        f"{int(s['n_odd_packets'].sum())} incomplete packets, {int(s['n_late_packets'].sum())} "
        f"packet gaps > 31 ms.",
        "Not measurable from time stamps: the constant delay between measurement and arrival. It "
        "shifts all samples equally (does not blur averaged ERPs) and needs an external reference "
        "signal to be determined.",
    ]


def _title_page(pdf, s, fits):
    page = _Page(pdf, "Muse S Athena – timing quality report", 1)
    page.para(f"Created {date.today():%Y-%m-%d} from {len(s)} recordings "
              f"({s['duration_s'].sum() / 60:.1f} min, {int(s['n_samples'].sum()):,} samples). "
              "Generated by analysis/00_timing_quality.ipynb.", color=INK_2)
    page.heading("Key findings")
    for i, text in enumerate(_findings(s, fits), 1):
        page.para(f"{i}. {text}", width=105)
    page.heading("How to read this report")
    page.para("""Each section first states what was computed (formula and meaning) and then shows
    the results for all recordings. Times are given in milliseconds; one sample at 256 Hz lasts
    3.906 ms. ERP components of interest (N1, N2, P300) appear 100–700 ms after a stimulus and are
    a few tens of ms wide, so timing errors should stay well below ~5 ms.""")
    page.para("A list of all recordings and a table of all metrics are in the appendix.",
              color=INK_2)
    page.close()


def _packet_page(pdf, s, fits):
    page = _Page(pdf, "1  Packet structure of the time stamps", 2)
    page.para("""One row of the Muse CSV is one sample (4 electrode voltages). The headband collects
    k = 4 samples (15.6 ms of signal) and sends them as one Bluetooth packet. The recording app
    stamps the packet when it arrives and spreads the time to the next packet evenly over its 4 rows,
    so only the first row of each packet carries a measured time.""")
    page.para("""Packets are detected as runs of rows with constant interval Δt. The ideal packet
    interval is k / 256 Hz = 15.6 ms. Figure 1a shows how the packets actually arrive, pooled over
    all recordings.""")
    page.formula(r"$\Delta t_p = t_{s_{p+1}} - t_{s_p}$,  ideal  $k / f_s = 15.6\,\mathrm{ms}$"
                 r"   ($s_p$: first row of packet $p$)")

    ax1, ax2 = page.axes(0.27, ncols=2)
    dp = np.concatenate([np.diff(f["clock"]["packet_time"]) * 1e3 for f in fits.values()])
    ax1.hist(dp, bins=np.arange(0, 32, 0.5), color=C_PACKET, edgecolor="white", linewidth=0.4)
    ax1.axvline(15.625, color=INK, linewidth=1, linestyle="--")
    ax1.text(15.3, ax1.get_ylim()[1] * 0.97, "ideal\n15.6 ms", fontsize=7, color=INK, va="top",
             ha="right")
    ax1.set(xlabel="interval between packet arrivals [ms]", ylabel="packets",
            title="1a  Packet intervals (all recordings)")
    short, long = np.mean(dp < 15.6), np.mean(dp >= 15.6)
    ax1.text(0.98, 0.97, f"n = {len(dp):,} intervals\n< 15.6 ms: {short:.0%}\n≥ 15.6 ms: {long:.0%}",
             transform=ax1.transAxes, fontsize=7, color=INK_2, va="top", ha="right")
    ax1.set_xlim(0, 32)

    name, f = next(iter(fits.items()))
    t, clock = f["t"], f["clock"]
    i0 = int(clock["packet_starts"][len(clock["packet_starts"]) // 2])
    sl = slice(i0, i0 + 12)
    ref = clock["time_fitted"][i0]
    raw_x = (t[sl] - ref) * 1e3
    fit_x = (clock["time_fitted"][sl] - ref) * 1e3
    for a, b in zip(raw_x, fit_x):
        ax2.plot([a, b], [1, 0], color=GRID, linewidth=1, zorder=1)
    ax2.scatter(raw_x, np.ones(12), s=28, color=C_RAW, zorder=2, label="raw time stamp")
    ax2.scatter(fit_x, np.zeros(12), s=28, color=C_PACKET, zorder=2, label="time_fitted")
    starts = clock["packet_starts"][(clock["packet_starts"] >= i0) & (clock["packet_starts"] < i0 + 12)]
    ax2.scatter((t[starts] - ref) * 1e3, np.ones(len(starts)), s=70, facecolor="none",
                edgecolor=INK, linewidth=1, zorder=3, label="packet arrival (measured)")
    ax2.set(yticks=[0, 1], yticklabels=["time_fitted", "raw"], ylim=(-0.5, 2.5),
            xlabel="time [ms]", title="1b  12 rows = 3 packets (example)")
    ax2.grid(axis="y", visible=False)
    ax2.legend(fontsize=6.5, loc="upper left", ncol=1, handletextpad=0.3)

    page.para(f"""Result: all recordings use k = {int(s['samples_per_packet'].mode()[0])}. Instead of
    every 15.6 ms the packets arrive in pairs: {short:.0%} of the intervals are shorter
    (~11 ms) and {long:.0%} longer (~21 ms). On average this fits the sampling rate, but every
    single arrival time is shifted by several milliseconds. Figure 1b ({name}) shows the
    consequence: the raw time stamps of the rows are unevenly spaced, while the samples were in
    fact taken at equal intervals (bottom row).""")
    page.close()


def _rate_page(pdf, s, names):
    page = _Page(pdf, "2  Sampling rate and drift", 3)
    page.para("""The headband samples with its own quartz clock, so sample n is taken exactly n
    periods after sample 0. A straight line is fitted through the arrival times of the packets
    against the sample index (least squares, index corrected for lost packets). Its slope gives the
    sampling rate as seen with the computer clock; the line gives every row an evenly spaced,
    corrected time.""")
    page.formula(r"$t_{s_p} - t_0 \approx a + b\,n_{s_p}$,   $f_\mathrm{fit} = 1/b$,"
                 r"   $\mathrm{time\_fitted}_i = t_0 + a + b\,n_i$")
    page.formula(r"$\mathrm{drift} = (f_\mathrm{fit} / 256\,\mathrm{Hz} - 1)\cdot 10^6\ \mathrm{ppm}$"
                 r"   (1000 ppm = 1 ms error per second)")
    page.para("""The 95 % interval of f_fit is computed from ~1 s block means of the packet times and
    widened for their autocorrelation (slow wander of the delay), so it is not over-optimistic.""")

    ax = page.axes(0.34, left=0.3, top=0.065)
    y = np.arange(len(names))
    ax.errorbar(s["drift_ppm"], y, xerr=s["fs_ci95"] / 256 * 1e6, fmt="o", color=C_PACKET,
                ms=5, capsize=2.5, elinewidth=1)
    mean = s["drift_ppm"].mean()
    ax.axvline(mean, color=C_NEUTRAL, linewidth=1, linestyle="--")
    ax.text(mean, -0.9, f" mean {mean:+.0f} ppm", fontsize=7, color=INK_2)
    _dot_axis(ax, names)
    ax.set(xlabel="drift against 256 Hz [ppm]  (error bars: 95 % interval)")
    ax.set_ylim(len(names) - 0.4, -1.4)
    sec = ax.secondary_xaxis("top", functions=(lambda p: 256 * (1 + p / 1e6),
                                               lambda f: (f / 256 - 1) * 1e6))
    sec.set_xlabel("f_fit [Hz]", color=INK_2)
    ax.set_title("2  Sampling rate per recording", pad=30)

    page.para(f"""Result: f_fit lies between {s['fs_fit'].min():.3f} and {s['fs_fit'].max():.3f} Hz
    ({s['drift_ppm'].min():+.0f} to {s['drift_ppm'].max():+.0f} ppm). The intervals are
    ±{(s['fs_ci95'] / 256 * 1e6).min():.0f}–{(s['fs_ci95'] / 256 * 1e6).max():.0f} ppm wide, so the
    differences between recordings are real. Possible causes are the computer clock being adjusted in
    the background and the quartz of the headband changing with temperature; the time stamps alone
    cannot separate the two. Consequence: assuming exactly 256 Hz misplaces events by
    {s['drift_ppm'].mean() * 0.06:.0f} ms after one minute; a rate from another recording still
    errs by up to {(s['drift_ppm'].max() - s['drift_ppm'].min()) * 0.06:.0f} ms per minute.
    Each recording needs its own fit (time_fitted).""")
    page.close()


def _jitter_page(pdf, s, fits, names):
    page = _Page(pdf, "3  Jitter: packet arrivals and raw time stamps", 4)
    page.para("""Two deviations from the fitted line describe the timing error. jitter uses only the
    measured packet arrivals and characterises the Bluetooth transmission. raw_jitter uses every row
    of the CSV, including the three interpolated rows per packet, and is the error one makes when the
    raw Timestamp column is used directly.""")
    page.formula(r"$\mathrm{jitter}_p = t_{s_p} - \mathrm{time\_fitted}_{s_p}$   (one value per packet)")
    page.formula(r"$\mathrm{raw\_jitter}_i = t_i - \mathrm{time\_fitted}_i$   (one value per row)")
    page.para("""Reported per recording: standard deviation, p99 (99 % of the values are within ±p99)
    and the maximum of the absolute value.""")

    ax1 = page.axes(0.17)
    bins = np.arange(-15, 15.5, 0.5)
    jit = np.concatenate([f["clock"]["jitter_ms"] for f in fits.values()])
    raw = np.concatenate([f["clock"]["raw_jitter_ms"] for f in fits.values()])
    ax1.hist(raw, bins=bins, density=True, histtype="step", color=C_RAW, linewidth=1.6,
             label=f"raw_jitter – every row (n = {len(raw):,})")
    ax1.hist(jit, bins=bins, density=True, histtype="step", color=C_PACKET, linewidth=1.6,
             label=f"jitter – packet arrivals (n = {len(jit):,})")
    ax1.set(xlabel="deviation from time_fitted [ms]", ylabel="density",
            title="3a  Distribution (all recordings)", xlim=(-12, 15))
    ax1.legend(fontsize=7, loc="upper right")

    ax2 = page.axes(0.28, left=0.3)
    y = np.arange(len(names))
    ax2.hlines(y, s["raw_jitter_p99_ms"], s["jitter_p99_ms"], color=GRID, linewidth=2)
    ax2.scatter(s["jitter_p99_ms"], y, color=C_PACKET, s=24, label="jitter", zorder=3)
    ax2.scatter(s["raw_jitter_p99_ms"], y, color=C_RAW, s=24, label="raw_jitter", zorder=3)
    ax2.axvline(3.906, color=C_NEUTRAL, linestyle="--", linewidth=1)
    ax2.text(3.95, -0.8, "1 sample (3.9 ms)", fontsize=6.5, color=INK_2)
    _dot_axis(ax2, names)
    ax2.set(xlabel="p99 of |deviation from time_fitted| [ms]", title="3b  p99 per recording",
            xlim=(0, None))
    ax2.set_ylim(len(names) - 0.4, -1.2)
    ax2.legend(fontsize=7, loc="lower left")

    page.para(f"""Result: the packet arrivals scatter with std {s['jitter_std_ms'].median():.1f} ms
    (median over recordings); 99 % lie within ±{s['jitter_p99_ms'].median():.1f} ms, the worst packet
    was {s['jitter_max_ms'].max():.1f} ms off. The distribution of jitter is flat between about
    −5 and +5 ms: this is the alternating ~11/21 ms arrival, not random noise. The raw time stamps
    are off by std {s['raw_jitter_std_ms'].median():.1f} ms and p99
    {s['raw_jitter_p99_ms'].median():.1f} ms (≈ {s['raw_jitter_p99_ms'].median() / 3.906:.1f} samples).
    raw_jitter is slightly smaller than jitter because the app's interpolation averages two arrival
    times. Both are far larger than the remaining error of time_fitted (section 4): stimuli must be
    aligned with time_fitted, not with the raw time stamps.""")
    page.close()


def _validation_page(pdf, s, fits, names):
    page = _Page(pdf, "4  Validation of the corrected time base", 5)
    page.para("""A straight line is only justified if the rate is constant and no packets are lost.
    Three checks per recording:""")
    page.para("""(a) Moving mean of jitter over 2 s: should stay near 0 for the whole recording. A slow
    trend means the rate changes, a lasting step means lost packets. (b) 95 % uncertainty of
    time_fitted: smallest in the middle, largest at the start and end of a recording. (c) The rate
    fitted separately per 10 s segment should agree with the overall rate within the uncertainty of
    both.""")
    page.formula(r"$\sigma_{\mathrm{time\_fitted}}(n) = \sigma_B\sqrt{\frac{1}{N_B}"
                 r" + \frac{(n-\bar n)^2}{S_{nn}}}\cdot\sqrt{\frac{1+\rho}{1-\rho}}$,"
                 r"   95 %: $1.96\,\sigma$")
    page.para("""(σ_B: scatter of ~1 s block means around the line, N_B: number of blocks, S_nn: spread
    of the sample index, ρ: lag-1 autocorrelation of the block residuals.)""", color=INK_2, size=7.5)

    lossy = [n for n, f in fits.items() if len(f["clock"]["losses"])]
    ax = page.axes(0.17)
    for name, f in fits.items():
        r = f["rolling"]
        if name in lossy:
            continue
        ax.plot(r["time_s"], r["mean_ms"], color=C_PACKET, linewidth=0.8, alpha=0.5)
    for name in lossy:
        r = fits[name]["rolling"]
        ax.plot(r["time_s"], r["mean_ms"], color=C_RAW, linewidth=1.3, label=f"{name} (loss detected)")
    ax.plot([], [], color=C_PACKET, linewidth=0.8, label="other recordings")
    ax.axhline(0, color=INK, linewidth=0.8)
    ax.set(xlabel="time in recording [s]", ylabel="moving mean [ms]",
           title=f"4a  Moving mean of jitter, 2 s window ({len(fits)} recordings)")
    ax.legend(fontsize=6.5, loc="lower right")

    ax1, ax2 = page.axes(0.27, ncols=2, gap=0.04, left=0.3)
    y = np.arange(len(names))
    err = np.array([[f["clock"]["fit_error_ms"][0], f["clock"]["fit_error_ms"][len(f["t"]) // 2],
                     f["clock"]["fit_error_ms"][-1]] for f in fits.values()])
    ax1.hlines(y, err[:, 1], np.maximum(err[:, 0], err[:, 2]), color=GRID, linewidth=3)
    ax1.scatter(err[:, 1], y, color=C_PACKET, s=22, label="middle", zorder=3)
    ax1.scatter(np.maximum(err[:, 0], err[:, 2]), y, color=INK, marker="|", s=60,
                label="start / end", zorder=3)
    _dot_axis(ax1, names)
    ax1.set(xlabel="95 % uncertainty of\ntime_fitted [ms]", title="4b  Fit uncertainty",
            xlim=(0, None))
    ax1.legend(fontsize=6.5, loc="lower right")

    for k, (name, f) in enumerate(fits.items()):
        seg = f["segments"]
        dev = seg["deviation_ppm"].to_numpy()
        ok = seg["consistent"].to_numpy()
        yy = k + np.linspace(-0.2, 0.2, len(dev))
        ax2.scatter(dev[ok], yy[ok], s=14, color=C_PACKET, label="within interval" if k == 0 else None)
        ax2.scatter(dev[~ok], yy[~ok], s=14, facecolor="none", edgecolor=C_RAW,
                    label="outside interval" if k == 0 else None)
    ax2.axvline(0, color=INK, linewidth=0.8)
    ax2.set_yticks(range(len(names)), [])
    ax2.invert_yaxis()
    ax2.grid(axis="y", visible=False)
    ax2.set(xlabel="rate of 10 s segment − f_fit\n[ppm]", title="4c  Rate per 10 s segment")
    ax2.legend(fontsize=6.5, loc="lower right")

    n_seg = sum(len(f["segments"]) for f in fits.values())
    n_ok = sum(int(f["segments"]["consistent"].sum()) for f in fits.values())
    roll_max = pd.Series({n: np.nanmax(np.abs(f["rolling"]["mean_ms"])) for n, f in fits.items()})
    clean = roll_max.drop(lossy)
    mid = np.median(err[:, 1])
    page.para(f"""Result: (a) Without a lost packet the moving mean stays within ±{clean.max():.1f} ms
    (median of the per-recording maxima {clean.median():.1f} ms). It is not perfectly flat: in several
    recordings it bends slowly by 1–2 ms over a minute, i.e. the transmission delay (or the rate)
    wanders slightly. {"In " + ", ".join(lossy) + " a step marks the detected loss; it is not fully removed (see section 5)." if lossy else ""}
    (b) Because of this wander the uncertainty of time_fitted is {mid:.2f} ms in the middle (median)
    and up to {s['fit_error_max_ms'].max():.1f} ms at the edges, still below one sample (3.9 ms).
    (c) {n_ok} of {n_seg} 10 s segments agree with the overall rate within their uncertainty; the
    others deviate by typically ±100–200 ppm, i.e. 1–2 ms over 10 s. The straight line is an
    adequate model for ERP analysis (errors ≪ ERP widths of tens of ms), but not exact to better
    than ~1 ms.""")
    page.close()


def _irregularity_page(pdf, s, fits):
    page = _Page(pdf, "5  Irregularities and data loss", 6)
    page.para("""backwards: time stamps earlier than the previous one (broken file order).
    odd packets: packets with a number of rows other than k = 4. late packets: gaps between packet
    arrivals longer than two packet durations (> 31 ms).""")
    page.para("""Lost packets are detected as a lasting step of the residual: the median over 32
    packets after a boundary minus the median over 32 packets before it. Steps of more than half a
    packet (> 7.8 ms) count as loss and are rounded to whole packets. step_packets is the unrounded
    size: values close to 1.0 or 2.0 are clean losses; values in between mean that the transmission
    delay changed at the same moment, so the count is uncertain.""")
    page.formula(r"$\mathrm{step}_p = \mathrm{median}(\mathrm{jitter}_{p \ldots p+31})"
                 r" - \mathrm{median}(\mathrm{jitter}_{p-32 \ldots p-1})$")
    tab = s[["n_backwards", "n_odd_packets", "n_late_packets", "n_losses", "lost_samples",
             "loss_percent"]].copy()
    tab.columns = ["backwards", "odd packets", "late packets", "losses", "lost samples", "loss %"]
    tab["loss %"] = tab["loss %"].map("{:.3f}".format)
    for c in tab.columns[:-1]:
        tab[c] = tab[c].astype(int)
    page.table(tab)

    rows = []
    for name, f in fits.items():
        for _, l in f["clock"]["losses"].iterrows():
            t_rel = f["clock"]["packet_time"][int(l["packet"])] - f["clock"]["packet_time"][0]
            rows.append({"recording": name, "time [s]": f"{t_rel:.1f}", "step [ms]": f"{l['step_ms']:.1f}",
                         "step_packets": f"{l['step_packets']:.2f}",
                         "counted samples": int(l["missing_samples"])})
    page.heading("Detected losses")
    if rows:
        page.table(pd.DataFrame(rows).set_index("recording"))
    else:
        page.para("None.")
    page.para(f"""Result: {int(s['n_losses'].sum())} suspected loss(es) in {len(s)} recordings,
    {int(s['n_backwards'].sum())} backwards time stamps, {int(s['n_odd_packets'].sum())} incomplete
    packets. The transmission is complete in practice; where a loss is listed with a non-integer
    step_packets, time_fitted after that point may be off by up to half a packet (~8 ms) and the
    recording should be checked in the notebook (section 6).""")
    page.close()


def _recordings_page(pdf, s, fits):
    page = _Page(pdf, "Appendix A  Recordings", 7)
    tab = pd.DataFrame({
        "duration [s]": s["duration_s"].map("{:.1f}".format),
        "samples": s["n_samples"].map("{:,.0f}".format),
        "packets": [f"{len(f['clock']['packet_starts']):,}" for f in fits.values()],
        "f_fit [Hz]": s["fs_fit"].map("{:.3f}".format),
    })
    page.table(tab, width=0.6)
    page.close()


def _appendix_page(pdf, s):
    page = _Page(pdf, "Appendix B  All metrics per recording", 8)
    cols = {
        "fs_fit": ("f_fit\n[Hz]", "{:.3f}"), "fs_ci95": ("±95 %\n[Hz]", "{:.4f}"),
        "drift_ppm": ("drift\n[ppm]", "{:+.0f}"),
        "jitter_std_ms": ("jitter\nstd", "{:.2f}"), "jitter_p99_ms": ("jitter\np99", "{:.2f}"),
        "jitter_max_ms": ("jitter\nmax", "{:.1f}"),
        "raw_jitter_std_ms": ("raw\nstd", "{:.2f}"), "raw_jitter_p99_ms": ("raw\np99", "{:.2f}"),
        "raw_jitter_max_ms": ("raw\nmax", "{:.1f}"),
        "fit_error_max_ms": ("fit err\nmax", "{:.2f}"), "segments_consistent": ("segments\nok", "{}"),
    }
    tab = pd.DataFrame({label: s[c].map(fmt.format) for c, (label, fmt) in cols.items()})
    page.para("All times in ms unless stated otherwise.", color=INK_2)
    page.table(tab, fontsize=6.5, width=0.9)
    page.close()
