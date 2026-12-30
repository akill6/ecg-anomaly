"""Plot an ECG window with the alarm episodes shaded (matplotlib only)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ..preprocessing import preprocess
from ..stream.gaps import fill_gaps


def plot_alarms(signal, fs: float, result, start_s: float = 0.0, width_s: float = 30.0,
                ann_samples=None, ann_symbols=None, ax=None):
    """Filtered ECG in ``[start_s, start_s + width_s)``; alarm episodes shaded, alarmed beats
    marked; reference annotations (if given) drawn as small letters under the trace. With ``ax`` the
    window is drawn into that axes (a report page) and no legend is added."""
    n = len(signal)
    a, b = int(max(start_s, 0) * fs), int(min(start_s + width_s, n / fs) * fs)
    pad = int(5 * fs)                                  # filter context outside the window
    lo, hi = max(a - pad, 0), min(b + pad, n)
    y = preprocess(fill_gaps(signal[lo:hi]), fs)[a - lo: b - lo]
    t = np.arange(a, b) / fs
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(11, 3.4))
    else:
        fig = ax.figure
    ax.plot(t, y, color="#2b2b2b", lw=0.8)
    for _, e in result.episodes.iterrows():
        if e.end >= t[0] and e.start <= t[-1]:
            noisy = bool(e.get("noisy", False))
            ax.axvspan(e.start - 0.15, e.end + 0.15, color="#8c8c8c" if noisy else "#e08a2c",
                       alpha=0.30 if noisy else 0.28, lw=0)
    if result.af_episodes is not None:                # irregular rhythm: blue strip at the bottom
        for _, e in result.af_episodes.iterrows():
            if e.end >= t[0] and e.start <= t[-1]:
                ax.axvspan(e.start, e.end, ymin=0, ymax=0.06, color="#3b6fb6", alpha=0.85, lw=0)
    holes = [(s, e) for s, e in result.skipped if e > t[0] and s < t[-1]]
    for s, e in holes:                                # no reliable signal here: cover the trace
        ax.axvspan(s, e, color="#f2d4d4", lw=0, zorder=2.5)
    tab = result.table
    inside = tab[(tab.time_s >= t[0]) & (tab.time_s <= t[-1]) & tab.alarm]
    if len(inside):
        idx = np.clip((inside["sample"].to_numpy() - a), 0, len(y) - 1)
        ax.plot(inside["time_s"], y[idx], "v", color="#c0392b", ms=6, label="alarmed beat")
    ptp = float(np.ptp(y)) or 1.0
    ax.set_ylim(y.min() - 0.22 * ptp, y.max() + 0.08 * ptp)       # room for the strip and the letters
    if ann_samples is not None:
        m = (ann_samples >= a) & (ann_samples < b)
        for s, c in zip(np.asarray(ann_samples)[m], np.asarray(ann_symbols)[m]):
            # reference class letters sit just above the blue strip, inside the plot (not on the ticks)
            ax.text(s / fs, 0.075, str(c), transform=ax.get_xaxis_transform(), ha="center",
                    va="bottom", fontsize=8, color="#8a1f1f" if c not in "NLRej" else "#777")
    ax.set_xlim(t[0], t[-1])
    ax.set_xlabel("time [s]")
    ax.set_ylabel("filtered ECG")
    ax.spines[["top", "right"]].set_visible(False)
    shown = [e for _, e in result.episodes.iterrows() if e.end >= t[0] and e.start <= t[-1]]
    handles = []
    if any(not bool(e.get("noisy", False)) for e in shown):
        handles.append(Patch(color="#e08a2c", alpha=0.28, label="alarm episode"))
    if any(bool(e.get("noisy", False)) for e in shown):
        handles.append(Patch(color="#8c8c8c", alpha=0.30, label="alarm in a noisy stretch (check the signal)"))
    if result.af_episodes is not None and ((result.af_episodes.end >= t[0]) & (result.af_episodes.start <= t[-1])).any():
        handles.append(Patch(color="#3b6fb6", alpha=0.85, label="irregular rhythm"))
    if len(inside):
        handles.append(Line2D([], [], marker="v", ls="", color="#c0392b", label="alarmed beat"))
    if holes:
        handles.append(Patch(color="#f2d4d4", label="no reliable signal (not analysed)"))
    # legend below the plot: it never hides the trace
    if handles and own:
        ax.legend(handles=handles, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2),
                  ncol=min(len(handles), 3), fontsize=12, handlelength=1.8, handleheight=1.1,
                  markerscale=1.5, columnspacing=2.0)
    if own:
        fig.tight_layout()
    return fig


def plot_overview(result, duration_s: float, axes=None):
    """Whole recording at a glance: alarm episodes per time bin (grey = in a noisy stretch) and the
    irregular-rhythm intervals. Shows where to look in a long recording. The bin is 1 minute for
    recordings up to 2 hours and grows so that there are at most about 120 bins. ``axes`` = (bars, strip)
    draws into existing axes (a report page)."""
    total_min = duration_s / 60.0
    bin_min = max(1, int(np.ceil(total_min / 120.0)))
    n_bins = max(int(np.ceil(total_min / bin_min)), 1)
    ep = result.episodes
    mid = ((ep.start + ep.end) / 2 / 60 / bin_min).astype(int).clip(0, n_bins - 1).to_numpy() if len(ep) else np.array([], int)
    noisy = ep.noisy.to_numpy(dtype=bool) if len(ep) else np.array([], bool)
    clean = np.bincount(mid[~noisy], minlength=n_bins)
    noisy_c = np.bincount(mid[noisy], minlength=n_bins)
    x = np.arange(n_bins) * bin_min
    if axes is None:
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 3.4), sharex=True,
                                     gridspec_kw={"height_ratios": [4, 1], "hspace": 0.12})
    else:
        a1, a2 = axes
        fig = a1.figure
    a1.bar(x, clean, width=0.9 * bin_min, align="edge", color="#e08a2c", label="alarm episodes")
    a1.bar(x, noisy_c, width=0.9 * bin_min, align="edge", bottom=clean, color="#8c8c8c",
           label="in a noisy stretch")
    a1.set_ylabel("episodes / min" if bin_min == 1 else f"episodes / {bin_min} min")
    a1.yaxis.get_major_locator().set_params(integer=True)
    if len(ep):
        handles, labels = a1.get_legend_handles_labels()
        keep = [i for i, lab in enumerate(labels) if lab != "in a noisy stretch" or noisy_c.any()]
        # above the axes, so it never lies on a bar
        a1.legend([handles[i] for i in keep], [labels[i] for i in keep], frameon=False,
                  loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, fontsize=10, borderaxespad=0.2)
    else:
        a1.set_ylim(0, 1)
        a1.set_yticks([0])
        a1.text(0.5, 0.5, "No alarm episodes", transform=a1.transAxes, ha="center", va="center",
                color="#6b7385", zorder=3,           # readable over a not-analysed band
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 3})
    if result.af_episodes is not None:
        for _, e in result.af_episodes.iterrows():
            a2.axvspan(e.start / 60, e.end / 60, color="#3b6fb6", alpha=0.85, lw=0)
    for s, e in result.skipped:
        for ax_ in (a1, a2):
            ax_.axvspan(s / 60, e / 60, color="#f2d4d4", lw=0, zorder=0)
    a2.set_yticks([])
    a2.set_ylabel("irregular\nrhythm", rotation=0, ha="right", va="center", fontsize=8)
    a2.set_xlabel("time [min]")
    a2.set_xlim(0, n_bins * bin_min)
    for a in (a1, a2):
        a.spines[["top", "right"]].set_visible(False)
    if axes is None:
        fig.subplots_adjust(left=0.1, right=0.99, top=0.87, bottom=0.17)
    return fig


def plot_expected(t, y, curves, ax=None):
    """The ECG (black) and, for every beat, what the masked autoencoder expected there from the
    neighbouring beats (red). A large gap between the two is what raises the score."""
    fig, ax = plt.subplots(figsize=(11, 3.2)) if ax is None else (ax.figure, ax)
    ax.plot(t, y, color="#2b2b2b", lw=0.8, label="recorded ECG (filtered)")
    for i, (ti, yi) in enumerate(curves):
        ax.plot(ti, yi, color="#c0392b", lw=1.0, alpha=0.85, label=None if i else "expected from the neighbours")
    if len(t):
        ax.set_xlim(t[0], t[-1])
    ax.set_xlabel("time [s]")
    ax.set_ylabel("filtered ECG")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=12)
    fig.tight_layout()
    return fig
