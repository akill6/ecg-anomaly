"""A PDF report of one analysis: verdict, statistics, the findings with the ECG around each (matplotlib only)."""

from __future__ import annotations

import io
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from .plot import plot_alarms, plot_overview  # noqa: E402
from .summary import Summary, clock, verdict_title  # noqa: E402

DISCLAIMER = ("Research tool, not a medical device. The findings are hints for a specialist, not a "
              "diagnosis. The method learns without labels and misses many supraventricular beats: "
              "'nothing found' does not mean 'healthy'. Irregular rhythm is not always atrial "
              "fibrillation (frequent premature beats also cause it).")
STATUS = {"confirmed": "Confirmed by the reader", "dismissed": "Marked not relevant", None: "Not reviewed"}


def _page_text(summary: Summary, name: str, statuses: dict, settings: str = "") -> plt.Figure:
    s = summary.stats
    fig = plt.figure(figsize=(8.27, 11.69))
    ax = fig.add_axes([0.08, 0.04, 0.84, 0.92])
    ax.axis("off")
    lines = [("ECG Anomaly Search: report", 18, "bold"), (f"Recording: {name}", 11, "normal")]
    if settings:
        lines.append((f"Settings: {settings}", 9.5, "normal"))
    lines.append(("", 8, "normal"))
    verdict = verdict_title(summary.level, s["analysed_s"] < s["duration_s"])
    lines += [(verdict, 15, "bold")]
    lines += [(ln, 10.5, "normal") for r in summary.reasons
              for ln in textwrap.wrap(r, 92, initial_indent="  - ", subsequent_indent="    ")]
    hr = "" if s["hr_median"] != s["hr_median"] else f"  heart rate median {s['hr_median']:.0f} bpm (5-95%: {s['hr_low']:.0f}-{s['hr_high']:.0f})"
    lines += [("", 8, "normal"),
              (f"Length {clock(s['duration_s'])}  beats {s['beats']:,}  alarm episodes {s['episodes']}"
               f" ({s['rate_per_hour']:.0f}/h without noisy){hr}", 10, "normal"), ("", 8, "normal"),
              ("Findings", 13, "bold")]
    if not summary.findings:
        lines.append(("  none", 10.5, "normal"))
    for f in summary.findings:
        when = clock(f.start) if f.kind == "atypical" else f"{clock(f.start)} to {clock(f.end)}"
        entry = f"{f.n}. {when}  {f.label}: {f.text}  [{STATUS[statuses.get(f.n)]}]"
        lines += [(ln, 10.5, "normal")
                  for ln in textwrap.wrap(entry, 92, initial_indent="  ", subsequent_indent="     ")]
    lines += [("", 8, "normal")] + [(ln, 9, "normal") for ln in textwrap.wrap(DISCLAIMER, 105)]
    y = 1.0
    for text, size, weight in lines:
        ax.text(0, y, text, fontsize=size, fontweight=weight, va="top", transform=ax.transAxes)
        y -= 0.012 + size * 0.0023
    return fig


def build_report_pdf(res, signal, fs: float, summary: Summary, name: str = "recording",
                     statuses: dict | None = None, window_s: float = 30.0, max_pages: int = 12,
                     settings: str = "") -> bytes:
    """PDF bytes: page 1 verdict + findings + the whole-recording overview, then one page per finding.

    ``statuses``: ``{finding number: "confirmed" | "dismissed"}`` set by the reader.
    """
    statuses = statuses or {}
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        fig = _page_text(summary, name, statuses, settings)
        ov = plot_overview(res, summary.stats["duration_s"])
        ov_ax = fig.add_axes([0.08, 0.05, 0.84, 0.2])
        ov_ax.axis("off")
        img = io.BytesIO()
        ov.savefig(img, format="png", dpi=130)
        plt.close(ov)
        img.seek(0)
        ov_ax.imshow(plt.imread(img))
        pdf.savefig(fig)
        plt.close(fig)
        for f in summary.findings[:max_pages]:
            mid = (f.start + f.end) / 2 if f.kind == "atypical" else f.start
            start = max(0.0, mid - window_s / 2)
            fig = plot_alarms(signal, fs, res, start, window_s)
            title = (f"Finding {f.n}: {f.label}, {clock(f.start)}  ({f.text})  "
                     f"[{STATUS[statuses.get(f.n)]}]")
            fig.suptitle(textwrap.fill(title, 140), fontsize=10, x=0.01, ha="left")
            fig.set_size_inches(11.69, 4.2)
            fig.tight_layout(rect=(0, 0, 1, 0.94))
            pdf.savefig(fig)
            plt.close(fig)
    return buf.getvalue()
