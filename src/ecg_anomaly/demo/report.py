"""A PDF report of one analysis (A4, matplotlib only).

Page 1: header, verdict, key figures, the whole recording, the table of findings and room for the reader's
conclusion. Then the ECG of each finding, two per page. Every page is numbered.
"""

from __future__ import annotations

import io
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402

from .plot import plot_alarms, plot_overview  # noqa: E402
from .summary import Finding, Summary, clock, verdict_title  # noqa: E402

DISCLAIMER = ("Research tool, not a medical device. The findings are hints for a specialist, not a "
              "diagnosis. Not every alarm is an arrhythmia. The method learns without labels and misses many supraventricular beats: "
              "'nothing found' does not mean 'healthy'. Irregular rhythm is not always atrial "
              "fibrillation (frequent premature beats also cause it).")
STATUS = {"confirmed": "Confirmed by the reader", "dismissed": "Marked not relevant", None: "Not reviewed"}
SHORT = {"confirmed": "Confirmed", "dismissed": "Not relevant", None: "Not reviewed"}

PAGE_W, PAGE_H = 8.27, 11.69                      # A4 in inches
LEFT, RIGHT, TOP, BOTTOM = 0.6, 7.67, 0.5, 10.95
WIDTH = RIGHT - LEFT
INK, MUTED, RULE, SOFT, ACCENT = "#1d2433", "#667085", "#d9dee7", "#f4f6f9", "#1f3a5f"
LEVEL = {"review": ("#d97a0b", "#fdf3e6", "#8a4a07"), "none": ("#2f7d54", "#edf7f1", "#1f6b43"),
         "insufficient": ("#6b7385", "#f1f2f5", "#3f4656")}


def _width(text: str, size: float, bold: bool) -> float:
    """Width of ``text`` in inches."""
    if not text.strip():
        return 0.0
    prop = FontProperties(weight="bold" if bold else "normal")
    return TextPath((0, 0), text, size=size, prop=prop, usetex=False).get_extents().width / 72.0


def _wrap(text: str, width: float, size: float, bold: bool = False) -> list:
    """Lines of at most ``width`` inches; a single word that is too long is cut."""
    safe = str(text).replace("$", " ")            # "$" would start a formula
    lines, line = [], ""
    for word in safe.split():
        while _width(word, size, bold) > width and len(word) > 1:
            n = len(word) - 1
            while n > 1 and _width(word[:n], size, bold) > width:
                n -= 1
            if line:
                lines.append(line)
                line = ""
            lines.append(word[:n])
            word = word[n:]
        trial = f"{line} {word}".strip()
        if line and _width(trial, size, bold) > width:
            lines.append(line)
            line = word
        else:
            line = trial
    return lines + [line] if line else lines or [""]


class _Doc:
    """Pages filled from top to bottom; positions are inches from the upper left corner."""

    def __init__(self) -> None:
        self.pages: list = []
        self.new_page()

    def new_page(self) -> None:
        self.fig = plt.figure(figsize=(PAGE_W, PAGE_H))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, PAGE_W)
        self.ax.set_ylim(PAGE_H, 0)
        self.ax.axis("off")
        self.pages.append(self.fig)
        self.y = TOP

    def room(self, height: float) -> None:
        if self.y + height > BOTTOM:
            self.new_page()

    def text(self, x: float, y: float, s: str, size: float = 9.5, color: str = INK, bold: bool = False,
             ha: str = "left") -> None:
        self.ax.text(x, y, str(s).replace("$", " "), fontsize=size, color=color, va="top", ha=ha,
                     fontweight="bold" if bold else "normal")

    def rect(self, x: float, y: float, w: float, h: float, color: str) -> None:
        self.ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor="none"))

    def line(self, y: float, x0: float = LEFT, x1: float = RIGHT, color: str = RULE) -> None:
        self.ax.add_line(Line2D([x0, x1], [y, y], color=color, lw=0.8))

    def heading(self, s: str, keep: float = 0.6) -> None:
        self.room(keep)
        self.text(LEFT, self.y, s, 12, ACCENT, True)
        self.y += 0.27
        self.line(self.y - 0.05, color=ACCENT)
        self.y += 0.06

    def add_axes(self, x: float, y: float, w: float, h: float):
        return self.fig.add_axes([x / PAGE_W, 1 - (y + h) / PAGE_H, w / PAGE_W, h / PAGE_H])


def _when(f: Finding) -> str:
    return f"{clock(f.start)} - {clock(f.end)}"


def _what(f: Finding) -> str:
    """The text of a finding without the words the "type" column already says."""
    out = f.text.replace("Frequent atypical beats: ", "").replace(". Check the ECG", "")
    out = out.replace("RR intervals irregular for", "irregular RR for").replace("of its beats are atypical",
                                                                              "of beats atypical")
    return out[:1].upper() + out[1:]


def _header(doc: _Doc, name: str, settings: str, created: datetime, source: str = "") -> None:
    doc.rect(0, 0, PAGE_W, 0.95, ACCENT)
    doc.text(LEFT, 0.25, "ECG analysis report", 19, "white", True)
    doc.text(LEFT, 0.66, "ECG Anomaly Search · research tool, not a medical device", 8.5, "#c9d5e6")
    doc.text(RIGHT, 0.3, f"Generated {created:%d.%m.%Y %H:%M}", 8.5, "#c9d5e6", ha="right")
    doc.y = 1.1
    for label, value in (("Recording", source or name), ("Settings", settings)):
        if not value:
            continue
        for i, ln in enumerate(_wrap(value, WIDTH - 0.95, 9)):
            if i == 0:
                doc.text(LEFT, doc.y, label, 9, MUTED)
            doc.text(LEFT + 0.95, doc.y, ln, 9)
            doc.y += 0.17
    doc.y += 0.08


def _verdict(doc: _Doc, summary: Summary) -> None:
    s = summary.stats
    bar, fill, ink = LEVEL[summary.level]
    notes, rows = [], []
    for r in summary.reasons:
        note = r.startswith("Note:")
        for i, ln in enumerate(_wrap(r, WIDTH - 0.6, 8.5 if note else 9.5)):
            (notes if note else rows).append((i == 0 and not note, ln, note))
    rows += notes
    height = 0.52 + 0.19 * len(rows)
    doc.room(height)
    doc.rect(LEFT, doc.y, WIDTH, height, fill)
    doc.rect(LEFT, doc.y, 0.08, height, bar)
    doc.text(LEFT + 0.25, doc.y + 0.12, verdict_title(summary.level, s["analysed_s"] < s["duration_s"]),
             14, ink, True)
    y = doc.y + 0.44
    for bullet, ln, note in rows:
        if bullet:
            doc.text(LEFT + 0.25, y, "•", 9.5, ink)
        doc.text(LEFT + 0.42, y, ln, 8.5 if note else 9.5, MUTED if note else INK)
        y += 0.19
    doc.y += height + 0.14


def _figures(doc: _Doc, stats: dict) -> None:
    hr = stats["hr_median"]
    known = hr == hr                              # not NaN
    analysed = stats["analysed_s"]
    cells = [
        ("Length", clock(stats["duration_s"]),
         "all analysed" if analysed >= stats["duration_s"] - 0.5 else f"{clock(analysed)} analysed"),
        ("Heartbeats", f"{stats.get('beats', 0):,}", ""),
        ("Heart rate, median", f"{hr:.0f} bpm" if known else "-",
         f"90 % of beats: {stats['hr_low']:.0f}-{stats['hr_high']:.0f}" if known else "too few beats"),
        ("Alarm episodes", f"{stats['episodes']}", f"{stats['rate_per_hour']:.0f} per hour"
         + ("" if stats.get("episodes_clean", stats["episodes"]) == stats["episodes"] else ", noisy ones excluded")),
        ("Irregular rhythm", f"{stats.get('irregular_share', 0.0):.0%}", "of the analysed time"),
        ("Noisy stretches", f"{stats.get('noisy_share', 0.0):.0%}", "of the beats"),
    ]
    w, h, gap = (WIDTH - 0.2) / 3, 0.6, 0.1
    doc.room(2 * h + gap)
    for i, (label, value, sub) in enumerate(cells):
        x, y = LEFT + (i % 3) * (w + gap), doc.y + (i // 3) * (h + gap)
        doc.rect(x, y, w, h, SOFT)
        doc.text(x + 0.12, y + 0.06, label, 8, MUTED)
        doc.text(x + 0.12, y + 0.22, value, 13, INK, True)
        doc.text(x + 0.12, y + 0.43, sub, 7.5, MUTED)
    doc.y += 2 * h + gap + 0.18


def _overview(doc: _Doc, res, duration_s: float) -> None:
    doc.heading("Whole recording", keep=2.0)
    a1 = doc.add_axes(LEFT + 0.55, doc.y + 0.05, WIDTH - 0.6, 0.75)
    a2 = doc.add_axes(LEFT + 0.55, doc.y + 0.85, WIDTH - 0.6, 0.2)
    a2.sharex(a1)
    plot_overview(res, duration_s, axes=(a1, a2))
    a1.tick_params(labelsize=7.5, labelbottom=False)
    a2.tick_params(labelsize=7.5)
    for ax in (a1, a2):
        ax.xaxis.label.set_size(8)
    a1.yaxis.label.set_size(8)
    a2.yaxis.label.set_size(7)
    if a1.get_legend():
        a1.get_legend().remove()
    a1.margins(y=0.08)
    doc.y += 1.55                          # below the "time [min]" label
    doc.text(LEFT, doc.y, "Orange: alarm episodes per time bin · grey: in a noisy stretch · blue: irregular "
             "rhythm · pink: not analysed", 7.5, MUTED)
    doc.y += 0.3


def _table(doc: _Doc, summary: Summary, statuses: dict) -> None:
    doc.heading("Findings", keep=1.0)
    cols = [("No.", 0.0), ("Time", 0.42), ("Type", 1.57), ("What was found", 2.87), ("Reader's mark", 5.92)]

    def head() -> None:
        for label, x in cols:
            doc.text(LEFT + x + 0.06, doc.y, label, 8, MUTED, True)
        doc.y += 0.2
        doc.line(doc.y - 0.03)

    head()
    if not summary.findings:
        doc.text(LEFT + 0.06, doc.y + 0.04, "No findings to list.", 9.5)
        doc.y += 0.3
        return
    for i, f in enumerate(summary.findings):
        what = _wrap(_what(f), 2.95, 8.5)
        height = 0.09 + 0.16 * len(what)
        if doc.y + height > BOTTOM:
            doc.new_page()
            head()
        if i % 2 == 0:
            doc.rect(LEFT, doc.y, WIDTH, height, SOFT)
        y = doc.y + 0.06
        doc.text(LEFT + 0.06, y, str(f.n), 8.5, INK, True)
        doc.text(LEFT + 0.48, y, _when(f), 8.5)
        doc.text(LEFT + 1.63, y, f.label, 8.5)
        for k, ln in enumerate(what):
            doc.text(LEFT + 2.93, y + 0.16 * k, ln, 8.5)
        mark = statuses.get(f.n)
        doc.text(LEFT + 5.98, y, SHORT[mark], 8.5, {"confirmed": "#1f6b43", "dismissed": MUTED, None: INK}[mark],
                 mark == "confirmed")
        doc.y += height
    s = summary.stats
    note = "Numbered as in the app: the strongest finding of each kind comes first."
    shown = {k: sum(f.kind == k for f in summary.findings) for k in ("atypical", "irregular")}
    hidden = [f"{shown[k]} of {s[k + '_found']} {label}" for k, label in
              (("atypical", "clusters of atypical beats"), ("irregular", "irregular stretches"))
              if s.get(k + "_found", 0) > shown[k]]
    if hidden:
        note += f" Listed: {' and '.join(hidden)}; all alarm episodes are in the CSV file of the app."
    doc.y += 0.07
    for ln in _wrap(note, WIDTH, 7.5):
        doc.room(0.15)
        doc.text(LEFT, doc.y, ln, 7.5, MUTED)
        doc.y += 0.14
    doc.y += 0.08


def _conclusion(doc: _Doc) -> None:
    doc.heading("Conclusion of the reader", keep=1.3)
    for _ in range(2):
        doc.y += 0.24
        doc.line(doc.y)
    doc.y += 0.32
    for label, x0, x1 in (("Name", 0.0, 2.9), ("Signature", 3.1, 5.3), ("Date", 5.5, WIDTH)):
        doc.line(doc.y, LEFT + x0, LEFT + x1)
        doc.text(LEFT + x0, doc.y + 0.04, label, 7.5, MUTED)
    doc.y += 0.25


def _ecg_pages(doc: _Doc, res, signal, fs: float, findings: list, statuses: dict, window_s: float) -> None:
    for i, f in enumerate(findings):
        if i % 2 == 0:
            doc.new_page()
        if i == 0:
            doc.heading("ECG of the findings")
            handles = [Patch(color="#e08a2c", alpha=0.28, label="alarm episode"),
                       Patch(color="#8c8c8c", alpha=0.30, label="in a noisy stretch"),
                       Patch(color="#3b6fb6", alpha=0.85, label="irregular rhythm"),
                       Line2D([], [], marker="v", ls="", color="#c0392b", label="alarmed beat"),
                       Patch(color="#f2d4d4", label="not analysed")]
            doc.ax.legend(handles=handles, frameon=False, fontsize=8, ncol=5, loc="upper left",
                          bbox_to_anchor=(LEFT / PAGE_W, 1 - doc.y / PAGE_H),
                          bbox_transform=doc.fig.transFigure, borderaxespad=0.0)
        doc.y = (1.45 if i == 0 else TOP + 0.1) if i % 2 == 0 else 6.0
        doc.text(LEFT, doc.y, f"Finding {f.n} · {f.label} · {_when(f)}", 11, INK, True)
        doc.text(RIGHT, doc.y + 0.02, SHORT[statuses.get(f.n)], 9, MUTED, ha="right")
        y = doc.y + 0.24
        for ln in _wrap(_what(f), WIDTH, 9):
            doc.text(LEFT, y, ln, 9, MUTED)
            y += 0.17
        mid = (f.start + f.end) / 2 if f.kind == "atypical" else f.start + window_s / 2
        start = max(0.0, min(mid - window_s / 2, len(signal) / fs - window_s))
        # two strips of half the window each: the single beats stay readable on a printed page
        for k in range(2):
            ax = doc.add_axes(LEFT + 0.45, y + 0.12 + k * 1.83, WIDTH - 0.5, 1.45)
            plot_alarms(signal, fs, res, start + k * window_s / 2, window_s / 2, ax=ax)
            ax.tick_params(labelsize=7.5)
            ax.xaxis.label.set_size(8)
            ax.yaxis.label.set_size(8)
            if k == 0:
                ax.set_xlabel("")


def _footers(doc: _Doc, name: str) -> None:
    total = len(doc.pages)
    for n, fig in enumerate(doc.pages, 1):
        doc.ax = fig.axes[0]
        doc.line(11.07)
        for i, ln in enumerate(_wrap(DISCLAIMER, WIDTH - 1.0, 6.8)):
            doc.text(LEFT, 11.14 + 0.12 * i, ln, 6.8, MUTED)
        doc.text(RIGHT, 11.14, f"Page {n} of {total}", 8, INK, ha="right")


def _build_pages(res, signal, fs: float, summary: Summary, name: str, statuses: dict, settings: str,
                 window_s: float, max_findings: int, created: datetime,
                 source: str = "") -> list:
    doc = _Doc()
    _header(doc, name, settings, created, source)
    _verdict(doc, summary)
    _figures(doc, summary.stats)
    if res is not None:
        _overview(doc, res, summary.stats["duration_s"])
    _table(doc, summary, statuses)
    _conclusion(doc)
    if res is not None:
        _ecg_pages(doc, res, signal, fs, summary.findings[:max_findings], statuses, window_s)
    _footers(doc, name)
    return doc.pages


def build_report_pdf(res, signal, fs: float, summary: Summary, name: str = "recording",
                     statuses: dict | None = None, window_s: float = 30.0, max_findings: int = 12,
                     settings: str = "", created: datetime | None = None, source: str = "") -> bytes:
    """PDF bytes of the report.

    ``source``: where the data come from (shown for demo recordings, as their licence asks).
    ``statuses``: ``{finding number: "confirmed" | "dismissed"}`` set by the reader.
    """
    pages = _build_pages(res, signal, fs, summary, name, statuses or {}, settings, window_s, max_findings,
                         created or datetime.now(), source)
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        for fig in pages:
            pdf.savefig(fig)
            plt.close(fig)
    return buf.getvalue()
