"""Draw the result figures of the README from the saved outputs in docs/results.

    python scripts/make_figures.py            # -> docs/img/fig_*.png

Nothing is computed from ECG here: every number is read from the text files that
scripts/research/phase*.py wrote, so a figure can always be checked against its source.
"""

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"DS2": "MIT-BIH DS2", "SVDB": "SVDB", "LTDB": "LTDB", "European ST-T": "European ST-T"}
FOREST = dict(color="#0B5FA5", marker="o", linestyle="-", label="Isolation Forest")
AUTO = dict(color="#C2571A", marker="s", linestyle="--", label="Autoencoder")


def read_final(folder):
    """{database: {metric: (forest, autoencoder)}} from phase33*.txt."""
    out, name = {}, None
    for file in ("phase33.txt", "phase33_edb.txt"):
        for line in (folder / file).read_text(encoding="utf-8").splitlines():
            head = re.match(r"(DS2|SVDB|LTDB|European ST-T) \(\d+ records", line)
            if head:
                name = head.group(1)
                if name in out:
                    break            # the file repeats every database in a longer table
                out[name] = {}
                continue
            row = re.match(r"  (at most \d+/h|\w+)\s+([\d.]+)\s+([\d.]+)", line)
            if row and name:
                out[name].setdefault(row.group(1), (float(row.group(2)), float(row.group(3))))
    return out


def read_progress(folder):
    """DS2 AUPRC of the autoencoder after each round of improvements, and of the forest."""
    def find(file, pattern):
        text = (folder / file).read_text(encoding="utf-8")
        return float(re.search(pattern, text, re.M).group(1))

    steps = [
        ("One autoencoder,\nbest setting", find("phase25.txt", r"^autoencoder \(best.*DS2 AUPRC ([\d.]+)")),
        ("Two autoencoders:\nshape + features", find("phase26.txt", r"^two autoencoders.*DS2 AUPRC ([\d.]+)")),
        ("Wide + masked + features\n(used in the app)",
         find("phase28.txt", r"^wide \+ masked \+ features\s+\| DS2 AUPRC ([\d.]+)")),
    ]
    forest = find("phase28.txt", r"^Isolation Forest\s+\| DS2 AUPRC ([\d.]+)")
    return steps, forest


def panels(n, width=7.2, height=2.6):
    fig, axes = plt.subplots(1, n, figsize=(width, height), sharey=True, layout="constrained")
    return fig, axes


def legend(fig, axes, where="outside lower center"):
    fig.legend(*axes[0].get_legend_handles_labels(), loc=where, ncols=2,
               frameon=False)


def equal_alarms(data):
    fig, axes = panels(len(data))
    rates = (5, 10, 20)
    for ax, (name, m) in zip(axes, data.items()):
        for i, style in enumerate((FOREST, AUTO)):
            ax.plot(rates, [m[f"at most {r}/h"][i] for r in rates], markersize=5, **style)
        ax.set_title(NAMES[name])
        ax.set_xticks(rates)
        ax.set_xlim(3, 22)
        ax.set_ylim(0, 0.8)
        ax.grid(axis="y", color="#e3e3e3", linewidth=0.6)
    axes[0].set_ylabel("Sensitivity (atypical beats found)")
    fig.supxlabel("False alarm episodes per hour (set equal for both)", fontsize=8)
    legend(fig, axes, "outside upper center")
    return fig


def paired(data, keys, titles, ylabel, ylim):
    fig, axes = panels(len(keys), height=2.8)
    names = list(data)
    for ax, key, title in zip(axes, keys, titles):
        for i, (style, dx) in enumerate(((FOREST, -0.14), (AUTO, 0.14))):
            ax.plot([k + dx for k in range(len(names))], [data[n][key][i] for n in names],
                    color=style["color"], marker=style["marker"], linestyle="none",
                    markersize=5.5, label=style["label"])
        ax.set_title(title)
        ax.set_xticks(range(len(names)), ["DS2", "SVDB", "LTDB", "ST-T"])
        ax.set_xlim(-0.5, len(names) - 0.5)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", color="#e3e3e3", linewidth=0.6)
    axes[0].set_ylabel(ylabel)
    legend(fig, axes)
    return fig


def app_threshold(data):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.8), layout="constrained")
    names = list(data)
    for ax, key, title, ylim in ((a, "episode_sensitivity", "Episodes of atypical beats found", (0, 1)),
                                 (b, "false_episodes_per_hour", "False alarm episodes per hour", (0, 32))):
        for i, (style, dx) in enumerate(((FOREST, -0.14), (AUTO, 0.14))):
            ax.plot([k + dx for k in range(len(names))], [data[n][key][i] for n in names],
                    color=style["color"], marker=style["marker"], linestyle="none",
                    markersize=5.5, label=style["label"])
        ax.set_title(title)
        ax.set_xticks(range(len(names)), ["DS2", "SVDB", "LTDB", "ST-T"])
        ax.set_xlim(-0.5, len(names) - 0.5)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", color="#e3e3e3", linewidth=0.6)
    b.axhline(10, color="#777777", linewidth=0.8, linestyle=":")
    b.text(1.45, 8.2, "target on development data: 10", fontsize=7, color="#555555")
    legend(fig, (a, b))
    return fig


def progress(steps, forest):
    fig, ax = plt.subplots(figsize=(5.2, 2.4), layout="constrained")
    y = range(len(steps))
    values = [v for _, v in steps]
    ax.barh(y, values, color="#C2571A", height=0.55)
    ax.axvline(forest, color="#0B5FA5", linewidth=1.6)
    ax.set_yticks(y, [s for s, _ in steps])
    ax.invert_yaxis()
    for k, v in zip(y, values):
        ax.text(0.01, k, f"{v:.3f}", va="center", color="white", fontsize=8)
    ax.text(forest + 0.008, -0.45, f"Isolation Forest {forest:.3f}", color="#0B5FA5", fontsize=7)
    ax.set_xlim(0, 0.75)
    ax.set_xlabel("AUPRC on MIT-BIH DS2 (higher = better)")
    return fig


def figures(folder):
    data = read_final(folder)
    steps, forest = read_progress(folder)
    return {
        "fig_equal_alarms": equal_alarms(data),
        "fig_app_threshold": app_threshold(data),
        "fig_beat_types": paired(data, ["recall_S", "recall_V", "recall_F"],
                                 ["Supraventricular (S)", "Ventricular (V)", "Fusion (F)"],
                                 "Share of beats found", (0, 1)),
        "fig_autoencoder_progress": progress(steps, forest),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "docs" / "results"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "img"))
    a = ap.parse_args()
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 220})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, fig in figures(Path(a.results)).items():
        fig.savefig(out / f"{name}.png", bbox_inches="tight")
        plt.close(fig)
        print(out / f"{name}.png")


if __name__ == "__main__":
    main()
