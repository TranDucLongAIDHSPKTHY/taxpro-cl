"""Regenerate the two result figures that summarize the main comparison.

File Fig2.pdf (Near-Cold / Long-Tail Recall@20 bars, three-seed mean +- 1 sample SD;
the values of Online Resource 1, Table S1) reads results/main_results_table.json.

Figure S2 of Online Resource 1 (file Fig4.pdf: Pareto view of Overall vs.
Long-Tail Recall@20, values multiplied by 10^3, drawn at its printed size)
reads results/beyond_accuracy.json, i.e. one representative checkpoint per
method and dataset, the same basis as the coverage / share diagnostics next to
it (Online Resource 1, Section S10).

Usage:
    python -m tools.analysis.plot_main_figures
    python -m tools.analysis.plot_main_figures --out-dir <figure directory>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MAIN_TABLE = ROOT / "results" / "main_results_table.json"
BEYOND = ROOT / "results" / "beyond_accuracy.json"

DATASETS = ["amazon-book", "yelp2018", "musical-instruments", "arts-crafts-and-sewing"]
TITLES = ["(a) Amazon-Book", "(b) Yelp2018", "(c) Musical-Instruments", "(d) Arts-Crafts-and-Sewing"]
METHODS = ["LightGCN", "SGL-ED", "SimGCL", "XSimGCL", "NCL", "TaxPro-CL"]
# beyond_accuracy.json names the SGL baseline "SGL".
BEYOND_NAME = {"SGL-ED": "SGL"}
SHADES = ["#c8c8c8", "#a0a0a0", "#808080", "#606060", "#404040", "#000000"]
HATCHES = ["/", "\\", "x", ".", "o", ""]
MARKERS = ["o", "s", "^", "D", "v", "*"]
SCALE = 1e3


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", linestyle=":", linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)


def _value_label(v):
    return f"{v:.1f}" if v >= 10 else f"{v:.2f}"


def figure_bars(out_path):
    # Drawn at the printed width (31 pc = 5.15 in, the journal's text width), so the font sizes below are the printed
    # sizes. Methods are identified by shade, hatch, and the legend; each bar carries its mean, and every panel keeps its
    # own vertical scale (stated in the caption).
    table = json.loads(MAIN_TABLE.read_text(encoding="utf-8"))
    titles = ["(a) Amazon-Book", "(b) Yelp2018", "(c) Musical-\nInstruments", "(d) Arts-Crafts-\nand-Sewing"]
    fig, axes = plt.subplots(2, 4, figsize=(5.15, 3.0))
    for row, (group, label) in enumerate((("near_cold", "Near-Cold"), ("long_tail", "Long-Tail"))):
        for col, dataset in enumerate(DATASETS):
            ax = axes[row][col]
            means = [table[dataset][m][group]["recall20_mean"] * SCALE for m in METHODS]
            stds = [table[dataset][m][group]["recall20_std"] * SCALE for m in METHODS]
            ax.bar(range(len(METHODS)), means, yerr=stds, color=SHADES, edgecolor="black", width=0.78,
                   linewidth=0.5, error_kw={"elinewidth": 0.6, "capsize": 1.2, "capthick": 0.6})
            for patch, hatch in zip(ax.patches, HATCHES):
                patch.set_hatch(hatch)
            top = max(m + s for m, s in zip(means, stds))
            for i, (m, s) in enumerate(zip(means, stds)):
                ax.text(i, m + s + 0.02 * top, _value_label(m), rotation=90, ha="center", va="bottom", fontsize=5.5)
            ax.set_ylim(0, top * 1.42 if top > 0 else 1)
            ax.set_xticks([])
            ax.tick_params(axis="y", labelsize=6.5, length=2, pad=1.5)
            _style(ax)
            if row == 0:
                ax.set_title(titles[col], fontsize=7.5, fontweight="bold", pad=3)
            if col == 0:
                ax.set_ylabel(label + "\nRecall@20 (×10$^{3}$)", fontsize=7)
    handles = [Patch(facecolor=c, edgecolor="black", hatch=h, label=m, linewidth=0.5)
               for c, h, m in zip(SHADES, HATCHES, METHODS)]
    fig.legend(handles=handles, loc="lower center", ncol=len(METHODS), frameon=False, fontsize=6.5,
               handlelength=1.6, columnspacing=0.9, handletextpad=0.4)
    fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=0.6, w_pad=0.5)
    fig.savefig(out_path)
    plt.close(fig)


PARETO_WIDTH = 0.88 * 5.0                   # Online Resource 1 sets Figure S2 at 0.88 of its 5 in text width
PARETO_HEIGHT = PARETO_WIDTH * 6.42 / 6.92
PARETO_STYLE = {"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 7.4,
                "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6}


def figure_pareto(out_path):
    # Drawn at its printed size, so the font sizes below are the printed sizes (7.2-7.8 pt, as Figure 1 of the
    # paper); TrueType fonts are embedded. Recall@20 values are multiplied by 10^3, and every panel keeps its own
    # axis scale.
    rows = json.loads(BEYOND.read_text(encoding="utf-8"))
    index = {(r["dataset"], r["model"]): r for r in rows}
    with plt.rc_context(PARETO_STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(PARETO_WIDTH, PARETO_HEIGHT))
        for ax, dataset, title in zip(axes.ravel(), DATASETS, TITLES):
            for method, marker in zip(METHODS, MARKERS):
                row = index[(dataset, BEYOND_NAME.get(method, method))]
                star = marker == "*"
                ax.scatter(row["overall_recall20"] * SCALE, row["long_tail_recall20"] * SCALE,
                           marker=marker, s=58 if star else 24, c="black" if star else "#505050",
                           edgecolors="black", linewidths=0.5, zorder=3)
            ax.set_title(title, fontsize=7.8, fontweight="bold", loc="left", pad=3)
            ax.set_xlabel("Overall Recall@20 (×10$^{3}$)", fontsize=7.4, labelpad=2)
            ax.set_ylabel("Long-Tail Recall@20 (×10$^{3}$)", fontsize=7.4, labelpad=2)
            ax.tick_params(labelsize=7.2, length=2.5, pad=1.5)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.grid(linestyle=":", linewidth=0.5, alpha=0.7)
            ax.set_axisbelow(True)
            ax.margins(0.12)
        handles = [Line2D([], [], marker=m, linestyle="", markersize=6.0 if m == "*" else 4.2,
                          markerfacecolor="black" if m == "*" else "#505050", markeredgecolor="black",
                          markeredgewidth=0.5, label=n) for m, n in zip(MARKERS, METHODS)]
        fig.legend(handles=handles, loc="lower center", ncol=len(METHODS), frameon=False, fontsize=7.2,
                   handlelength=1.0, handletextpad=0.25, columnspacing=0.75, borderaxespad=0.2)
        fig.tight_layout(rect=(0, 0.055, 1, 1), h_pad=0.9, w_pad=0.9)
        # Every title, label, and the legend lie inside the figure (savefig does not crop to them), and the legend
        # overlaps no panel.
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for artist in [*axes.ravel(), *fig.legends]:
            box = artist.get_tightbbox(renderer)
            assert box.x0 >= 0 and box.y0 >= 0 and box.x1 <= fig.bbox.width and box.y1 <= fig.bbox.height, artist
        legend_box = fig.legends[0].get_window_extent(renderer)
        assert not any(legend_box.overlaps(ax.get_tightbbox(renderer)) for ax in axes.ravel())
        fig.savefig(out_path, metadata={"CreationDate": None})
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    figure_bars(args.out_dir / "Fig2.pdf")
    figure_pareto(args.out_dir / "Fig4.pdf")
    print("Wrote", args.out_dir / "Fig2.pdf", "and", args.out_dir / "Fig4.pdf")


if __name__ == "__main__":
    main()
