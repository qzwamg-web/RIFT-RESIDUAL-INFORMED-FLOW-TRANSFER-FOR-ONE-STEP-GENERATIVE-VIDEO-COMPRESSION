"""Render the public 1080p rate-distortion figure from the released CSV points."""
from pathlib import Path
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root / "docs/benchmarks/PLOTTED_POINTS.csv")
    parser.add_argument("--output", type=Path, default=root / "assets/rd_perceptual_1080p.png")
    args = parser.parse_args()
    with args.data.open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["resolution"] == "1080"]
    styles = {
        "DCVC-RT": ("#0072bd", "o"), "DCVC-FM": ("#ed9a00", "^"),
        "GLC-Video": ("#00aa7d", "D"), "SEVC": ("#7650ac", "v"),
        "PLVC": ("#a15b4b", "P"), "DiffVC": ("#d572b2", ">"),
        "GNVC-VD": ("#606060", "s"), "S2VC": ("#00a6af", "X"),
        "FreeGVC": ("#7b91ff", "<"), "RIFT": ("#c52c2c", "*"),
    }
    datasets = [("HEVC_B", "HEVC-B"), ("UVG", "UVG"), ("MCL_JCV", "MCL-JCV")]
    # Dataset names in the released CSV may use punctuation rather than underscores.
    aliases = {"HEVC-B": "HEVC_B", "MCL-JCV": "MCL_JCV"}
    metrics = ["LPIPS-VGG", "LPIPS-Alex", "DISTS", "FID"]
    limits = [
        [(0.215, 0.40), (0.09, 0.30), (0.036, 0.22), (12, 160)],
        [(0.192, 0.35), (0.08, 0.275), (0.038, 0.20), (11, 100)],
        [(0.21, 0.40), (0.085, 0.25), (0.05, 0.20), (6.8, 120)],
    ]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5,
                         "axes.edgecolor": "#8c96a4", "axes.linewidth": 0.6})
    fig, axes = plt.subplots(3, 4, figsize=(14, 9.15), dpi=135)
    count = 0
    for i, (dataset, label) in enumerate(datasets):
        for j, metric in enumerate(metrics):
            ax = axes[i, j]
            for method, (color, marker) in styles.items():
                points = sorted(
                    (float(row["bpp"]), float(row["value"]))
                    for row in rows
                    if aliases.get(row["dataset"], row["dataset"]) == dataset
                    and row["metric"] == metric and row["method"] == method
                )
                if not points:
                    continue
                assert all(x > 0 for x, _ in points)
                x, y = zip(*points)
                primary = method == "RIFT"
                ax.plot(x, y, color=color, marker=marker,
                        linestyle="-" if primary else "--",
                        linewidth=2.0 if primary else 1.2,
                        markersize=6.5 if primary else 4.2,
                        markerfacecolor=color if primary else "white",
                        markeredgewidth=0.7, zorder=5 if primary else 2)
                count += len(points)
            ax.set_title(f"{label}  |  {metric}", fontsize=11.5, pad=8)
            ax.set_xlabel("Rate (bpp)")
            ax.set_ylabel(metric)
            ax.set_xscale("log")
            ax.set_xlim(0.0045, 0.05)
            ax.xaxis.set_major_locator(FixedLocator([0.005, 0.01, 0.02, 0.05]))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            ax.set_ylim(*limits[i][j])
            if metric == "FID":
                ax.set_yscale("log", base=2)
                ax.yaxis.set_major_locator(FixedLocator([8, 16, 32, 64, 128]))
                ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            else:
                ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 4, 5, 10]))
            ax.grid(True, which="major", color="#dce1e9", linewidth=0.55)
    handles = [Line2D([], [], color=color, marker=marker,
                      linestyle="-" if method == "RIFT" else "--",
                      linewidth=2 if method == "RIFT" else 1.2,
                      markersize=6 if method == "RIFT" else 4.5,
                      markerfacecolor=color if method == "RIFT" else "white", label=method)
               for method, (color, marker) in styles.items()]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 0.985), columnspacing=1.5, handletextpad=0.6)
    fig.subplots_adjust(left=0.067, right=0.988, top=0.89, bottom=0.065,
                        wspace=0.30, hspace=0.42)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=135, facecolor="white")
    plt.close(fig)
    print(f"Rendered {count} unchanged CSV points across 12 panels: {args.output}")


if __name__ == "__main__":
    main()
