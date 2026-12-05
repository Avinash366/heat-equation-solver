"""Plot fresh same-machine measurements without replacing historical charts.

Usage:
    python plot_cuda_benchmarks.py results/rtx3050/summary.csv
"""

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, ScalarFormatter


VERSIONS = [
    ("heat_sequential", "Sequential CPU", "#526779"),
    ("heat_openmp", "OpenMP", "#258B8D"),
    ("heat_threads", "C++ threads", "#D8982F"),
    ("heat_optimized", "Flat-array OpenMP", "#8661A7"),
    ("heat_cuda", "CUDA", "#C44E52"),
]
GPU_METRICS = [
    ("kernel_ms", "CUDA event interval", "#E9A09F"),
    ("simulation_ms", "CUDA simulation", "#C44E52"),
    ("solve_ms", "CUDA solve, incl. allocation / copies", "#763A4B"),
]


def read_summary(path):
    required = {
        "version", "grid_size", "steps", "threads", "runs", "metric",
        "median_ms", "mean_ms", "stdev_ms", "min_ms", "max_ms",
    }
    data = {}
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing summary columns: {sorted(missing)}")
        for line, source in enumerate(reader, 2):
            row = dict(source)
            for name in ("grid_size", "steps", "threads", "runs"):
                row[name] = int(row[name])
            if row["grid_size"] < 3 or row["steps"] < 0 or row["runs"] < 1 or row["threads"] < 0:
                raise ValueError(f"Invalid grid / steps / runs / threads at line {line}")
            for name in ("median_ms", "mean_ms", "stdev_ms", "min_ms", "max_ms"):
                row[name] = float(row[name])
                if not math.isfinite(row[name]) or row[name] < 0:
                    raise ValueError(f"Invalid {name} at line {line}")
            if row["median_ms"] <= 0:
                raise ValueError(f"A positive median is required for plotting at line {line}")
            if not row["min_ms"] <= row["median_ms"] <= row["max_ms"]:
                raise ValueError(f"Median lies outside min / max at line {line}")
            if not row["min_ms"] <= row["mean_ms"] <= row["max_ms"]:
                raise ValueError(f"Mean lies outside min / max at line {line}")
            key = (row["grid_size"], row["version"], row["metric"])
            if key in data:
                raise ValueError(f"Duplicate summary measurement: {key}")
            data[key] = row
            rows.append(row)
    if not rows:
        raise ValueError("The summary CSV contains no measurements")
    sizes = sorted({row["grid_size"] for row in rows})
    expected = [
        (size, version, "simulation_ms")
        for size in sizes for version, _, _ in VERSIONS
    ] + [
        (size, "heat_cuda", metric)
        for size in sizes for metric in ("kernel_ms", "solve_ms")
    ]
    missing = [key for key in expected if key not in data]
    if missing:
        raise ValueError(f"Incomplete benchmark summary: {missing}")
    unexpected = set(data) - set(expected)
    if unexpected:
        raise ValueError(f"Unexpected benchmark measurements: {sorted(unexpected)}")
    if len({row["steps"] for row in rows}) != 1:
        raise ValueError("All measurements must use the same time-step count")
    if len({row["runs"] for row in rows}) != 1:
        raise ValueError("All measurements must use the same number of runs")
    for size in sizes:
        cpu_threads = {
            data[(size, version, "simulation_ms")]["threads"]
            for version, _, _ in VERSIONS[1:4]
        }
        if len(cpu_threads) != 1 or min(cpu_threads) < 1:
            raise ValueError("Parallel CPU measurements must share an explicit thread count")
        if data[(size, "heat_sequential", "simulation_ms")]["threads"] != 1:
            raise ValueError("Sequential CPU measurements must specify one thread")
        for metric in ("kernel_ms", "solve_ms"):
            if data[(size, "heat_cuda", metric)]["runs"] != data[(size, "heat_cuda", "simulation_ms")]["runs"]:
                raise ValueError("CUDA timing metrics must describe the same runs")
    return sizes, rows, data


def compact(number):
    if number >= 100:
        return f"{number:.0f}"
    if number >= 10:
        return f"{number:.1f}"
    return f"{number:.2f}"


def style_axis(axis, sizes, ylabel):
    axis.set_xticks(np.arange(len(sizes)), [f"{size:,} × {size:,}" for size in sizes])
    axis.set_ylabel(ylabel)
    axis.grid(axis="y", color="#D7DDE3", alpha=0.65, linewidth=0.7)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    axis.spines["left"].set_color("#B8C1CA")
    axis.spines["bottom"].set_color("#B8C1CA")
    axis.tick_params(axis="both", length=0, pad=7)


def grouped_bars(axis, sizes, series, suffix="", log=False):
    positions = np.arange(len(sizes))
    width = 0.78 / len(series)
    if log:
        axis.set_yscale("log")
        axis.yaxis.set_major_formatter(ScalarFormatter())
    for index, (label, color, values) in enumerate(series):
        offset = (index - (len(series) - 1) / 2) * width
        bars = axis.bar(positions + offset, values, width * 0.91, color=color, label=label, zorder=3)
        axis.bar_label(bars, labels=[compact(value) + suffix for value in values], fontsize=8, padding=4)
    maximum = max(max(values) for _, _, values in series)
    minimum = min(min(values) for _, _, values in series)
    if log:
        axis.set_ylim(max(minimum * 0.5, 0.000001), maximum * 2.0)
    else:
        axis.set_ylim(0, maximum * 1.28)
        axis.yaxis.set_major_locator(MaxNLocator(nbins=5))


def save_figure(figure, output_dir, name):
    for extension in ("png", "svg"):
        output = output_dir / f"{name}.{extension}"
        figure.savefig(output, dpi=190, facecolor="white", bbox_inches="tight")
        print(output)
    plt.close(figure)


def make_charts(summary, output_dir):
    sizes, rows, data = read_summary(summary)
    output_dir.mkdir(parents=True, exist_ok=True)
    steps = rows[0]["steps"]
    runs = rows[0]["runs"]
    threads = sorted({
        row["threads"] for row in rows
        if row["version"] in {version for version, _, _ in VERSIONS[1:4]}
    })
    thread_text = ", ".join(str(thread) for thread in threads)
    caption = (
        f"Double precision · {steps:,} time steps · median of {runs} runs · "
        f"parallel CPU threads: {thread_text}\n"
        "Simulation timing excludes grid initialization and result output. "
        "CUDA solve adds device allocation, transfers and cleanup; context startup is excluded."
    )
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.labelcolor": "#344658", "text.color": "#203348",
        "xtick.color": "#344658", "ytick.color": "#344658",
        "svg.fonttype": "none", "axes.titlesize": 12,
    })

    def values(version, metric="simulation_ms"):
        return [data[(size, version, metric)]["median_ms"] for size in sizes]

    figure, axes = plt.subplots(2, 1, figsize=(13.5, 9.4))
    figure.subplots_adjust(left=0.085, right=0.98, top=0.87, bottom=0.13, hspace=0.63)
    figure.suptitle("CPU and CUDA runtime on the same laptop", fontsize=20, weight="bold", y=0.97)
    figure.text(0.5, 0.927, "Fresh Release measurements · lower is faster", ha="center", fontsize=11, color="#526779")
    style_axis(axes[0], sizes, "Simulation time (ms, log scale)")
    grouped_bars(axes[0], sizes, [(label, color, values(version)) for version, label, color in VERSIONS], log=True)
    axes[0].set_title("CPU and CUDA simulation intervals", loc="left", weight="bold", pad=13)
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=5, frameon=False, fontsize=9)
    style_axis(axes[1], sizes, "CUDA time (ms)")
    grouped_bars(axes[1], sizes, [(label, color, values("heat_cuda", metric)) for metric, label, color in GPU_METRICS])
    axes[1].set_title("CUDA timing scopes", loc="left", weight="bold", pad=13)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False, fontsize=9)
    figure.text(0.085, 0.025, caption, fontsize=9, color="#526779", linespacing=1.7)
    save_figure(figure, output_dir, "cuda_benchmark_comparison")

    baselines = values("heat_sequential")

    def speedup(version, metric="simulation_ms"):
        return [baseline / measured for baseline, measured in zip(baselines, values(version, metric))]

    figure, axes = plt.subplots(1, 2, figsize=(14, 7.2))
    figure.subplots_adjust(left=0.065, right=0.98, top=0.78, bottom=0.32, wspace=0.24)
    figure.suptitle("Speedup over sequential CPU on the same laptop", fontsize=19, weight="bold", y=0.96)
    figure.text(0.5, 0.884, "Ratios of median times · higher is faster · panels use separate scales", ha="center", fontsize=11, color="#526779")
    style_axis(axes[0], sizes, "Speedup (×)")
    grouped_bars(axes[0], sizes, [(label, color, speedup(version)) for version, label, color in VERSIONS[1:4]], suffix="×")
    axes[0].axhline(1, color="#526779", linestyle="--", linewidth=1, zorder=4)
    axes[0].set_title("CPU parallel implementations", loc="left", weight="bold", pad=13)
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False, fontsize=9)
    style_axis(axes[1], sizes, "Speedup (×)")
    grouped_bars(axes[1], sizes, [
        ("CUDA simulation", "#C44E52", speedup("heat_cuda")),
        ("CUDA solve incl. allocation / copies", "#763A4B", speedup("heat_cuda", "solve_ms")),
    ], suffix="×")
    axes[1].axhline(1, color="#526779", linestyle="--", linewidth=1, zorder=4)
    axes[1].set_title("CUDA with two timing scopes", loc="left", weight="bold", pad=13)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1, frameon=False, fontsize=9)
    figure.text(0.065, 0.025, caption + "\nDashed line: sequential CPU = 1×.", fontsize=9, color="#526779", linespacing=1.6)
    save_figure(figure, output_dir, "cuda_speedup")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", nargs="?", type=Path, default=Path("results/rtx3050/summary.csv"))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    try:
        make_charts(args.summary, args.output_dir or args.summary.parent)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Plot failed: {error}\n")


if __name__ == "__main__":
    main()
