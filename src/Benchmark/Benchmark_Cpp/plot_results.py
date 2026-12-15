"""Plot the Hadamard product benchmark results.

Reads the JSON files written by run_benchmarks.sh in results/<machine>/ (Google Benchmark
for the C++ versions, bench_numpy.py for the NumPy reference), then writes for each machine:
- results/<machine>/hadamard_summary.csv: one line per (configuration, kernel, size);
- results/<machine>/hadamard_benchmark.html and .png: time and bandwidth vs size.
With results from two machines or more, it also writes results/hadamard_comparison.html
and .png: the series measured on several machines, one line style per machine.

Usage: python plot_results.py
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.colors import qualitative
from plotly.subplots import make_subplots

HERE = Path(__file__).parent
RESULTS = HERE / "results"
SECONDS_PER_UNIT = {"ns": 1e-9, "us": 1e-6, "ms": 1e-3, "s": 1.0}
BYTES_PER_ELEMENT = 3 * 8  # a and b read, c written, in double precision
ROW_HEIGHT = 450  # pixels per row of panels in the PNG


def load_results(directory):
    """Return {(config, kernel): {n: median time in s}} from directory/*.json."""
    times = defaultdict(lambda: defaultdict(list))
    for path in sorted(directory.glob("*.json")):
        data = json.loads(path.read_text())
        # File name, not the executable name: one executable can be run with several
        # settings (e.g. bench_starpu_cuda with STARPU_NCUDA=0 or 1) into different files
        config = path.stem
        for bench in data["benchmarks"]:
            if bench.get("run_type") == "aggregate":
                continue  # recomputed below from the individual repetitions
            kernel, n = bench["run_name"].split("/")[:2]
            if bench.get("error_occurred"):
                print(f"Skipped {config} {kernel} n={n}: {bench.get('error_message')}")
                continue
            seconds = bench["real_time"] * SECONDS_PER_UNIT[bench["time_unit"]]
            times[(config, kernel)][int(n)].append(seconds)
    return {
        key: {n: float(np.median(t)) for n, t in sorted(by_n.items())}
        for key, by_n in times.items()
    }


REFERENCE_LABEL = "sequential -O3 -march=native"
GPU_KERNELS = ("cuda", "sycl")


def series_label(config, kernel):
    """Legend label of one series, e.g. bench_O3 / sequential -> sequential -O3,
    bench_openmp_8c / openmp -> openmp (8c), bench_starpu_cuda / starpu -> starpu (cuda)."""
    if kernel == "numpy":
        return "numpy"
    if kernel == "sequential":
        flags = config.removeprefix("bench_").replace("_native", " -march=native")
        return f"sequential -{flags}"
    suffix = config.removeprefix("bench_").removeprefix(kernel.split("_")[0]).strip("_")
    return f"{kernel} ({suffix})" if suffix else kernel


def group_series(results, add_reference=True):
    """Split the series into panels: {group title: [(label, {n: time})]}.

    With add_reference, the sequential reference (-O3 -march=native) is repeated in every
    group for comparison. Empty groups are dropped.
    """
    groups = {"Compiler, 1 core": [], "CPU parallel": [], "Offload runtimes": []}
    for (config, kernel), by_n in results.items():
        if kernel == "sequential" and not config.startswith("bench_O"):
            continue  # older results: copy of the reference in every executable
        label = series_label(config, kernel)
        if kernel in ("sequential", "numpy"):
            group = "Compiler, 1 core"
        elif kernel.startswith(GPU_KERNELS) or "cuda" in config:
            group = "Offload runtimes"
        else:
            group = "CPU parallel"
        groups[group].append((label, by_n))
    reference = [s for s in groups["Compiler, 1 core"] if s[0] == REFERENCE_LABEL]
    for name in ("CPU parallel", "Offload runtimes"):
        if groups[name] and add_reference:
            groups[name] += reference
    return {name: series for name, series in groups.items() if series}


def make_figure(groups, title):
    """One row per group, time and bandwidth panels, one legend per row.

    groups: {group title: [(legend name, {n: time}, line style)]}.
    """
    fig = make_subplots(
        rows=len(groups),
        cols=2,
        subplot_titles=[
            t for name in groups for t in (f"{name}: time", f"{name}: bandwidth")
        ],
        horizontal_spacing=0.08,
        vertical_spacing=120 / (ROW_HEIGHT * len(groups)),  # 120 px between rows
    )
    for row, series in enumerate(groups.values(), start=1):
        legend = "legend" if row == 1 else f"legend{row}"
        for name, by_n, line in series:
            n = list(by_n)
            t = list(by_n.values())
            bandwidth = [k * BYTES_PER_ELEMENT / s / 1e9 for k, s in zip(n, t)]
            for col, y in ((1, t), (2, bandwidth)):
                fig.add_trace(
                    go.Scatter(
                        x=n,
                        y=y,
                        mode="lines+markers",
                        name=name,
                        legend=legend,
                        legendgroup=f"{row}/{name}",
                        showlegend=col == 1,
                        line=line,
                        marker={"size": 5},
                    ),
                    row=row,
                    col=col,
                )
        # One legend per row, right of the row, top-aligned with it
        y_top = fig.layout[f"yaxis{2 * row - 1}"].domain[1]
        fig.update_layout(
            {legend: {"x": 1.02, "y": y_top, "yanchor": "top", "xanchor": "left"}}
        )
    fig.update_xaxes(type="log", title_text="Number of elements n")
    fig.update_yaxes(type="log")
    for row in range(1, len(groups) + 1):
        fig.update_yaxes(title_text="Time (s)", row=row, col=1)
        fig.update_yaxes(title_text="Bandwidth (GB/s)", row=row, col=2)
    fig.update_layout(title=title, template="plotly_white", margin={"r": 260})
    return fig


def save(fig, path, n_rows):
    """Write path.html and path.png."""
    fig.write_html(path.with_suffix(".html"), include_plotlyjs="cdn")
    fig.write_image(path.with_suffix(".png"), width=1400, height=ROW_HEIGHT * n_rows)
    print(f"Written {path}.html/.png")


def color(i):
    return qualitative.Plotly[i % len(qualitative.Plotly)]


def cache_sizes(directory):
    """[(name, bytes)] of the data caches of one core, as recorded by Google Benchmark."""
    for path in sorted(directory.glob("*.json")):
        caches = json.loads(path.read_text())["context"].get("caches")
        if caches:
            return [
                (f"L{c['level']}", c["size"])
                for c in sorted(caches, key=lambda c: c["level"])
                if c["type"] != "Instruction"
            ]
    return []


def add_cache_lines(fig, caches, n_rows):
    """Dotted vertical line where the 3 arrays fill each cache: n = size / 24 bytes."""
    for name, size in caches:
        n = size / BYTES_PER_ELEMENT
        text = f"{size // 2**20} MB" if size >= 2**20 else f"{size // 2**10} KB"
        for row in range(1, n_rows + 1):
            for col in (1, 2):
                axis = 2 * (row - 1) + col
                suffix = "" if axis == 1 else str(axis)
                fig.add_vline(
                    x=n,
                    line={"color": "gray", "width": 1, "dash": "dot"},
                    row=row,
                    col=col,
                )
                fig.add_annotation(
                    x=np.log10(n),  # annotations on a log axis take log10(x)
                    xref=f"x{suffix}",
                    y=1,
                    yref=f"y{suffix} domain",
                    text=f"{name} {text}",
                    showarrow=False,
                    xanchor="left",
                    yanchor="top",
                    font={"size": 10, "color": "gray"},
                )


def machine_figure(machine, results, caches):
    """Figure of one machine: the reference is dashed gray in the rows after the first.

    The cache lines mark the sizes per core: the parallel versions spread the arrays over
    the caches of all their cores (L1 and L2 are per core, L3 is shared).
    """
    groups = {}
    for row, (name, series) in enumerate(group_series(results).items()):
        groups[name] = [
            (
                label,
                by_n,
                {"color": "gray", "dash": "dash"}
                if label == REFERENCE_LABEL and row > 0
                else {"color": color(i)},
            )
            for i, (label, by_n) in enumerate(series)
        ]
    title = f"Hadamard product c = a * b (double), {machine}"
    fig = make_figure(groups, title)
    add_cache_lines(fig, caches, len(groups))
    return fig, len(groups)


def comparison_figure(per_machine):
    """Series measured on two machines or more: one color per series, one dash per machine."""
    dashes = ["solid", "dash", "dot", "dashdot"]
    by_group = defaultdict(
        lambda: defaultdict(dict)
    )  # group -> label -> machine -> by_n
    for machine, results in per_machine.items():
        for name, series in group_series(results, add_reference=False).items():
            for label, by_n in series:
                by_group[name][label][machine] = by_n
    groups = {}
    for name, labels in by_group.items():
        shared = [label for label, runs in labels.items() if len(runs) > 1]
        groups[name] = [
            (
                f"{label} ({machine})",
                labels[label][machine],
                {"color": color(i), "dash": dashes[j % len(dashes)]},
            )
            for i, label in enumerate(shared)
            for j, machine in enumerate(per_machine)
            if machine in labels[label]
        ]
    groups = {name: series for name, series in groups.items() if series}
    if not groups:
        return None, 0
    title = "Hadamard product c = a * b (double): " + " vs ".join(per_machine)
    return make_figure(groups, title), len(groups)


def main():
    machines = sorted(
        d for d in RESULTS.iterdir() if d.is_dir() and any(d.glob("*.json"))
    )
    per_machine = {}
    for directory in machines:
        results = load_results(directory)
        if not results:
            print(f"No valid result in {directory}")
            continue
        per_machine[directory.name] = results

        with open(directory / "hadamard_summary.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["config", "kernel", "n", "time_s", "bandwidth_GB_s"])
            for (config, kernel), by_n in results.items():
                for n, t in by_n.items():
                    writer.writerow(
                        [config, kernel, n, t, n * BYTES_PER_ELEMENT / t / 1e9]
                    )
        print(f"Written {directory / 'hadamard_summary.csv'}")
        fig, n_rows = machine_figure(directory.name, results, cache_sizes(directory))
        save(fig, directory / "hadamard_benchmark", n_rows)

    if not per_machine:
        raise SystemExit(
            f"No valid result in {RESULTS}/<machine>: run ./run_benchmarks.sh first"
        )
    if len(per_machine) > 1:
        fig, n_rows = comparison_figure(per_machine)
        if fig is None:
            print("No series measured on two machines: no comparison figure")
        else:
            save(fig, RESULTS / "hadamard_comparison", n_rows)


if __name__ == "__main__":
    main()
