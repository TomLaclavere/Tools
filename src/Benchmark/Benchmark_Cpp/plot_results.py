"""Plot the Hadamard product benchmark results.

Reads the Google Benchmark JSON files written by run_benchmarks.sh in results/,
times NumPy (np.multiply) on the same sizes as a reference, then writes:
- results/hadamard_summary.csv: one line per (configuration, kernel, size);
- hadamard_benchmark.html and hadamard_benchmark.png: time and bandwidth vs size.

Usage: python plot_results.py
"""

import csv
import json
import os
import time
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


def load_results():
    """Return {(config, kernel): {n: median time in s}} from results/bench_*.json."""
    times = defaultdict(lambda: defaultdict(list))
    for path in sorted(RESULTS.glob("bench_*.json")):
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


def time_numpy(n, n_repeat=5):
    """Median time of np.multiply(a, b, out=c) for arrays of n doubles.

    Pinned on REF_CPU (default 0), like the sequential C++ reference in run_benchmarks.sh.
    """
    if hasattr(os, "sched_setaffinity"):  # Linux only
        os.sched_setaffinity(0, {int(os.environ.get("REF_CPU", "0"))})
    rng = np.random.default_rng(42)
    a, b = rng.uniform(-1, 1, n), rng.uniform(-1, 1, n)
    c = np.empty(n)
    number = max(1, 10_000_000 // n)  # several calls per measurement for small n
    np.multiply(a, b, out=c)  # warm-up
    measures = []
    for _ in range(n_repeat):
        t0 = time.perf_counter()
        for _ in range(number):
            np.multiply(a, b, out=c)
        measures.append((time.perf_counter() - t0) / number)
    return float(np.median(measures))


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


def group_series(results):
    """Split the series into panels: {group title: [(label, {n: time})]}.

    The sequential reference (-O3 -march=native) is repeated in every group for comparison.
    Empty groups are dropped.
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
        if groups[name]:
            groups[name] += reference
    return {name: series for name, series in groups.items() if series}


def main():
    results = load_results()
    if not results:
        raise SystemExit(f"No valid result in {RESULTS}: run ./run_benchmarks.sh first")

    sizes = sorted({n for by_n in results.values() for n in by_n})
    results[("python", "numpy")] = {n: time_numpy(n) for n in sizes}

    with open(RESULTS / "hadamard_summary.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["config", "kernel", "n", "time_s", "bandwidth_GB_s"])
        for (config, kernel), by_n in results.items():
            for n, t in by_n.items():
                writer.writerow([config, kernel, n, t, n * BYTES_PER_ELEMENT / t / 1e9])

    groups = group_series(results)
    fig = make_subplots(
        rows=len(groups),
        cols=2,
        subplot_titles=[
            t for name in groups for t in (f"{name}: time", f"{name}: bandwidth")
        ],
        horizontal_spacing=0.08,
        vertical_spacing=0.08,
    )
    for row, series in enumerate(groups.values(), start=1):
        legend = "legend" if row == 1 else f"legend{row}"
        for i, (label, by_n) in enumerate(series):
            if label == REFERENCE_LABEL and row > 1:
                line = {"color": "gray", "dash": "dash"}
            else:
                line = {"color": qualitative.Plotly[i % len(qualitative.Plotly)]}
            n = list(by_n)
            t = list(by_n.values())
            bandwidth = [k * BYTES_PER_ELEMENT / s / 1e9 for k, s in zip(n, t)]
            for col, y in ((1, t), (2, bandwidth)):
                fig.add_trace(
                    go.Scatter(
                        x=n,
                        y=y,
                        mode="lines+markers",
                        name=label,
                        legend=legend,
                        legendgroup=f"{row}/{label}",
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
    fig.update_layout(
        title="Hadamard product c = a * b (double)",
        template="plotly_white",
        margin={"r": 230},
    )

    fig.write_html(HERE / "hadamard_benchmark.html", include_plotlyjs="cdn")
    fig.write_image(
        HERE / "hadamard_benchmark.png", width=1400, height=450 * len(groups)
    )
    print(
        f"Written {RESULTS / 'hadamard_summary.csv'} and {HERE / 'hadamard_benchmark'}.html/.png"
    )


if __name__ == "__main__":
    main()
