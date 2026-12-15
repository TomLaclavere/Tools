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

    fig = make_subplots(
        rows=1, cols=2, subplot_titles=["Time per product", "Memory bandwidth"]
    )
    colors = qualitative.Plotly
    for i, ((config, kernel), by_n) in enumerate(results.items()):
        color = colors[i % len(colors)]  # same color in both panels
        n = list(by_n)
        t = list(by_n.values())
        name = f"{config} / {kernel}"
        fig.add_trace(
            go.Scatter(
                x=n,
                y=t,
                mode="lines+markers",
                name=name,
                legendgroup=name,
                line={"color": color},
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=n,
                y=[k * BYTES_PER_ELEMENT / s / 1e9 for k, s in zip(n, t)],
                mode="lines+markers",
                name=name,
                legendgroup=name,
                showlegend=False,
                line={"color": color},
            ),
            row=1,
            col=2,
        )
    fig.update_xaxes(type="log", title_text="Number of elements n")
    fig.update_yaxes(type="log", title_text="Time (s)", row=1, col=1)
    fig.update_yaxes(type="log", title_text="Bandwidth (GB/s)", row=1, col=2)
    fig.update_layout(
        title="Hadamard product c = a * b (double)", template="plotly_white"
    )

    fig.write_html(HERE / "hadamard_benchmark.html", include_plotlyjs="cdn")
    fig.write_image(HERE / "hadamard_benchmark.png", width=1400, height=600)
    print(
        f"Written {RESULTS / 'hadamard_summary.csv'} and {HERE / 'hadamard_benchmark'}.html/.png"
    )


if __name__ == "__main__":
    main()
