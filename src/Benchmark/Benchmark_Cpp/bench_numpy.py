"""Time NumPy (np.multiply) on the sizes of the C++ benchmark, as a reference.

Writes the times in the same JSON layout as Google Benchmark, so that plot_results.py
reads them like the C++ results. run_benchmarks.sh calls it pinned on REF_CPU.

Usage: python bench_numpy.py <output.json> [n_repeat]
"""

import json
import os
import sys
import time
from datetime import datetime

import numpy as np

# 2^10 to 2^HADAMARD_MAX_LOG2 (default 26), as in bench/bench_hadamard.cpp
SIZES = [2**k for k in range(10, int(os.environ.get("HADAMARD_MAX_LOG2", "26")) + 1)]


def time_numpy(n, n_repeat):
    """Times of np.multiply(a, b, out=c) for arrays of n doubles, one per repetition."""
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
    return measures


def main():
    out = sys.argv[1]
    n_repeat = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    benchmarks = []
    for n in SIZES:
        for i, t in enumerate(time_numpy(n, n_repeat)):
            benchmarks.append(
                {
                    "run_name": f"numpy/{n}",
                    "run_type": "iteration",
                    "repetition_index": i,
                    "real_time": t,
                    "time_unit": "s",
                }
            )
    context = {
        "date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "numpy_version": np.__version__,
        "config": "numpy",
    }
    with open(out, "w") as f:
        json.dump({"context": context, "benchmarks": benchmarks}, f, indent=1)
    print(f"Written {out}")


if __name__ == "__main__":
    main()
