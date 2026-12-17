"""Shared helpers for the benchmark notebooks.

- ``benchmark``: time the first call (includes Numba / JAX compilation) separately
  from the following calls, and report the median of the repeated calls.
- ``check_results``: verify that every implementation returns the same values.
- ``plot_results``: bar chart of first-call and median times, saved as HTML and PNG,
  with the times as JSON, in a folder named after the machine (``machine_name``).
- ``bar_chart``: the grouped bar chart used by ``plot_results`` and ``compare_machines.py``.
"""

import json
import os
import platform
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import plotly.graph_objects as go


def _timed_call(func, *args):
    import jax  # here, so that compare_machines.py does not need JAX

    t0 = time.perf_counter()
    # JAX returns before the computation is finished: wait for it.
    # For non-JAX results, block_until_ready returns them unchanged.
    result = jax.block_until_ready(func(*args))
    return result, time.perf_counter() - t0


def benchmark(func, *args, n_repeat=5):
    """Time ``func(*args)``.

    Parameters
    ----------
    func : callable
        Function to time.
    *args
        Arguments passed to ``func``. Functions must not modify them in place.
    n_repeat : int, optional
        Number of calls timed after the first one, by default 5.
        With 0, only the first call is timed (use it for slow pure Python code).

    Returns
    -------
    result
        Value returned by ``func``.
    timing : tuple of float
        (first call time, median time of the repeated calls) in seconds.
    """
    result, first = _timed_call(func, *args)
    times = [_timed_call(func, *args)[1] for _ in range(n_repeat)]
    median = float(np.median(times)) if times else first
    print(f"{func.__name__}: first call {first:.6f} s, median {median:.6f} s")
    return result, (first, median)


def check_results(results, reference, rtol=1e-6):
    """Check that all results are close to ``results[reference]``."""
    ref = np.asarray(results[reference])
    for label, value in results.items():
        np.testing.assert_allclose(
            np.asarray(value),
            ref,
            rtol=rtol,
            err_msg=f"{label} differs from {reference}",
        )
    print(f"All {len(results)} implementations agree with {reference} (rtol={rtol})")


def _format_time(t):
    """Seconds as a short readable string: 58.6 s, 202 ms, 264 us, 85 ns."""
    for unit, scale in (("s", 1), ("ms", 1e-3), ("us", 1e-6)):
        if t >= scale:
            return f"{t / scale:.3g} {unit}"
    return f"{t / 1e-9:.3g} ns"


def machine_name():
    """Name of the results folder: $MACHINE if set, otherwise the CPU model without
    brand marks, frequency or spaces (e.g. Intel_Core_i7-13700F), as
    ../Benchmark_Cpp/machine_name.sh does."""
    if os.environ.get("MACHINE"):
        return os.environ["MACHINE"]
    # CPU model: lscpu on Linux (x86 and ARM), sysctl on macOS, as in machine_name.sh
    command = "LC_ALL=C lscpu | sed -n 's/^Model name: *//p'; sysctl -n machdep.cpu.brand_string"
    out = subprocess.run(
        command, shell=True, capture_output=True, text=True, check=False
    )
    lines = out.stdout.splitlines()
    model = lines[0] if lines else platform.processor()  # e.g. Windows: less precise
    model = re.sub(r"^[0-9]+th Gen |\((R|TM)\)| @.*| (CPU|Processor)| [0-9]+-Core", "", model)
    return "_".join(model.split()) or "unknown-machine"


def bar_chart(bars, title):
    """Grouped bar chart of times on a log scale.

    bars: list of (legend name, labels, times in seconds); a time can be None (no bar).
    """
    fig = go.Figure(
        data=[
            go.Bar(
                name=name,
                x=labels,
                y=times,
                text=[_format_time(t) if t is not None else "" for t in times],
                textposition="outside",
                textangle=0,
                cliponaxis=False,
            )
            for name, labels, times in bars
        ]
    )
    # Ticks at each power of ten only, labelled with a unit
    values = [t for _, _, times in bars for t in times if t is not None]
    decades = range(
        int(np.floor(np.log10(min(values)))),
        int(np.ceil(np.log10(max(values)))) + 1,
    )
    fig.update_layout(
        title=title,
        xaxis_title="Implementation",
        yaxis={
            "type": "log",
            "title": "Execution time",
            "tickvals": [10.0**d for d in decades],
            "ticktext": [_format_time(10.0**d) for d in decades],
        },
        barmode="group",
        legend={"orientation": "h", "x": 0, "y": 1.02, "yanchor": "bottom"},
        template="plotly_white",
    )
    return fig


def save_figure(fig, path):
    """Write ``path``.html and ``path``.png."""
    fig.write_html(f"{path}.html", include_plotlyjs="cdn")
    fig.write_image(f"{path}.png", width=1100, height=600)


def plot_results(timings, title, filename):
    """Plot first-call and median times on a log scale.

    Saves ``<machine>/<filename>``.html, .png and .json (the times, for
    ``compare_machines.py``), ``<machine>`` being given by ``machine_name()``.
    """
    labels = list(timings)
    fig = bar_chart(
        [
            (
                "First call (includes compilation)",
                labels,
                [timings[k][0] for k in labels],
            ),
            ("Median of repeated calls", labels, [timings[k][1] for k in labels]),
        ],
        title,
    )
    machine = machine_name()
    Path(machine).mkdir(exist_ok=True)
    save_figure(fig, Path(machine) / filename)
    data = {"machine": machine, "title": title, "timings": timings}
    (Path(machine) / f"{filename}.json").write_text(json.dumps(data, indent=1))
    fig.show()
