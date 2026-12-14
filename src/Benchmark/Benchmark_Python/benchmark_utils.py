"""Shared helpers for the benchmark notebooks.

- ``benchmark``: time the first call (includes Numba / JAX compilation) separately
  from the following calls, and report the median of the repeated calls.
- ``check_results``: verify that every implementation returns the same values.
- ``plot_results``: bar chart of first-call and median times, saved as HTML and PNG.
"""

import time

import jax
import numpy as np
import plotly.graph_objects as go


def _timed_call(func, *args):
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


def plot_results(timings, title, filename):
    """Plot first-call and median times on a log scale, save ``filename``.html and .png."""
    labels = list(timings)
    first = [timings[k][0] for k in labels]
    median = [timings[k][1] for k in labels]

    fig = go.Figure(
        data=[
            go.Bar(
                name="First call (includes compilation)",
                x=labels,
                y=first,
                text=[f"{t:.2e}" for t in first],
                textposition="auto",
            ),
            go.Bar(
                name="Median of repeated calls",
                x=labels,
                y=median,
                text=[f"{t:.2e}" for t in median],
                textposition="auto",
            ),
        ]
    )
    fig.update_layout(
        title=title,
        xaxis_title="Implementation",
        yaxis_title="Execution Time (seconds)",
        yaxis={"type": "log"},
        barmode="group",
        template="plotly_white",
    )
    fig.write_html(f"{filename}.html", include_plotlyjs="cdn")
    fig.write_image(f"{filename}.png", width=1100, height=600)
    fig.show()
