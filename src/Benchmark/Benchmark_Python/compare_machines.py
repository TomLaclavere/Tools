"""Compare the benchmark results of several machines.

The notebooks save their times in <benchmark>/<machine>/<figure>.json (see
benchmark_utils.plot_results). For each figure measured on two machines or more, this
script draws the median times side by side, one color per machine, and writes
<benchmark>/<figure>_comparison.html and .png.

Usage: python compare_machines.py
"""

import json
from collections import defaultdict
from pathlib import Path

from benchmark_utils import bar_chart, save_figure

HERE = Path(__file__).parent


def main():
    # (benchmark folder, figure name) -> [result of one machine]
    runs = defaultdict(list)
    for path in sorted(HERE.glob("*/*/*.json")):
        runs[(path.parent.parent, path.stem)].append(json.loads(path.read_text()))

    written = 0
    for (folder, name), results in runs.items():
        if len(results) < 2:
            continue
        if len({r["title"] for r in results}) > 1:
            print(f"Warning, {folder.name}/{name}: titles differ (other sizes?)")
        labels = list(dict.fromkeys(k for r in results for k in r["timings"]))
        bars = [
            (
                r["machine"],
                labels,
                [r["timings"][k][1] if k in r["timings"] else None for k in labels],
            )
            for r in results
        ]
        fig = bar_chart(bars, results[0]["title"])
        fig.update_layout(yaxis_title="Median of repeated calls")
        save_figure(fig, folder / f"{name}_comparison")
        print(f"Written {folder / name}_comparison.html/.png")
        written += 1
    if not written:
        print("No figure measured on two machines yet")


if __name__ == "__main__":
    main()
