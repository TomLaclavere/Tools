#!/usr/bin/env bash
# Run every benchmark executable of a build directory and save the results
# as JSON in results/<executable>.json.
#
# Usage: ./run_benchmarks.sh [build_dir] [extra Google Benchmark options]
# Example: ./run_benchmarks.sh build --benchmark_repetitions=5
set -euo pipefail

cd "$(dirname "$0")"
build_dir=${1:-build}
shift || true
mkdir -p results

# hwloc's "gl" plugin queries the X11 display and can hang starpu_init: disable it.
export HWLOC_COMPONENTS=-gl

for exe in "$build_dir"/bench_*; do
    name=$(basename "$exe")
    echo "===== $name"
    "$exe" --benchmark_out="results/$name.json" --benchmark_out_format=json "$@"
done
