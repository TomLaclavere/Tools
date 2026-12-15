#!/usr/bin/env bash
# Run every benchmark executable of a build directory and save the results
# as JSON in results/<machine>/<executable>.json.
#
# - <machine> is $MACHINE, by default the CPU model (see machine_name.sh): run on several machines,
#   then plot_results.py draws one figure per machine and a comparison figure.
# - bench_O0 ... bench_O3_native measure the sequential reference: they are pinned on
#   one core, REF_CPU (default 0). On a hybrid CPU, choose a P-core. When the build
#   directory contains them, NumPy is timed on the same core too (bench_numpy.py,
#   with $PYTHON, default python3) as another reference.
# - The other executables measure their backend on every core of the machine.
#   For StarPU, set STARPU_NCPU to the number of cores minus one (see README).
#
# Usage: [MACHINE=name] [REF_CPU=0] ./run_benchmarks.sh [build_dir] [extra Google Benchmark options]
# Example: ./run_benchmarks.sh build --benchmark_repetitions=5
set -euo pipefail

cd "$(dirname "$0")"
build_dir=${1:-build}
shift || true
ref_cpu=${REF_CPU:-0}
out_dir=results/$(./machine_name.sh)
mkdir -p "$out_dir"

# hwloc's "gl" plugin queries the X11 display and can hang starpu_init: disable it.
export HWLOC_COMPONENTS=-gl

for exe in "$build_dir"/bench_*; do
    name=$(basename "$exe")
    echo "===== $name"
    case "$name" in
        bench_O*) run=(taskset -c "$ref_cpu" "$exe") ;;
        *) run=("$exe") ;;
    esac
    "${run[@]}" --benchmark_out="$out_dir/$name.json" --benchmark_out_format=json "$@"
done

if [[ -x $build_dir/bench_O3 ]]; then
    echo "===== numpy"
    taskset -c "$ref_cpu" "${PYTHON:-python3}" bench_numpy.py "$out_dir/numpy.json"
fi
