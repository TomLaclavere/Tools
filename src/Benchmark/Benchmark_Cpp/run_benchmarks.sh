#!/usr/bin/env bash
# Run the benchmark executables of a build directory (all of them, or only those named)
# and save the results as JSON in results/<machine>/<executable>.json.
#
# - <machine> is $MACHINE, by default the CPU model (see machine_name.sh): run on several machines,
#   then plot_results.py draws one figure per machine and a comparison figure.
# - bench_O0 ... bench_O3_native measure the sequential reference: they are pinned on
#   one core, REF_CPU (default 0). On a hybrid CPU, choose a P-core. When bench_O3 is
#   run, NumPy is timed on the same core too (bench_numpy.py, with $PYTHON, default
#   python3) as another reference.
# - Every build directory contains bench_O* (and bench_openmp, bench_tbb if enabled):
#   for build-sycl, build-starpu, build-cuda, name the backend executable, otherwise the
#   reference would be measured again, with the compiler of that directory (e.g. icpx).
# - The other executables measure their backend on every core of the machine.
#   StarPU gets one worker per core minus one (STARPU_NCPU, unless already set): the
#   main thread, which submits the tasks, needs a core.
# - Without taskset (e.g. macOS), the sequential reference is not pinned.
# - The host name that Google Benchmark records is removed from the JSON files, so that
#   the results can be published.
#
# Usage: [MACHINE=name] [REF_CPU=0] ./run_benchmarks.sh [build_dir] [executable ...] [Google Benchmark options]
# Examples: ./run_benchmarks.sh build --benchmark_repetitions=5
#           ./run_benchmarks.sh build-sycl bench_sycl --benchmark_repetitions=5
set -euo pipefail

cd "$(dirname "$0")"
build_dir=${1:-build}
shift || true
names=()
while [[ $# -gt 0 && $1 != -* ]]; do
    names+=("$1")
    shift
done
if [[ ${#names[@]} -eq 0 ]]; then
    for exe in "$build_dir"/bench_*; do
        names+=("$(basename "$exe")")
    done
fi
ref_cpu=${REF_CPU:-0}
# Physical cores: lscpu on Linux, sysctl on macOS
cores=$(LC_ALL=C lscpu -p=CORE 2>/dev/null | grep -v '^#' | sort -u | wc -l || true)
[[ $cores -gt 0 ]] || cores=$(sysctl -n hw.physicalcpu 2>/dev/null || echo 1)
export STARPU_NCPU=${STARPU_NCPU:-$((cores > 1 ? cores - 1 : 1))}
pin=(taskset -c "$ref_cpu")
if ! command -v taskset > /dev/null; then
    echo "taskset not found: the sequential reference is not pinned" >&2
    pin=(env) # runs the command unchanged
fi
out_dir=results/$(./machine_name.sh)
mkdir -p "$out_dir"

# hwloc's "gl" plugin queries the X11 display and can hang starpu_init: disable it.
export HWLOC_COMPONENTS=-gl

for name in "${names[@]}"; do
    exe=$build_dir/$name
    echo "===== $name"
    case "$name" in
        bench_O*) run=("${pin[@]}" "$exe") ;;
        *) run=("$exe") ;;
    esac
    "${run[@]}" --benchmark_out="$out_dir/$name.json" --benchmark_out_format=json "$@"
    sed -i.bak '/^ *"host_name": /d' "$out_dir/$name.json" && rm "$out_dir/$name.json.bak"
done

if [[ " ${names[*]} " == *" bench_O3 "* ]]; then
    echo "===== numpy"
    "${pin[@]}" "${PYTHON:-python3}" bench_numpy.py "$out_dir/numpy.json"
fi
