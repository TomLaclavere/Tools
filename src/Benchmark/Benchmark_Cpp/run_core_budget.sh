#!/usr/bin/env bash
# Run the CPU parallel backends (OpenMP, TBB, StarPU) with the same set of cores,
# so that they are compared with the same hardware resources.
#
# Each core set is given as label=cpulist (taskset syntax). For every set and every
# CPU backend found in the build directories, the results go to
# results/<machine>/<executable>_<label>.json (<machine>: $MACHINE, by default the
# CPU model, see machine_name.sh).
#   - OpenMP and TBB start one thread per CPU of the set (they follow the CPU mask).
#   - StarPU gets one worker per CPU of the set minus one: the remaining CPU is for
#     the main thread, which submits the tasks (with a single CPU, 1 worker shares it).
# The host name that Google Benchmark records is removed from the JSON files.
#
# Usage: [MACHINE=name] ./run_core_budget.sh "build build-starpu" label=cpulist [...] [-- extra Google Benchmark options]
# Example for an i7-13700F (CPUs 0-15: 8 P-cores x 2 threads, CPUs 16-23: 8 E-cores):
#   ./run_core_budget.sh "build build-starpu" p1=0 p8=0,2,4,6,8,10,12,14 p8e8=0,2,4,6,8,10,12,14,16-23 \
#       -- --benchmark_repetitions=5
# Check the numbering of your CPU with: lscpu --extended
set -euo pipefail

cd "$(dirname "$0")"
build_dirs=$1
shift
sets=()
while [[ $# -gt 0 && $1 != "--" ]]; do
    sets+=("$1")
    shift
done
[[ ${1:-} == "--" ]] && shift
out_dir=results/$(./machine_name.sh)
mkdir -p "$out_dir"

# hwloc's "gl" plugin queries the X11 display and can hang starpu_init: disable it.
export HWLOC_COMPONENTS=-gl

for set in "${sets[@]}"; do
    label=${set%%=*}
    cpus=${set#*=}
    ncpus=$(taskset -c "$cpus" nproc)
    for dir in $build_dirs; do
        for backend in openmp tbb starpu; do
            exe=$dir/bench_$backend
            [[ -x $exe ]] || continue
            out=$out_dir/bench_${backend}_${label}.json
            echo "===== $backend on CPUs $cpus ($ncpus CPUs) -> $out"
            STARPU_NCPU=$((ncpus > 1 ? ncpus - 1 : 1)) taskset -c "$cpus" "$exe" \
                --benchmark_out="$out" --benchmark_out_format=json "$@"
            sed -i.bak '/^ *"host_name": /d' "$out" && rm "$out.bak"
        done
    done
done
