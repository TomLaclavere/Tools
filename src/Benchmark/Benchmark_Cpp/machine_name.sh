#!/usr/bin/env bash
# Print the name of the results folder of this machine: $MACHINE if set, otherwise the
# CPU model without brand marks, frequency or spaces (e.g. Intel_Core_i7-13700F).
# The same rule is used by ../Benchmark_Python/benchmark_utils.py (machine_name).
#
# Usage: ./machine_name.sh
set -euo pipefail

if [[ -n ${MACHINE:-} ]]; then
    echo "$MACHINE"
    exit 0
fi
name=$(grep -m1 '^model name' /proc/cpuinfo 2>/dev/null |
    sed -E 's/^[^:]*: *//; s/\((R|TM)\)//g; s/ @.*//; s/ (CPU|Processor)//g;
            s/ [0-9]+-Core//g; s/ +/ /g; s/^ //; s/ $//; s/ /_/g' || true)
echo "${name:-unknown-machine}"
