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
# CPU model: lscpu on Linux (x86 and ARM), sysctl on macOS
model=$( (LC_ALL=C lscpu 2>/dev/null | sed -n 's/^Model name: *//p'
    sysctl -n machdep.cpu.brand_string 2>/dev/null) | head -n 1 || true)
name=$(echo "$model" |
    sed -E 's/^[0-9]+th Gen //; s/\((R|TM)\)//g; s/ @.*//; s/ (CPU|Processor)//g;
            s/ [0-9]+-Core//g; s/ +/ /g; s/^ //; s/ $//; s/ /_/g')
echo "${name:-unknown-machine}"
