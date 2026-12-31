#!/usr/bin/env bash
# Block-size and coarsening sweeps. Purpose: find the best soa config AND produce
# the required "optimization that did not help, and why" with real before/after data.
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
CSV=results/tune.csv
rm -f "$CSV"
N=4000000

echo "== block-size sweep (binned, soa) at N=$N =="
for B in 128 256 512 1024; do
  for K in binned soa; do
    ./drc --n "$N" --seed 1 --kernel "$K" --block "$B" --reps 20 --verify 0 --count-pairs --csv "$CSV"
  done
done

echo "== coarsening sweep (soa, block=256) at N=$N =="
for C in 1 2 4 8 16; do
  ./drc --n "$N" --seed 1 --kernel soa --block 256 --coarsen "$C" --reps 20 --verify 0 --count-pairs --csv "$CSV"
done

echo "wrote $CSV"
