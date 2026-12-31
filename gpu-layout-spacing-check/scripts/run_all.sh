#!/usr/bin/env bash
# Sweep sizes x seeds x kernels and collect a CSV of median kernel times.
#
# NOTE: v0 and tiled are O(N^2). They are fine up to ~1e6 but get very slow beyond
# that, so large-N rows run only the binned/soa kernels (validated vs v0 at small N).
set -euo pipefail
cd "$(dirname "$0")/.."

BIN=./drc
CSV=results/sweep.csv
rm -f "$CSV"

echo "== correctness sizes (CPU double reference active; 65537 is ragged) =="
for N in 20000 50000 65537; do
  for SEED in 1 2; do
    "$BIN" --n "$N" --seed "$SEED" --kernel all --reps 20 --count-pairs --csv "$CSV"
    echo
  done
done

echo "== performance: all kernels incl. naive, up to 1e6 (gives kernel speedup vs v0) =="
for N in 250000 1000000; do
  for SEED in 1 2; do
    "$BIN" --n "$N" --seed "$SEED" --kernel all --reps 10 --verify-max 70000 --count-pairs --csv "$CSV"
    echo
  done
done

echo "== performance: large N, binned/soa only (naive all-pairs too slow here) =="
for N in 4000000 16000000; do
  for SEED in 1 2; do
    for K in binned soa; do
      "$BIN" --n "$N" --seed "$SEED" --kernel "$K" --reps 30 --verify-max 70000 --count-pairs --csv "$CSV"
    done
    echo
  done
done

echo "wrote $CSV"
