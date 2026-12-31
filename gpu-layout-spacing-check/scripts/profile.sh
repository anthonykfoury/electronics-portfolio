#!/usr/bin/env bash
# Memory-safety + profiling evidence for the report.
#   - compute-sanitizer: 0 errors on a RAGGED size (non-multiple of block/tile).
#   - Nsight Compute: SpeedOfLight + memory analysis for the bottleneck discussion.
# Run on a GPU node (inside the SLURM job or an srun shell).
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p results

RAGGED=65537        # not a multiple of 256
NV=50000            # naive kernel is O(N^2): keep ncu's replays tractable
NB=1000000          # binned/soa are fast; profile them at a realistic size

echo "== compute-sanitizer memcheck (ragged size, all kernels) =="
compute-sanitizer --tool memcheck ./drc --n "$RAGGED" --seed 3 --kernel all --reps 1 --verify 0 \
  2>&1 | tee results/sanitizer_memcheck.log

echo "== compute-sanitizer racecheck (tiled uses shared memory) =="
compute-sanitizer --tool racecheck ./drc --n "$RAGGED" --seed 3 --kernel tiled --reps 1 --verify 0 \
  2>&1 | tee results/sanitizer_racecheck.log

echo "== Nsight Compute: SpeedOfLight + memory + occupancy =="
ncu --set basic --section MemoryWorkloadAnalysis --section Occupancy -c 2 \
    -o results/ncu_v0 --force-overwrite \
    ./drc --n "$NV" --seed 1 --kernel v0 --reps 1 --verify 0 2>&1 | tail -5 || true
for K in binned soa; do
  ncu --set basic --section MemoryWorkloadAnalysis --section Occupancy -c 2 \
      -o "results/ncu_${K}" --force-overwrite \
      ./drc --n "$NB" --seed 1 --kernel "$K" --reps 1 --verify 0 2>&1 | tail -5 || true
done

echo "== Nsight Compute text summary (soa) =="
ncu --set basic -c 2 ./drc --n "$NB" --seed 1 --kernel soa --reps 1 --verify 0 \
  2>&1 | tee results/ncu_soa_summary.txt || true

echo "done. logs + .ncu-rep files in results/"
