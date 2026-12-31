#!/bin/bash
# SLURM batch job: multi-GPU strong-scaling (stretch, +10). Needs 2 GPUs.
# Submit from the project root:  sbatch scripts/job_multi.sh
#SBATCH --job-name=drc_multi
#SBATCH --output=results/drc_multi_%j.out
#SBATCH --error=results/drc_multi_%j.err
#SBATCH --account=eel4930
#SBATCH --qos=eel4930
#SBATCH --gpus=2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32gb
#SBATCH --time=00:15:00
set -e
cd "$SLURM_SUBMIT_DIR"
module load cuda
echo "=== env ==="; date; hostname; nvidia-smi -L
echo "=== build ==="; make
echo "=== multi-GPU strong scaling (1 vs 2 GPUs) ==="
rm -f results/multi.csv
for N in 65537 1000000 4000000 16000000; do
  echo "---- N=$N ----"
  ./drc --n "$N" --seed 1 --kernel multi --verify-max 70000 --csv results/multi.csv
done
echo ALL_DONE
