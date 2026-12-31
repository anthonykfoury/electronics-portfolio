#!/bin/bash
# SLURM batch job: build, sweep, and profile the DRC checker on one L4.
# Submit from the project root:  sbatch scripts/job.sh
#SBATCH --job-name=drc
#SBATCH --output=results/drc_%j.out
#SBATCH --error=results/drc_%j.err
#SBATCH --account=eel4930
#SBATCH --qos=eel4930
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32gb
#SBATCH --time=00:45:00
set -e
cd "$SLURM_SUBMIT_DIR"
module load cuda
echo "=== env ==="; date; hostname; nvidia-smi -L; nvcc --version | tail -2
echo "=== build ==="; make clean; make; make buggy
echo "=== sweep ==="; bash scripts/run_all.sh
echo "=== profile ==="; bash scripts/profile.sh
echo "=== bug demo ==="; ./drc_buggy --n 50000 --seed 1 --kernel binned --reps 3 | tee results/bug_demo.log
echo ALL_DONE
