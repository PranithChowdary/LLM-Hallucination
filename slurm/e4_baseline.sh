#!/bin/bash
#SBATCH --job-name=e4_baseline
#SBATCH --account=cminds_anandi
#SBATCH --partition=cn4_mangala
#SBATCH --qos=mangala
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8   ## max allowd is 8 for cn4_mangala partition
#SBATCH --mem=92G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Qwen's cascade with the judge labels instead of the NLI labels, from saved
# scores (CPU, minutes). Output: results/e4/Qwen2.5-0.5B-Instruct/
# The project's own labels and results/cascade/ do not change.

source "${SLURM_SUBMIT_DIR:-.}/slurm/env.sh"

NAME="Qwen2.5-0.5B-Instruct"
CPUS="${SLURM_CPUS_PER_TASK:-8}"   # srun does not inherit --cpus-per-task

srun python -m pytest src/tests -q
srun python scripts/e4_second_model.py frame --baseline
srun --cpus-per-task="$CPUS" python scripts/run_cascade_d1_d3.py \
    --frame "data/e4/$NAME/frame.parquet" --output-dir "results/e4/$NAME" \
    --trials 200 --jobs "$CPUS"

job_done
