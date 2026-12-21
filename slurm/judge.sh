#!/bin/bash
#SBATCH --job-name=judge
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

# LLM-judge labels -> data/processed/judge_labels.parquet
# Needs models/phi-4 (python scripts/download_signal_models.py on the login node).
# Resumable. Does not change the project's labels: see scripts/label_check.py.
# With LIMIT=<n> it judges n answers and saves them separately.

source "${SLURM_SUBMIT_DIR:-.}/slurm/env.sh"

srun python -m pytest src/tests/test_judge.py -q
srun python scripts/judge_labels.py "${LIMIT_ARGS[@]}"

job_done
