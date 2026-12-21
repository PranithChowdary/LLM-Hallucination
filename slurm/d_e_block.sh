#!/bin/bash
#SBATCH --job-name=d_e_block
#SBATCH --account=cminds_anandi
#SBATCH --partition=cn4_mangala
#SBATCH --qos=mangala
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8   ## max allowd is 8 for cn4_mangala partition
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Blocks D and E on CPU (the partition only hands out GPU slots, so one is reserved).
# 1. All tests, including the router's recall guarantee on synthetic scores.
# 2. D1-D3 -> results/cascade/
# 3. D4, D5 -> results/cascade/   D6 -> results/d6/   E1, E2 -> results/e1/, results/e2/
# With LIMIT=<n> it runs D1-D5 on 4 splits into data/d_test/ and stops there.

source "${SLURM_SUBMIT_DIR:-.}/slurm/env.sh"

# srun does not inherit --cpus-per-task, and the splits run in parallel.
CPUS="${SLURM_CPUS_PER_TASK:-8}"

echo "== tests started at $(date)"
srun python -m pytest tests src/tests -q

if [ -n "${LIMIT:-}" ]; then
    OUT=data/d_test
    srun --cpus-per-task="$CPUS" python scripts/run_cascade_d1_d3.py \
        --trials 4 --jobs "$CPUS" --output-dir "$OUT"
    srun python scripts/d4_d5_analysis.py --summary "$OUT/summary.csv" \
        --report "$OUT/report.json" --per-answer "$OUT/per_answer.parquet" --output-dir "$OUT"
    job_done
    exit 0
fi

echo "== D1-D3 started at $(date)"
srun --cpus-per-task="$CPUS" python scripts/run_cascade_d1_d3.py --trials 200 --jobs "$CPUS"

echo "== D4-D5 started at $(date)"
srun python scripts/d4_d5_analysis.py

echo "== D6, E1, E2 started at $(date)"
srun python scripts/run_d6_e1_e2.py

job_done
