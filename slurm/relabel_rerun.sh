#!/bin/bash
#SBATCH --job-name=relabel_rerun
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

# Redo every result that depends on the labels, after
# "python scripts/label_check.py install". The detector scores do not change,
# so B4 and B9 only recompute their metrics from saved shards.
# Run slurm/b3.sh first: the B3 tables also depend on the labels.

source "${SLURM_SUBMIT_DIR:-.}/slurm/env.sh"

# Without these folders B4 and B9 would silently start again from zero (17+ hours).
for dir in data/b4/shards data/b5/states data/b9/shards; do
    if ! ls "$dir"/part_* >/dev/null 2>&1; then
        echo "[ERROR] $dir is empty. Restore it before rerunning the metrics." >&2
        exit 1
    fi
done

CPUS="${SLURM_CPUS_PER_TASK:-8}"   # srun does not inherit --cpus-per-task

echo "== tests started at $(date)"
srun python -m pytest tests src/tests -q

echo "== B4 to B9 started at $(date)"
srun python scripts/b4_semantic_entropy.py
srun python scripts/b5_se_probes.py train
srun python scripts/b6_logprob_baseline.py
srun python src/eval/b7_feature_correlation.py
srun python src/eval/b8_single_pass_classifier.py
srun python scripts/b9_sampling_budget.py

echo "== Block C started at $(date)"
srun python scripts/run_calibration.py
srun python scripts/collect_results.py

echo "== Blocks D and E started at $(date)"
srun --cpus-per-task="$CPUS" python scripts/run_cascade_d1_d3.py --trials 200 --jobs "$CPUS"
srun python scripts/d4_d5_analysis.py
srun python scripts/e3_finalize.py
srun python scripts/e3_b3_domain_plot.py
srun python scripts/run_d6_e1_e2.py

job_done
