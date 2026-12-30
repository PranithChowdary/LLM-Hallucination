#!/bin/bash
#SBATCH --job-name=e4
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

# E4: the cascade on a second answering model, next to Qwen, both with judge labels.
# Needs models/Mistral-7B-Instruct-v0.3, models/phi-4 and data/processed/judge_labels.parquet.
# Resumable: resubmit it if it stops, finished answers are kept.
#
#   sbatch slurm/e4.sh
#   sbatch --export=ALL,LIMIT=200 slurm/e4.sh             # quick check, up to the labels
#   sbatch --export=ALL,E4_MODEL=<folder> slurm/e4.sh     # another model in models/

source "${SLURM_SUBMIT_DIR:-.}/slurm/env.sh"

MODEL="${E4_MODEL:-Mistral-7B-Instruct-v0.3}"
BASELINE="Qwen2.5-0.5B-Instruct"
CPUS="${SLURM_CPUS_PER_TASK:-8}"   # srun does not inherit --cpus-per-task
NAME="$MODEL"
if [ -n "${LIMIT:-}" ]; then
    NAME="$MODEL-test"
    rm -rf "data/e4/$NAME"         # a quick check always starts fresh
fi
E4=(--model "models/$MODEL" --name "$NAME" "${LIMIT_ARGS[@]}")

echo "== tests started at $(date)"
srun python -m pytest src/tests/test_e4.py src/tests/test_cascade.py src/tests/test_judge.py -q

for stage in generate features selfcheck; do
    echo "== $stage started at $(date)"
    srun python scripts/e4_second_model.py "$stage" "${E4[@]}"
done

echo "== judge started at $(date)"
srun python scripts/judge_labels.py --answers "data/e4/$NAME/answers.parquet"
srun python scripts/e4_second_model.py frame "${E4[@]}"

if [ -n "${LIMIT:-}" ]; then
    job_done
    exit 0
fi

echo "== cascades started at $(date)"
srun python scripts/e4_second_model.py frame --baseline
for name in "$BASELINE" "$NAME"; do
    srun --cpus-per-task="$CPUS" python scripts/run_cascade_d1_d3.py \
        --frame "data/e4/$name/frame.parquet" --output-dir "results/e4/$name" \
        --trials 200 --jobs "$CPUS"
done
srun python scripts/e4_compare.py

job_done
