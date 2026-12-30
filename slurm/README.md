# Running B3–B6 on the cluster

Server: `pranith@kalpana.minds.iitb.ac.in`, project dir `/users/staff/pranith/LLM_Hallucinations`.

`slurm/submit_all.sh` submits **4 jobs**, because the `mangala` QoS allows at
most 4 submitted (running + pending) jobs per user:

| Job | File | GPU | Writes to |
|---|---|---|---|
| labels + B6 | `slurm/labels_b6.sh` | yes | `data/processed/generation_labels.parquet`, `data/b6/` |
| B3 | `slurm/b3.sh` | yes | output cells of `notebooks/b3_selfcheckgpt.ipynb` |
| B4 | `slurm/b4.sh` | yes | `data/b4/` |
| B5 (extract + train) | `slurm/b5.sh` | yes | `data/b5/` |

```
labels_b6 ──┬── b3 (notebook)
            └── b4 ──── b5
```

Single-step files for resubmitting just one piece: `labels.sh`, `b6.sh`,
`b5_extract.sh`, `b5_train.sh`.

---

## 1. Copy the code to the server (on your Mac, from the repo root)

```bash
rsync -avR requirements.txt slurm/ notebooks/b3_selfcheckgpt.ipynb scripts/b4_semantic_entropy.py scripts/b5_se_probes.py scripts/b6_logprob_baseline.py scripts/label_generations.py scripts/download_signal_models.py src/eval/ src/signals/ tests/test_signals.py tests/test_eval_metrics.py pranith@kalpana.minds.iitb.ac.in:/users/staff/pranith/LLM_Hallucinations/
```

## 2. One-time setup (on the server's login node)

```bash
ssh pranith@kalpana.minds.iitb.ac.in
```
```bash
cd /users/staff/pranith/LLM_Hallucinations && source ~/miniconda3/bin/activate
```
```bash
pip install -r requirements.txt
```
```bash
python -m ipykernel install --user --name python3
```
Download the NLI / BERTScore models. The login node has internet; compute nodes don't:
```bash
python scripts/download_signal_models.py
```
If `data/a3/token_features/` is empty, rerun A3 (about 7 minutes on a GPU). The B3 grey-box baselines need it:
```bash
python src/extract_features/extract_token_features.py
```
Optional: run the unit tests (pure Python, no models, takes seconds):
```bash
python -m pytest tests/test_signals.py tests/test_eval_metrics.py -q
```

## 3. Check everything is in place

```bash
bash slurm/preflight.sh
```
Fix every `[FAIL]` line. The most likely one is a missing
`data/generation_qwen_calibration_extra15.parquet`: B3, B4 and B5 need
those 15 samples per prompt from `src/generation/generate_extra.py`.

## 4. Test run first (50 prompts, all steps, ~30–60 min)

```bash
bash slurm/submit_all.sh --test
```
Watch it:
```bash
squeue -u $USER
```
```bash
tail -f logs/labels_b6_*.out
```
When every job has finished, check none failed:
```bash
sacct -u $USER -S today --format=JobID,JobName%22,State,Elapsed,MaxRSS
```
Errors are in `logs/<job-name>_<job-id>.err`.

## 5. Full run

```bash
bash slurm/submit_all.sh
```
The test outputs are overwritten. B4 and B5-extract simply continue from
the shards the test run already wrote.

## 6. Resubmitting one step

Submit from the repo root, since the jobs use it as their working directory:
```bash
cd /users/staff/pranith/LLM_Hallucinations && sbatch slurm/b4.sh
```
- **B4 / B5-extract hit the 24 h limit:** resubmit the same file. They resume from their shards.
- **A step failed:** jobs that depended on it are cancelled automatically. Fix the problem, resubmit that step, then resubmit its dependents. To chain them by hand:
```bash
sbatch --dependency=afterok:<JOBID> slurm/b5.sh
```
- **Test mode for a single step:**
```bash
sbatch --export=ALL,LIMIT=50 slurm/b4.sh
```
- **Cancel everything:**
```bash
scancel -u $USER
```

## 7. Copy results back (on your Mac, from the repo root)

```bash
rsync -av --exclude 'states/' --exclude 'shards/' pranith@kalpana.minds.iitb.ac.in:/users/staff/pranith/LLM_Hallucinations/data/b4 pranith@kalpana.minds.iitb.ac.in:/users/staff/pranith/LLM_Hallucinations/data/b5 pranith@kalpana.minds.iitb.ac.in:/users/staff/pranith/LLM_Hallucinations/data/b6 data/
```
```bash
rsync -av pranith@kalpana.minds.iitb.ac.in:/users/staff/pranith/LLM_Hallucinations/notebooks/b3_selfcheckgpt.ipynb pranith@kalpana.minds.iitb.ac.in:/users/staff/pranith/LLM_Hallucinations/data/processed/generation_labels.parquet ./tmp_results/
```
(`states/` holds the ~2 GB of B5 hidden states and `shards/` the B4 resume
files; neither is needed locally.) Then move `tmp_results/b3_selfcheckgpt.ipynb`
to `notebooks/` and `tmp_results/generation_labels.parquet` to `data/processed/`.

---

### Notes

- **Job limit:** `submit_all.sh` refuses to submit if you already have jobs queued, since 4 more would exceed the QoS limit. Override with `MAX_JOBS=<n>` if the limit changes.
- **Resources** (edit the `#SBATCH` lines if the queue complains): every job asks for 1 GPU, 8 CPUs and 64–128 GB, for 8–24 h. The single-step `b5_train` and `b6` files ask for no GPU; if the partition refuses that, add `#SBATCH --gres=gpu:1`.
- **Conda env:** jobs use `~/miniconda3` base, like `run.sh`. To use a named env:
```bash
CONDA_ENV=myenv bash slurm/submit_all.sh
```
- **Job ids** of every submission are saved in `logs/submitted_<timestamp>.txt`.

## Rerun after the summarization prompt fix

A2 sent "Summarize the following document." without the document. To replace
those answers and everything built on them, run these from the repository root.

Test on 48 prompts first. This changes no data file:

```bash
sbatch --export=ALL,LIMIT=48 slurm/regen_summarization.sh
```

The log should show real summaries and a refusal rate far below 69.3%. Then
submit the 4-job rerun:

```bash
bash slurm/submit_regen.sh
```

When those jobs finish, submit the fifth job:

```bash
sbatch slurm/b7_b8_b9.sh
```

The original generation files and the old resumable folders are kept in
`data/pre_regen/`.

## Block C (C4 to C8)

`slurm/c_block.sh` runs the C1 to C3 tests, then `scripts/run_calibration.py`, then
`scripts/collect_results.py`. C4 uses SelfCheck-NLI only if B3 has saved
`data/b3/selfcheck_scores.parquet`, so run B3 first.

Quick check on 5 splits (writes to `data/c_test/`, which git ignores):

```bash
sbatch --export=ALL,LIMIT=1 slurm/c_block.sh
```

Full run, after B3:

```bash
b3=$(sbatch --parsable slurm/b3.sh) && sbatch --dependency=afterok:$b3 --kill-on-invalid-dep=yes slurm/c_block.sh
```

## Blocks D and E (D1 to D6, E1, E2)

`slurm/d_e_block.sh` runs the tests, the cascade over 200 splits, then D4 to D6,
E1 and E2. It uses the CPU only and reads saved scores, so nothing is generated.
It needs `data/b3/selfcheck_scores.parquet`.

Quick check on 4 splits (writes to `data/d_test/`, which git ignores):

```bash
sbatch --export=ALL,LIMIT=1 slurm/d_e_block.sh
```

Full run:

```bash
sbatch slurm/d_e_block.sh
```

## Better labels (LLM judge)

The judge (`src/signals/judge.py`) replaces the NLI labels only after a check by hand.

1. On the login node, download the judge: `python scripts/download_signal_models.py`
2. Write the sheet to label by hand: `python scripts/label_check.py sheet`, then fill in
   `human_label` in `results/labels/human_check.csv`.
3. Judge every answer: `sbatch slurm/judge.sh`
4. Write the second sheet, with answers the two labellers dispute:
   `python scripts/label_check.py disputed`, then fill in `results/labels/human_check_disputed.csv`.
5. Compare: `python scripts/label_check.py score`, then read `results/labels/label_check.md`.
6. Switch over: `python scripts/label_check.py install`
7. Redo everything that depends on the labels:

```bash
b3=$(sbatch --parsable slurm/b3.sh) && sbatch --dependency=afterok:$b3 --kill-on-invalid-dep=yes slurm/relabel_rerun.sh
```

## E4: a second answering model

Everything for the second model goes to `data/e4/<name>/` and `results/e4/<name>/`, so
Qwen's data is never touched. Both models use the judge labels.

1. On the login node: `python scripts/download_signal_models.py`
2. Qwen with the judge labels, from saved scores (minutes): `sbatch slurm/e4_baseline.sh`
3. Quick check of the new model: `sbatch --export=ALL,LIMIT=200 slurm/e4.sh`
4. Full run, resumable: `sbatch slurm/e4.sh`, then read `results/e4/E4_report.md`
