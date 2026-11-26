#!/bin/zsh

#SBATCH --job-name=held_out_eval
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --partition=p_48G

set -euo pipefail

PROJECT_DIR=/nfs/home/jeanpetityvelosb/project/python/Thirdwave/Janice/held_out_rules

cd "$PROJECT_DIR"

# Make uv available in non-interactive Slurm jobs.
export PATH="/nfs/home/jeanpetityvelosb/.local/bin:$PATH"

# Keep the project environment synchronized with the locked dependencies.
uv sync --frozen --python /nfs/home/jeanpetityvelosb/miniconda3/envs/thirdwave/bin/python

uv run --frozen python src/evaluate.py \
  --gold data/reference_answers.jsonl \
  --predictions runs/nocot/predictions_test.json \
  --output runs/nocot/scores.json

uv run --frozen python src/evaluate.py \
  --gold data/reference_answers.jsonl \
  --predictions runs/metamine/predictions_test.json \
  --output runs/metamine/scores.json
