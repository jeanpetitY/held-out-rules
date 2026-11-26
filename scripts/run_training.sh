#!/bin/zsh

#SBATCH --job-name=held_out_train
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --partition=p_48G
#SBATCH --gres=gpu:l40s:1

set -euo pipefail

PROJECT_DIR=/nfs/home/jeanpetityvelosb/project/python/Thirdwave/Janice/held_out_rules
MODEL=${MODEL:-meta-llama/Llama-3.1-8B-Instruct}

cd "$PROJECT_DIR"

# Make uv available in non-interactive Slurm jobs.
export PATH="/nfs/home/jeanpetityvelosb/.local/bin:$PATH"

# Load the Hugging Face token without exposing it in the command line or logs.
if [[ -f "$PROJECT_DIR/.env" ]]; then
  set -a
  source "$PROJECT_DIR/.env"
  set +a
fi

token=${HF_TOKEN:-${TOKEN_HUB:-${HUGGINGFACE_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}}}
if [[ -z "$token" ]]; then
  print -u2 "Missing Hugging Face token: define HF_TOKEN in $PROJECT_DIR/.env"
  exit 1
fi
export HF_TOKEN="$token"
unset token TOKEN_HUB HUGGINGFACE_TOKEN HUGGING_FACE_HUB_TOKEN

# Keep the project environment synchronized with the locked dependencies.
uv sync --frozen --python /nfs/home/jeanpetityvelosb/miniconda3/envs/thirdwave/bin/python

uv run --frozen python src/train_and_predict.py \
  --train data/train_nocot.jsonl \
  --test data/test.jsonl \
  --output runs/nocot \
  --model "$MODEL"

uv run --frozen python src/train_and_predict.py \
  --train data/train_metamine.jsonl \
  --test data/test.jsonl \
  --output runs/metamine \
  --model "$MODEL"
