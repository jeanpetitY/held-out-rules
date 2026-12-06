#!/bin/zsh
#SBATCH --job-name=rf3242_train
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --partition=p_48G
#SBATCH --gres=gpu:a3090:1

set -euo pipefail

PROJECT_DIR=/nfs/home/jeanpetityvelosb/project/python/Thirdwave/Janice/tib_rule_filtering_current_3242/current_3242
PYTHON=/nfs/home/jeanpetityvelosb/miniconda3/envs/thirdwave/bin/python
SHARED_ENV=/nfs/home/jeanpetityvelosb/project/python/Thirdwave/Janice/held_out_rules/.env
export PATH=/nfs/home/jeanpetityvelosb/.local/bin:$PATH

cd "$PROJECT_DIR"
if [[ -f "$SHARED_ENV" ]]; then
  set -a
  source "$SHARED_ENV"
  set +a
fi
if [[ -f .env ]]; then
  set -a
  source .env
  set +a
fi
if [[ -z "${HF_TOKEN:-}" && -n "${TOKEN_HUB:-}" ]]; then
  export HF_TOKEN="$TOKEN_HUB"
fi

if [[ ! -d .venv ]]; then
  uv venv --python "$PYTHON"
elif [[ ! -x .venv/bin/python ]]; then
  print -u2 ".venv existe mais ne contient pas d'interpréteur Python utilisable"
  exit 1
fi
uv pip install --python .venv/bin/python -r requirements_tib.txt
.venv/bin/python run_experiments.py check
.venv/bin/python run_experiments.py train --model "${MODEL_NAME:-unsloth/Llama-3.2-3B-Instruct}"
