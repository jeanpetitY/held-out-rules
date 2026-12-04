#!/bin/zsh
#SBATCH --job-name=rf3242_eval
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=p_48G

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
if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  print -u2 "OPENAI_API_KEY doit être défini dans $PROJECT_DIR/.env"
  exit 1
fi

if [[ ! -d .venv ]]; then
  uv venv --python "$PYTHON"
elif [[ ! -x .venv/bin/python ]]; then
  print -u2 ".venv existe mais ne contient pas d'interpréteur Python utilisable"
  exit 1
fi
uv pip install --python .venv/bin/python -r requirements_tib.txt
setup_args=()
if [[ -n "${SETUPS:-}" ]]; then
  setup_args=(--setups ${=SETUPS})
fi
.venv/bin/python run_experiments.py judge --judge-model "${JUDGE_MODEL:-gpt-5.4-2026-03-05}" "${setup_args[@]}"
.venv/bin/python run_experiments.py report "${setup_args[@]}"
