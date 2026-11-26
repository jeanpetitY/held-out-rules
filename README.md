# THIRDWAVE experiment 1 — rule families held out

This package compares No-CoT and MetaMine where no AMIE rule family used in the test set appears in fine-tuning. It contains no validation split and does not rerun AMIE, SPaRKLE, or BRINK.

## Project layout

- `src/`: training, prediction, and evaluation source code.
- `data/`: training sets, shared test set, gold answers, split audit, and generated CoTs.
- `scripts/`: separate Slurm launchers for training and evaluation.
- `notebooks/`: equivalent notebook workflow.
- `docs/`: split checks and complete examples.
- `runs/`: generated adapters, predictions, and scores (created when commands run).

`data/question_rule_split.jsonl` uses a conservative near-rule family: rules with the same relation/join-variable pattern after constants are abstracted are kept together. This includes alpha-equivalent and constant-substitution variants. The prepared split contains 1,940 train questions (80.10%) and 482 test questions (19.90%), with zero overlap of question IDs, target facts, exact rules, or near-rule families.

## TIB commands

Extract and enter the directory, then create the locked project environment with `uv`:

```bash
unzip to_tib_held_out_rules.zip
cd held_out_rules
uv sync --frozen
```

Set a model available to the TIB environment, then run the two conditions. Both commands use exactly the same `data/test.jsonl`; no `val.jsonl` is expected or read.

```bash
export MODEL=meta-llama/Llama-3.1-8B-Instruct
uv run --frozen python src/train_and_predict.py --train data/train_nocot.jsonl --test data/test.jsonl --output runs/nocot --model "$MODEL"
uv run --frozen python src/train_and_predict.py --train data/train_metamine.jsonl --test data/test.jsonl --output runs/metamine --model "$MODEL"
uv run --frozen python src/evaluate.py --gold data/reference_answers.jsonl --predictions runs/nocot/predictions_test.json --output runs/nocot/scores.json
uv run --frozen python src/evaluate.py --gold data/reference_answers.jsonl --predictions runs/metamine/predictions_test.json --output runs/metamine/scores.json
```

On TIB, submit training first:

```bash
sbatch scripts/run_training.sh
```

After both prediction files have been produced, submit evaluation separately:

```bash
sbatch scripts/run_evaluation.sh
```

The Slurm launchers synchronize the locked `.venv` environment with `uv sync --frozen`,
then execute every Python command with `uv run --frozen`.

To use another model without editing the script:

```bash
MODEL=/path/to/model sbatch --export=ALL,MODEL scripts/run_training.sh
```

The full raw generations remain in each `runs/*/predictions_test.json`; `src/evaluate.py` extracts only text after `</think>` for MetaMine before calculating macro Hits@Hard and F1. `supervision_check.txt`, emitted by each fine-tune command, fail-fast verifies that `<think>` tokens are supervised for MetaMine.

The equivalent cells are in `notebooks/thirdwave_colab_runs.ipynb`. The source version of the data-preparation procedure is `prepare_held_out_rules.py` in the repository's `pipeline/` directory.
