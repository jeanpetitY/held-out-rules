# Energy KG rule-filtering experiment — current 3,242 rules

Each recipient runs this package on its own dataset. The package identity and verified split counts are in `data/manifest.json`. The two archives use the same code, model settings, context policy, CoT generation prompt and evaluator.

| Setup | Input shared by No-CoT and MetaMine |
|---|---|
| S1 | Question only |
| S2 | Question and up to 5 nearby graph facts, with the designated proof facts removed |
| S3 | Question and up to 60 nearby graph facts, with the designated proof facts removed |
| S4 | Question and the saved proof, plus the same S3 background in a 60-fact total budget |

S2 uses the first five S3 facts. Context comes from each dataset's incomplete graph. S4 is the oracle condition. It replaces background facts at the end of the list if total context would exceed 60. S2 and S3 can still contain alternative evidence. Both modes use identical system and user messages. No-CoT learns the final answer. MetaMine learns the English evidence, rule and conclusion inside `<think>…</think>`, followed by the same final answer. The reference proof supervises the explanation in all four training setups, including S1.

## Run on the TIB cluster

This project is deployed independently at:

```text
/nfs/home/jeanpetityvelosb/project/python/Thirdwave/Janice/tib_rule_filtering_current_3242/current_3242
```

The Slurm scripts automatically load the shared environment file from the root repository:

```text
/nfs/home/jeanpetityvelosb/project/python/Thirdwave/Janice/held_out_rules/.env
```

It already provides `OPENAI_API_KEY` and `HF_TOKEN`. An optional `.env` inside this project can override the shared values and is ignored by Git. `TOKEN_HUB` is also accepted in place of `HF_TOKEN`. The preparation and evaluation stages use the OpenAI key; training uses the Hugging Face token to download the model. Each script creates `.venv` with `uv` and installs the exact dependencies from `requirements_tib.txt`.

Submit the three stages separately, in this order:

```bash
sbatch scripts/prepare_cots.sh
sbatch scripts/run_training.sh
sbatch scripts/run_evaluation.sh
```

Wait for each job to finish successfully before submitting the next one. To let Slurm enforce the order automatically:

```bash
prepare_job=$(sbatch --parsable scripts/prepare_cots.sh)
train_job=$(sbatch --parsable --dependency="afterok:${prepare_job}" scripts/run_training.sh)
sbatch --dependency="afterok:${train_job}" scripts/run_evaluation.sh
```

The preparation and evaluation jobs use CPU resources and the OpenAI API. The training job requests one A3090 GPU and runs all four setups in both No-CoT and CoT modes. Logs are written as `slurm-<job-name>-<job-id>.out` and `.err` in the project directory. Generated CoTs, runs, environments and secrets are excluded from Git.

## Run manually from a terminal

Use a Python environment with the TIB CUDA and PyTorch setup. From the extracted root, run these commands in order.

```bash
uv venv --python /nfs/home/jeanpetityvelosb/miniconda3/envs/thirdwave/bin/python
uv pip install --python .venv/bin/python -r requirements_tib.txt
.venv/bin/python prepare_cots.py --workers 4
.venv/bin/python run_experiments.py check
.venv/bin/python run_experiments.py train
.venv/bin/python run_experiments.py judge
.venv/bin/python run_experiments.py report
```

Alternatively, open `run_tib.ipynb` in the package directory and run its cells in order. Once the dependencies are installed, the exact same entry points can be used in VS Code. To inspect a GPT generation sample first, run `python prepare_cots.py --limit 5` and open the JSONL under `gpt/`. Completing the first step fills `prepared/S1/` through `prepared/S4/`. The package includes the source proofs and No-CoT inputs. GPT generation needs an OpenAI API key in the terminal or the `OPENAI_API_KEY` environment variable. Generated rows are cached after each validated response. Run the same command to resume.

Both packages use GPT-5.4 snapshot `gpt-5.4-2026-03-05` to render one CoT per train or validation question. The same CoT is reused in all four setups. CoT generation checks the answer string, format and declared premise coverage. Semantic faithfulness is evaluated on the model's generated test CoTs after fine-tuning. Only the proof, its rule and the hard answer are sent to the CoT teacher.

Training uses Llama 3.2 3B Instruct in 4-bit with the existing QLoRA settings and seed 42. The limit is 8,192 tokens for the complete sequence, including up to 2,048 generated tokens at test. Validation loss selects the checkpoint over at most three epochs, with early stopping patience two. The runner checks that the entire assistant response is supervised, including the CoT. Each package runs four setups times two modes on its fixed held-out test set. Optional `--setups S3` runs one context condition.

## Publish the fine-tuned adapters to Hugging Face

After training and evaluation are complete, `scripts/publish_hf_models.py` publishes the eight final PEFT adapters: No-CoT and CoT for each setup S1–S4. It creates one repository per adapter and generates a complete model card, `evaluation_results.json`, and `training_summary.json`. Checkpoints and optimizer states are not uploaded.

The token must have write permission. On TIB, load the shared `.env` and run:

```bash
set -a
source /nfs/home/jeanpetityvelosb/project/python/Thirdwave/Janice/held_out_rules/.env
set +a
.venv/bin/python scripts/publish_hf_models.py --namespace Antajitters
```

Repositories are public by default and use names such as `held-out-rules-current-3242-s1-nocot`. Pass `--private` to create private repositories, `--repo-prefix NAME` to change the prefix, or `--prepare-only` to generate and inspect the documentation without uploading.

## Outputs and metrics

Each run writes the complete model generations and answer scores under `runs/<setup>/<run-id>/<mode>/`. The answer scorer reports Hits@Hard, macro F1, exact-set Accuracy, and macro Precision using the final answer after the CoT. Test references are stored in separate JSONL files and used by scoring after generation.

The judge prompts GPT to split each generated CoT into claims and score each claim against both the facts visible to the model and a reference proof supplied only to the judge. It also checks whether the reasoning supports its principal final answer. **Context faithfulness** and **reference faithfulness** are the average fraction of supported claims. S1 has no prompt facts, so context faithfulness is unavailable. Missing or malformed CoTs reduce coverage and count as zero for reference faithfulness. A GPT judge is a proxy for manual review. Keep its claim-level judgments in `faithfulness_claims.jsonl` together with the aggregate `faithfulness.json`. Faithfulness applies to the CoT runs.

`runs/comparison.json` reports MetaMine minus No-CoT by setup. Use the **S3 gap** as the main comparison, then compare S3 with S4 for the effect of supplying the proof. To rebuild this summary after scoring, run `python run_experiments.py report`.

## Reading the two packages together

The old archive reuses its frozen 175-rule questions and held-out rule map. The current archive reuses its 3,242-rule run and GPT-written questions. Validation is carved from source training at the same fraction, with related queries kept together. Each archive preserves its own held-out test set. The frozen inputs use different question wording, directions, available evidence and sample sizes from the current inputs. The comparison measures the effect of changing the full dataset pipeline. A causal estimate of rule filtering alone would also require matching those factors. The manifest records inherited query overlap. The extra `shared_test` scores restrict evaluation to questions with the same withheld triple and direction in both test sets.

Use a separate result directory or package extraction for each person.
