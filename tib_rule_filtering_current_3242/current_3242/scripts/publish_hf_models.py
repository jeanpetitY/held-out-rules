#!/usr/bin/env python3
"""Prepare documented PEFT adapters and publish them to Hugging Face Hub."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from huggingface_hub import HfApi


DEFAULT_PROJECT = Path(__file__).resolve().parents[1]
BASE_MODEL = "unsloth/Llama-3.2-3B-Instruct-unsloth-bnb-4bit"
SOURCE_REPOSITORY = "https://github.com/jeanpetitY/held-out-rules/tree/tib-rule-filtering-experiments"

SETUP_DESCRIPTIONS = {
    "S1": "Question only; no graph facts are supplied in the prompt.",
    "S2": "Question plus up to 5 nearby incomplete-graph facts, with designated proof facts removed.",
    "S3": "Question plus up to 60 nearby incomplete-graph facts, with designated proof facts removed.",
    "S4": "Oracle condition: question plus the saved proof and S3 background, within a 60-fact total budget.",
}


def percent(value: float | None) -> str:
    return "N/A" if value is None else f"{100 * value:.2f}%"


def model_card(setup: str, mode: str, repo_id: str, metrics: dict, train_info: dict) -> str:
    mode_title = "CoT" if mode == "cot" else "No-CoT"
    mode_description = (
        "The assistant is supervised to emit an English evidence/rule/conclusion trace inside "
        "`<think>...</think>`, followed by the final answer."
        if mode == "cot"
        else "The assistant is supervised to emit the final answer directly, without a chain-of-thought target."
    )
    result = metrics[mode]
    delta = metrics["CoT_minus_NoCoT"]
    faith = result.get("faithfulness")
    faith_section = ""
    if faith:
        faith_section = f"""
### Reasoning faithfulness

The generated test CoTs were evaluated claim by claim by `{faith['judge']}`. These scores are automated-judge proxies and should be complemented with manual review.

| Metric | Value |
|---|---:|
| CoT format coverage | {percent(faith['cot_format_coverage'])} |
| Reference faithfulness | {percent(faith['reference_faithfulness'])} |
| Context faithfulness | {percent(faith['context_faithfulness'])} |
| Supported conclusion rate | {percent(faith['supported_conclusion_rate'])} |
| Contradiction rate | {percent(faith['contradiction_rate'])} |
"""

    return f"""---
base_model: {BASE_MODEL}
library_name: peft
pipeline_tag: text-generation
license: llama3.2
language:
- en
tags:
- llama-3.2
- peft
- lora
- qlora
- knowledge-graph
- reasoning
- held-out-rules
- {setup.lower()}
- {mode}
---

# Held-out Rules Current-3242 — {setup} {mode_title}

This repository contains a **PEFT/LoRA adapter**, not a merged standalone model. It fine-tunes Llama 3.2 3B Instruct for answer generation over an energy knowledge-graph rule-filtering experiment.

- **Setup:** {setup} — {SETUP_DESCRIPTIONS[setup]}
- **Training target:** {mode_title}. {mode_description}
- **Source code and full experiment outputs:** [held-out-rules]({SOURCE_REPOSITORY})
- **Hub repository:** `https://huggingface.co/{repo_id}`

## Intended use

This adapter is intended for research on held-out rule generalization, context use, and generated reasoning faithfulness. It expects the same chat formatting and task schema used by the source experiment. It is not intended as a general-purpose assistant or as a source of factual advice.

## Training

| Item | Value |
|---|---|
| Base model | `{BASE_MODEL}` |
| Method | 4-bit QLoRA / supervised fine-tuning |
| Train / validation / test rows | 4,190 / 500 / 1,172 |
| Epochs | 3 |
| Seed | 42 |
| Maximum sequence length | 8,192 tokens |
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 |
| Adapter target modules | q, k, v, o, gate, up and down projections |
| Recorded training time | {train_info.get('train_hours', 'N/A')} hours |

## Evaluation results

The held-out test set contains 1,172 examples. Metrics use the final answer after any generated CoT.

| Metric | {mode_title} |
|---|---:|
| Hits@Hard | {percent(result['Hits@Hard'])} |
| Macro F1 | {percent(result['F1'])} |
| Exact-set accuracy | {percent(result['Accuracy'])} |
| Macro precision | {percent(result['Precision'])} |

For this setup, the measured **CoT minus No-CoT** differences were: Hits@Hard {percent(delta['Hits@Hard'])}, F1 {percent(delta['F1'])}, accuracy {percent(delta['Accuracy'])}, and precision {percent(delta['Precision'])}.
{faith_section}
## Loading the adapter

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_model = "{BASE_MODEL}"
adapter_id = "{repo_id}"

tokenizer = AutoTokenizer.from_pretrained(adapter_id)
model = AutoModelForCausalLM.from_pretrained(
    base_model,
    device_map="auto",
    load_in_4bit=True,
)
model = PeftModel.from_pretrained(model, adapter_id)
```

Apply the tokenizer chat template before generation. The CoT variant was trained to produce `<think>...</think>` followed by the final answer; the No-CoT variant was trained to answer directly.

## Limitations

- Results are specific to the packaged Current-3242 split and prompt format; they do not establish general reasoning ability.
- Generated CoTs are post-hoc model outputs and are not guaranteed to be faithful, even when the final answer is correct.
- Faithfulness scores rely on an automated GPT judge and can contain evaluator error.
- S1 has no visible prompt facts, so context faithfulness is undefined for that setup.
- The adapter inherits the limitations, license, and acceptable-use requirements of Llama 3.2.

## Reproducibility

Machine-readable aggregate evaluation data is included in `evaluation_results.json`, and compact training metadata is included in `training_summary.json`. Full predictions and claim-level judgments are available in the source repository branch linked above.
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    parser.add_argument("--namespace", help="Hugging Face user or organization; defaults to the token owner")
    parser.add_argument("--repo-prefix", default="held-out-rules-current-3242")
    parser.add_argument("--private", action="store_true", help="Create private repositories instead of public ones")
    args = parser.parse_args()

    project = args.project.resolve()
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is required")
    api = HfApi(token=token)
    namespace = args.namespace or api.whoami()["name"]
    comparison = json.loads((project / "runs/comparison.json").read_text())

    for setup in ("S1", "S2", "S3", "S4"):
        run_id = (project / "runs" / setup / "latest_run.txt").read_text().strip()
        setup_metrics = comparison["setups"][setup]
        for mode in ("nocot", "cot"):
            repo_name = f"{args.repo_prefix}-{setup.lower()}-{mode}"
            repo_id = f"{namespace}/{repo_name}"
            run_dir = project / "runs" / setup / run_id / mode
            adapter_dir = run_dir / "adapter"
            required = {"adapter_model.safetensors", "adapter_config.json", "tokenizer.json"}
            missing = sorted(name for name in required if not (adapter_dir / name).is_file())
            if missing:
                raise SystemExit(f"Missing files in {adapter_dir}: {missing}")

            train_info = json.loads((run_dir / "train_info.json").read_text())
            (adapter_dir / "README.md").write_text(
                model_card(setup, mode, repo_id, setup_metrics, train_info), encoding="utf-8"
            )
            evaluation = {
                "dataset": "current_3242",
                "setup": setup,
                "mode": mode,
                "test_examples": setup_metrics[mode]["n"],
                "metrics": {k: setup_metrics[mode][k] for k in ("Hits@Hard", "F1", "Accuracy", "Precision")},
                "cot_minus_nocot": setup_metrics["CoT_minus_NoCoT"],
                "faithfulness": setup_metrics[mode].get("faithfulness"),
            }
            (adapter_dir / "evaluation_results.json").write_text(
                json.dumps(evaluation, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            training = {
                "base_model": BASE_MODEL,
                "dataset": "current_3242",
                "setup": setup,
                "mode": mode,
                "train_examples": 4190,
                "validation_examples": 500,
                "test_examples": 1172,
                "epochs": 3,
                "seed": 42,
                "max_sequence_length": 8192,
                "lora": {"rank": 16, "alpha": 32, "dropout": 0.05},
                "train_hours": train_info.get("train_hours"),
                "max_train_tokens": train_info.get("max_train_tokens"),
                "cot_supervised": train_info.get("cot_supervised"),
            }
            (adapter_dir / "training_summary.json").write_text(
                json.dumps(training, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            print(f"PREPARED {repo_id} from {adapter_dir}", flush=True)

            if not args.prepare_only:
                api.create_repo(repo_id=repo_id, repo_type="model", private=args.private, exist_ok=True)
                api.upload_folder(
                    repo_id=repo_id,
                    repo_type="model",
                    folder_path=str(adapter_dir),
                    commit_message=f"Publish {setup} {mode} PEFT adapter with evaluation metadata",
                )
                print(f"PUBLISHED https://huggingface.co/{repo_id}", flush=True)


if __name__ == "__main__":
    main()
