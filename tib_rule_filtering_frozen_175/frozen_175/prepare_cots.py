"""Generate English rule explanations once, then reuse them across the four setups."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re

from experiment import assemble, batches, digest, read_rows
from gpt import DEFAULT_MODEL, api_key, structured

PROMPT = """Write a short English explanation of the supplied grounded rule proof.
State the concrete evidence in readable sentences, explain the learned rule as a
conditional pattern in ordinary language, then state the specific inference.
Include every numbered premise, preserve the entities and relation directions,
and copy the exact hard answer in the conclusion. Use the query direction
to emphasize the entity being inferred. Treat the rule as a learned pattern,
not a universal scientific law. Use two to five coherent sentences without
symbolic variables, triples, headings, or markup. Use only the proof. Do not
restate the question, invent facts, or list unsupported additional answers.
Return the prose as reasoning and list all premise IDs used as fact_ids."""
SCHEMA = {
    "type": "object", "properties": {
        "reasoning": {"type": "string"},
        "fact_ids": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["reasoning", "fact_ids"], "additionalProperties": False,
}


def request(row):
    return {key: row[key] for key in ("premises", "rule", "conclusion", "direction", "hard_answer")}


def signature(row, model):
    return digest([PROMPT, SCHEMA, model, request(row)])


def validate(result, row):
    text = result["reasoning"].strip()
    if len(text) < 25 or re.search(r"</?think>|=>|\bthe question asks\b", text, re.I):
        raise ValueError("Expected a prose explanation")
    if row["hard_answer"].casefold() not in text.casefold():
        raise ValueError("The exact hard answer is missing from the explanation")
    if sorted(result["fact_ids"]) != list(range(1, len(row["premises"]) + 1)):
        raise ValueError("Premise IDs are missing or repeated")
    return text


def generate(row, model, key):
    feedback = ""
    for _ in range(4):
        try:
            result, api_model = structured(model, key, "natural_rule_explanation", PROMPT + feedback, request(row), SCHEMA)
            text = validate(result, row)
        except (ValueError, KeyError) as exc:
            feedback = "\nCorrect this validation error: " + str(exc)
        else:
            return dict(id=row["id"], signature=signature(row, model), api_model=api_model,
                        reasoning=text, fact_ids=result["fact_ids"])
    raise ValueError(f"{row['id']}: GPT explanation failed validation after four attempts. {feedback}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="Generate at most this many missing CoTs for inspection")
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("workers and limit must be positive")
    targets = read_rows(args.root / "data/supervision.jsonl")
    path = args.root / "gpt" / f"cots_{args.model}.jsonl"
    if not re.fullmatch(r"[\w.-]+", args.model):
        parser.error("Invalid GPT model name")
    cached = read_rows(path) if path.exists() else {}
    for rid, row in cached.items():
        if rid not in targets or row["signature"] != signature(targets[rid], args.model):
            raise ValueError(f"Cache does not match proof {rid}. Use a fresh cache for changed inputs.")
        validate(row, targets[rid])
    missing = [row for rid, row in targets.items() if rid not in cached]
    batch = missing[:args.limit]
    if batch:
        key = api_key()
        path.parent.mkdir(parents=True, exist_ok=True)
        pool = ThreadPoolExecutor(max_workers=args.workers)
        def rewrite(source):
            return generate(source, args.model, key)

        try:
            with path.open("a", encoding="utf-8") as handle:
                for chunk in batches(batch, args.workers):
                    for row in pool.map(rewrite, chunk):
                        cached[row["id"]] = row
                        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                        handle.flush()
                        if len(cached) % 25 == 0 or len(cached) == len(targets):
                            print(f"GPT CoTs ready {len(cached):,}/{len(targets):,}", flush=True)
        finally:
            pool.shutdown(cancel_futures=True)
    if cached.keys() == targets.keys():
        assemble(args.root, cached)
        print("All four train, validation and test setups are ready.")
    else:
        print(f"Saved {len(cached):,}/{len(targets):,} GPT CoTs to {path}")


if __name__ == "__main__":
    main()
