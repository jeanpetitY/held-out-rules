"""Shared data and prompt handling for both datasets."""

import hashlib
import json
from pathlib import Path

SETUPS = ("S1", "S2", "S3", "S4")
SYSTEM = (
    "Answer questions about renewable energy studies. Use the supplied graph facts when available. "
    "Give final answers using their exact names, separated by commas."
)


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def read_rows(path):
    rows = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if row["id"] in rows:
                    raise ValueError(f"Duplicate ID {row['id']} in {path}")
                rows[row["id"]] = row
    return rows


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    with pending.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    pending.replace(path)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def batches(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


def context(row, setup):
    background, evidence = row["background"], row["evidence"]
    if setup == "S1":
        return []
    if setup == "S2":
        return background[:5]
    if setup == "S3":
        return background
    if setup == "S4":
        # Replace the last background facts when needed to keep the shared cap.
        return evidence + background[:60 - len(evidence)]
    raise ValueError(f"Unknown setup {setup}")


def messages(row, setup):
    facts = context(row, setup)
    text = "Question: " + row["question"]
    if facts:
        text += "\n\nKG facts:\n" + "\n".join(f"- {fact}" for fact in facts)
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]


def assemble(root, cots=None):
    source = root / "data"
    contexts = read_rows(source / "contexts.jsonl")
    targets = read_rows(source / "supervision.jsonl")
    gold = read_rows(source / "reference_answers.jsonl")
    train = [rid for rid, row in contexts.items() if row["split"] == "train"]
    val = [rid for rid, row in contexts.items() if row["split"] == "val"]
    test = [rid for rid, row in contexts.items() if row["split"] == "test"]
    if (not all((train, val, test)) or set(train + val) != targets.keys()
            or set(test) != gold.keys() or len(train + val + test) != len(contexts)):
        raise ValueError("Input files disagree on split membership")
    if cots is not None and targets.keys() != cots.keys():
        raise ValueError("GPT CoTs must cover both train and validation")

    for setup in SETUPS:
        dest = root / "prepared" / setup
        dest.mkdir(parents=True, exist_ok=True)
        ready = dest / "ready.json"
        ready.unlink(missing_ok=True)
        for name, ids in (("train", train), ("val", val), ("test", test)):
            prompts = [{"id": rid, "messages": messages(contexts[rid], setup)} for rid in ids]
            if name == "test":
                write_rows(dest / "test.jsonl", prompts)
                write_rows(dest / "reference_answers.jsonl", (gold[rid] for rid in ids))
                continue
            def with_target(row, reasoning=None):
                final = targets[row["id"]]["answer_target"]
                if reasoning is not None:
                    final = f"<think>\n{reasoning}\n</think>\n\n{final}"
                return dict(row, messages=row["messages"] + [{"role": "assistant", "content": final}])

            write_rows(dest / f"{name}_nocot.jsonl", (with_target(row) for row in prompts))
            if cots is not None:
                write_rows(dest / f"{name}_cot.jsonl",
                           (with_target(row, cots[row["id"]]["reasoning"]) for row in prompts))
        if cots is not None:
            write_json(ready, {
                "setup": setup, "train": len(train), "val": len(val), "test": len(test),
                "cot_models": sorted({row["api_model"] for row in cots.values()}),
            })


if __name__ == "__main__":
    assemble(Path.cwd())
