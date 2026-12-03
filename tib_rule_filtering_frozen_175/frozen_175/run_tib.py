"""TIB CUDA training and scoring, adapted from the supplied Colab notebook."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import multiprocessing as mp

# MetaMine settings (QLoRA), identical for every fine-tuned run
LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
EPOCHS, LEARNING_RATE = 3, 2e-4
BATCH_SIZE, GRAD_ACCUM = 1, 8          # effective batch = 8
SEED = 42

# prediction (greedy decoding for every run)
# --------------------------------------------


def run(args, mode, output):
    name = mode
    os.environ["HF_HOME"] = str(args.cache)
    os.environ["TRITON_CACHE_DIR"] = os.path.join(args.cache, "triton")
    os.makedirs(args.cache, exist_ok=True)
    os.chdir(args.cache)                 # unsloth writes its compiled cache in the current folder

    import time, platform, importlib.metadata as md

    out = output
    out.mkdir(parents=True, exist_ok=True)
    data = args.data

    def load(fname):
        with open(data / fname, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    train = load(f"train_{mode}.jsonl")
    val = load(f"val_{mode}.jsonl")
    test = load("test.jsonl")
    print(f"\n===== {name}: train {len(train)}, val {len(val)}, test {len(test)} =====", flush=True)

    from unsloth import FastLanguageModel
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for this TIB run.")

    started = time.time()
    adapter_dir = out / "adapter"
    # a run interrupted after training: reload its trained adapter and only predict (same model, no retraining)
    reuse = (out / "train_info.json").exists() and (adapter_dir / "adapter_config.json").exists() and any(adapter_dir.glob("adapter_model.*"))
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(adapter_dir) if reuse else args.model,
        max_seq_length=args.max_seq_len, load_in_4bit=True, dtype=None)
    if reuse:
        print(f"{name}: trained adapter found in {adapter_dir}, skipping training", flush=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    markers = {
        "llama": ("<|start_header_id|>user<|end_header_id|>\n\n", "<|start_header_id|>assistant<|end_header_id|>\n\n"),
        "qwen": ("<|im_start|>user\n", "<|im_start|>assistant\n"),
        "gemma": ("<start_of_turn>user\n", "<start_of_turn>model\n"),
    }
    family = next((k for k in markers if k in args.model.lower()), None)

    test_texts = [tokenizer.apply_chat_template(row["messages"], tokenize=False,
                                                add_generation_prompt=True) for row in test]
    test_lengths = tokenizer(test_texts, add_special_tokens=False, return_length=True)["length"]
    for row, length in zip(test, test_lengths):
        if length + args.max_new_tokens > args.max_seq_len:
            raise ValueError(f"{row['id']}: {length} prompt tokens plus generation exceed {args.max_seq_len}.")

    train_log, train_hours = None, 0.0
    if reuse and (out / "train_info.json").exists():
        saved = json.loads((out / "train_info.json").read_text())
        train_log, train_hours = saved.get("train_log"), saved.get("train_hours", 0.0)
    if not reuse:
        from datasets import Dataset
        from trl import SFTTrainer, SFTConfig
        from transformers import EarlyStoppingCallback
        from unsloth.chat_templates import train_on_responses_only

        model = FastLanguageModel.get_peft_model(
            model, r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            bias="none", use_gradient_checkpointing="unsloth", random_state=SEED)
        texts = [tokenizer.apply_chat_template(ex["messages"], tokenize=False) for ex in train + val]
        sizes = [len(ids) for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]]
        max_train_tokens = max(sizes)
        for row, size in zip(train + val, sizes):
            if size > args.max_seq_len:
                raise ValueError(f"{row['id']}: {size} training tokens exceed {args.max_seq_len}.")
        dataset = Dataset.from_dict({"text": texts[:len(train)]})
        eval_dataset = Dataset.from_dict({"text": texts[len(train):]})
        bf16 = torch.cuda.is_bf16_supported()
        common = dict(dataset_text_field="text", per_device_train_batch_size=BATCH_SIZE,
                      gradient_accumulation_steps=GRAD_ACCUM, num_train_epochs=EPOCHS,
                      learning_rate=LEARNING_RATE, lr_scheduler_type="linear", warmup_steps=20,
                      optim="adamw_8bit", weight_decay=0.01, logging_steps=10, save_strategy="epoch",
                      eval_strategy="epoch", load_best_model_at_end=True, save_total_limit=2,
                      metric_for_best_model="eval_loss", greater_is_better=False, per_device_eval_batch_size=1,
                      fp16=not bf16, bf16=bf16, seed=SEED, output_dir=str(out / "checkpoints"),
                      report_to="none", packing=False)
        try:
            config = SFTConfig(max_length=args.max_seq_len, **common)
        except TypeError:
            config = SFTConfig(max_seq_length=args.max_seq_len, **common)
        trainer_options = dict(model=model, train_dataset=dataset, eval_dataset=eval_dataset, args=config,
                               callbacks=[EarlyStoppingCallback(early_stopping_patience=2)])
        try:
            trainer = SFTTrainer(processing_class=tokenizer, **trainer_options)
        except TypeError:
            trainer = SFTTrainer(tokenizer=tokenizer, **trainer_options)
        if family is None:
            raise ValueError("Add user and assistant markers for this model before training.")
        trainer = train_on_responses_only(trainer, instruction_part=markers[family][0],
                                          response_part=markers[family][1])
        def verify_labels(rows, encoded_rows):
            if len(encoded_rows) != len(rows):
                raise ValueError("Trainer changed the number of supervised rows.")
            cot_rows = 0
            for source, encoded in zip(rows, encoded_rows):
                if len(encoded["input_ids"]) > args.max_seq_len:
                    raise ValueError(f"{source['id']}: target exceeds the token budget.")
                labels = [token for token in encoded["labels"] if token != -100]
                target = source["messages"][-1]["content"].strip()
                decoded = tokenizer.decode(labels, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                if not target or target not in decoded:
                    raise ValueError(f"{source['id']}: assistant target is not fully supervised.")
                cot_rows += target.startswith("<think>")
            return cot_rows

        cot_rows = verify_labels(train, trainer.train_dataset)
        eval_cot_rows = verify_labels(val, trainer.eval_dataset)
        expected = (len(train), len(val)) if mode == "cot" else (0, 0)
        if (cot_rows, eval_cot_rows) != expected:
            raise ValueError("The reasoning block is missing or in the wrong condition.")
        print(f"Verified {len(train)} training and {len(val)} validation targets. "
              f"Supervised CoTs: {cot_rows} train, {eval_cot_rows} val.", flush=True)
        t0 = time.time()
        trainer.train()
        train_hours = (time.time() - t0) / 3600
        train_log = trainer.state.log_history
        model.save_pretrained(str(adapter_dir))
        tokenizer.save_pretrained(str(adapter_dir))
        with open(out / "train_info.json", "w", encoding="utf-8") as f:   # kept in case prediction is interrupted
            json.dump({"train_hours": round(train_hours, 2), "train_log": train_log,
                       "cot_supervised": cot_rows, "max_train_tokens": max_train_tokens}, f)
        print(f"{name}: training done in {train_hours:.2f} h", flush=True)

    FastLanguageModel.for_inference(model)
    tokenizer.padding_side = "left"

    def answer_part(text):
        if "</think>" in text:
            return text.rsplit("</think>", 1)[1].strip()
        return "" if "<think>" in text else text.strip()

    def predict(examples, label):
        order = sorted(range(len(examples)), key=lambda i: len(examples[i]["messages"][-1]["content"]))
        outputs = [None] * len(examples)
        t0 = time.time()
        for start in range(0, len(order), args.gen_batch):
            idx = order[start:start + args.gen_batch]
            prompts = [tokenizer.apply_chat_template(examples[i]["messages"], tokenize=False,
                                                     add_generation_prompt=True) for i in idx]
            batch = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            if batch["input_ids"].shape[1] + args.max_new_tokens > args.max_seq_len:
                raise ValueError(f"{name}: test IDs {[examples[i]['id'] for i in idx]} exceed the context budget.")
            with torch.inference_mode():
                gen = model.generate(**batch, max_new_tokens=args.max_new_tokens, do_sample=False,
                                     pad_token_id=tokenizer.pad_token_id)
            for i, seq in zip(idx, gen[:, batch["input_ids"].shape[1]:]):
                outputs[i] = tokenizer.decode(seq, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            print(f"  {name} {label}: {start + len(idx)}/{len(examples)} ({time.time() - t0:.0f} s)", flush=True)
        return [{"id": ex["id"], "raw_output": answer_part(o), "full_output": o, "response": o}
                for ex, o in zip(examples, outputs)]

    t0 = time.time()
    pred_test = predict(test, "test")
    predict_hours = (time.time() - t0) / 3600
    with (out / "predictions_test.json").open("w", encoding="utf-8") as handle:
        json.dump(pred_test, handle, indent=2, ensure_ascii=False)

    report = score(args.data / "reference_answers.jsonl", pred_test)
    with (out / "scores.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)

    versions = {}
    for pkg in ("unsloth", "transformers", "trl", "peft", "torch", "bitsandbytes", "datasets"):
        try:
            versions[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            versions[pkg] = None
    info = {"run": name, "mode": mode, "model": args.model, "data": str(data),
            "train_examples": len(train), "validation_examples": len(val), "train_hours": round(train_hours, 2), "adapter_reused": reuse,
            "predict_hours": round(predict_hours, 2), "total_hours": round((time.time() - started) / 3600, 2),
            "gpu": torch.cuda.get_device_name(0), "python": platform.python_version(), "versions": versions,
            "settings": {"r": LORA_R, "alpha": LORA_ALPHA, "dropout": LORA_DROPOUT, "epochs": EPOCHS,
                         "lr": LEARNING_RATE, "batch": BATCH_SIZE * GRAD_ACCUM, "max_seq_len": args.max_seq_len,
                         "seed": SEED, "max_new_tokens": args.max_new_tokens, "gen_batch": args.gen_batch, "load_in_4bit": True},
            "test_scores": {key: value for key, value in report.items() if key != "per_question"},
            "data_settings": json.loads((data / "ready.json").read_text(encoding="utf-8")),
            "train_log": train_log}
    tmp = out / "run_info.tmp"
    tmp.write_text(json.dumps(info, indent=2), encoding="utf-8")
    tmp.replace(out / "run_info.json")


def score(path, predictions):
    # Same answer normalization and metrics as the previous run.
    import re

    def normalize(value):
        return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", value.casefold())).strip()

    gold = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if row["id"] in gold:
                    raise ValueError(f"Duplicate reference ID {row['id']}")
                gold[row["id"]] = row
    pred = {row["id"]: row["raw_output"] for row in predictions}
    if not gold or gold.keys() != pred.keys() or len(pred) != len(predictions):
        raise ValueError("Predictions must match all reference IDs exactly.")
    totals = dict.fromkeys(("Hits@Hard", "F1", "Accuracy", "Precision"), 0.0)
    shared_totals, shared_count = dict.fromkeys(totals, 0.0), 0
    rows = []
    for rid, reference in gold.items():
        predicted = {v for part in pred[rid].split(",") if (v := normalize(part))}
        answers = {normalize(a) for a in reference["answers"]}
        overlap = len(predicted & answers)
        values = {
            "Hits@Hard": float(normalize(reference["hard_answer"]) in predicted),
            "F1": 2 * overlap / (len(predicted) + len(answers)) if predicted or answers else 0.0,
            "Accuracy": float(predicted == answers),
            "Precision": overlap / len(predicted) if predicted else 0.0,
        }
        for metric, value in values.items():
            totals[metric] += value
        if reference.get("shared_test", False):
            shared_count += 1
            for metric, value in values.items():
                shared_totals[metric] += value
        rows.append({"id": rid, "final_answer": pred[rid], **values,
                     "comparison_key": reference.get("comparison_key")})
    report = {"n": len(gold), **{k: v / len(gold) for k, v in totals.items()}, "per_question": rows}
    if shared_count:
        report["shared_test"] = {"n": shared_count, **{k: v / shared_count for k, v in shared_totals.items()}}
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--output", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--model", default="unsloth/Llama-3.2-3B-Instruct")
    parser.add_argument("--cache", type=lambda value: Path(value).expanduser().resolve(),
                        default=Path.home() / ".cache/thirdwave")
    parser.add_argument("--gen-batch", type=int, default=2)
    parser.add_argument("--check-data", action="store_true", help="verify input files without loading a GPU model")
    parser.add_argument("--max-seq-len", type=int, default=8192)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--runs", nargs="+", choices=("nocot", "cot"), default=["nocot", "cot"])
    args = parser.parse_args()
    if args.gen_batch < 1:
        parser.error("--gen-batch must be positive.")
    if not 0 < args.max_new_tokens < args.max_seq_len:
        parser.error("Generation budget must be positive and below the sequence limit.")
    if not (args.data / "ready.json").is_file():
        raise FileNotFoundError("Run the prepare stage before training.")
    required = ["ready.json", "test.jsonl", "reference_answers.jsonl",
                "train_nocot.jsonl", "train_cot.jsonl", "val_nocot.jsonl", "val_cot.jsonl"]
    if args.check_data:
        from experiment import read_rows

        manifest = json.loads((args.data / "ready.json").read_text(encoding="utf-8"))
        test = read_rows(args.data / "test.jsonl")
        gold = read_rows(args.data / "reference_answers.jsonl")
        if len(test) != manifest["test"] or test.keys() != gold.keys():
            raise ValueError("Test and reference IDs/counts differ.")
        if any([m["role"] for m in row["messages"]] != ["system", "user"] for row in test.values()):
            raise ValueError("Test prompts must be answer-free.")
        seen = set(test)
        for fold in ("train", "val"):
            direct = read_rows(args.data / f"{fold}_nocot.jsonl")
            reasoning = read_rows(args.data / f"{fold}_cot.jsonl")
            if list(direct) != list(reasoning) or len(direct) != manifest[fold] or seen & direct.keys():
                raise ValueError(f"Wrong or overlapping IDs in {fold} prompts.")
            for rid, row in direct.items():
                direct_msg, cot_msg = row["messages"], reasoning[rid]["messages"]
                if (direct_msg[:-1] != cot_msg[:-1]
                        or [m["role"] for m in direct_msg] != ["system", "user", "assistant"]
                        or cot_msg[-1]["role"] != "assistant"):
                    raise ValueError(f"{rid}: prompt mismatch.")
                cot = cot_msg[-1]["content"]
                if not cot.startswith("<think>\n") or cot.count("</think>") != 1:
                    raise ValueError(f"{rid}: invalid CoT target.")
                thought, final = cot.split("</think>")
                if not thought.removeprefix("<think>").strip() or final.strip() != direct_msg[-1]["content"]:
                    raise ValueError(f"{rid}: missing CoT or mismatched final answer.")
            seen.update(direct)
        print(f"Data check passed for {args.data}. Train {manifest['train']}, "
              f"validation {manifest['val']}, test {manifest['test']}.")
        return
    fingerprint = hashlib.sha256(Path(__file__).read_bytes())
    fingerprint.update(json.dumps([args.model, args.max_seq_len, args.max_new_tokens, args.gen_batch]).encode())
    for filename in required:
        fingerprint.update((args.data / filename).read_bytes())
    version = fingerprint.hexdigest()[:12]
    context = mp.get_context("spawn")
    for mode in args.runs:
        output = args.output / version / mode
        if all((output / filename).is_file() for filename in ("run_info.json", "predictions_test.json", "scores.json")):
            print(f"skip {mode}: already done ({output})")
            continue
        process = context.Process(target=run, args=(args, mode, output))
        process.start()
        process.join()
        if process.exitcode != 0:
            raise SystemExit(f"{mode} failed with code {process.exitcode}. See the traceback above.")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "latest_run.txt").write_text(version + "\n", encoding="utf-8")
    print(f"Results: {args.output / version}")


if __name__ == "__main__":
    main()
