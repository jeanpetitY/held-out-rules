"""Fine-tune one held-out-rules condition and retain complete test generations."""
import argparse, json
from collections.abc import Mapping
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          DataCollatorForSeq2Seq, Trainer, TrainingArguments)


def read_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x]


def input_ids_from_template(encoded):
    """Normalize apply_chat_template output across Transformers versions."""
    if isinstance(encoded, Mapping):
        encoded = encoded["input_ids"]
    if isinstance(encoded, torch.Tensor):
        if encoded.ndim == 2:
            if encoded.shape[0] != 1:
                raise ValueError(f"Expected one encoded conversation, got shape {tuple(encoded.shape)}")
            encoded = encoded[0]
        return encoded.tolist()
    if encoded and isinstance(encoded[0], (list, tuple)):
        if len(encoded) != 1:
            raise ValueError(f"Expected one encoded conversation, got {len(encoded)}")
        encoded = encoded[0]
    return list(encoded)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True, help="train_nocot.jsonl or train_metamine.jsonl")
    ap.add_argument("--test", required=True, help="shared test.jsonl")
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--no-4bit", action="store_true")
    args = ap.parse_args()
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    train, test = read_jsonl(args.train), read_jsonl(args.test)
    if not train or not test: raise SystemExit("Train and test must not be empty")
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    def encode(r):
        full = input_ids_from_template(tokenizer.apply_chat_template(
            r["messages"], tokenize=True, add_generation_prompt=False))
        prompt = input_ids_from_template(tokenizer.apply_chat_template(
            r["messages"][:-1], tokenize=True, add_generation_prompt=True))
        if len(full) > args.max_length: full = full[:args.max_length]
        labels = list(full)
        for i in range(min(len(prompt), len(labels))): labels[i] = -100
        return {"input_ids": full, "attention_mask": [1] * len(full), "labels": labels}
    encoded = [encode(r) for r in train]
    # A concrete, fail-fast verification that the CoT is part of supervised labels.
    first_target = train[0]["messages"][-1]["content"]
    supervised = tokenizer.decode([x for x in encoded[0]["labels"] if x != -100], skip_special_tokens=False)
    is_metamine = "<think>" in first_target
    if is_metamine != ("<think>" in supervised):
        raise SystemExit("CoT supervision check failed: assistant target was not labelled correctly")
    (out / "supervision_check.txt").write_text(
        f"condition: {'MetaMine' if is_metamine else 'No-CoT'}\n"
        f"assistant target starts with <think>: {is_metamine}\n"
        f"supervised token decoding contains <think>: {'<think>' in supervised}\n"
        f"supervised target preview: {supervised[:300]}\n", encoding="utf-8")

    data_collator = DataCollatorForSeq2Seq(
        tokenizer, padding=True, label_pad_token_id=-100, return_tensors="pt")
    first_batch = data_collator([encoded[0]])
    if not all(first_batch[name].ndim == 2 for name in ("input_ids", "attention_mask", "labels")):
        raise SystemExit("Training batch validation failed")

    quant = None if args.no_4bit else BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=quant,
        torch_dtype=torch.bfloat16, device_map="auto")
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM"))
    trainer = Trainer(model=model, train_dataset=Dataset.from_list(encoded),
        data_collator=data_collator,
        args=TrainingArguments(output_dir=str(out / "checkpoints"), num_train_epochs=args.epochs,
          learning_rate=args.lr, per_device_train_batch_size=args.batch_size,
          gradient_accumulation_steps=args.grad_accum, logging_steps=10, save_strategy="epoch",
          bf16=True, report_to="none", remove_unused_columns=False))
    trainer.train(); model.save_pretrained(out / "adapter"); tokenizer.save_pretrained(out / "adapter")
    model.config.use_cache = True; model.eval(); tokenizer.padding_side = "left"
    rows = []
    for r in test:
        encoded_prompt = tokenizer.apply_chat_template(
            r["messages"], tokenize=True, add_generation_prompt=True, return_tensors="pt")
        if isinstance(encoded_prompt, Mapping):
            ids = encoded_prompt["input_ids"].to(model.device)
            attention_mask = encoded_prompt.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(model.device)
        else:
            ids = encoded_prompt.to(model.device)
            attention_mask = None
        generation_args = {
            "input_ids": ids,
            "max_new_tokens": args.max_new_tokens,
            "do_sample": False,
            "pad_token_id": tokenizer.pad_token_id,
        }
        if attention_mask is not None:
            generation_args["attention_mask"] = attention_mask
        with torch.inference_mode():
            generated = model.generate(**generation_args)
        answer = tokenizer.decode(generated[0, ids.shape[1]:], skip_special_tokens=True)
        rows.append({"id": r["id"], "response": answer})
    (out / "predictions_test.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "run_info.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

if __name__ == "__main__": main()
