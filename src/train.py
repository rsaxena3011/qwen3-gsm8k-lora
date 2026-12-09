"""QLoRA fine-tuning of Qwen3-1.7B on GSM8K.

What this does: loads Qwen/Qwen3-1.7B in 4-bit NF4, attaches LoRA
adapters, and trains on the 7,273-problem final training split.
Loss applies to the answer tokens only, never to the question.

Hardware target: one Kaggle Tesla T4 (16 GB). Settings are chosen
to fit: 4-bit base weights, FP16 compute (the T4 has no BF16
tensor cores), gradient checkpointing, microbatch 1 with
accumulation, 8-bit AdamW, max sequence length 512.

Training text uses calculator annotations stripped out, so the
model learns plain reasoning. Scoring only ever reads the text
after the final ####.

Run: python src/train.py --config configs/train_config.yaml
Resume: python src/train.py --config configs/train_config.yaml \
  --resume-from-checkpoint runs/run_seed42/checkpoint-455
Outputs: adapter checkpoints under the output dir, plus a
training_log.json with loss history, config, seed, versions,
data hashes, and dropped-row counts.

This script needs torch, transformers, peft, bitsandbytes and
accelerate. It does not run on CPU in any reasonable time.
"""

import argparse
import importlib.metadata
import json
import time
from pathlib import Path

import torch
import yaml
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    set_seed,
)

from extract import strip_calculator_annotations

PROMPT_TEMPLATE = "Question: {question}\nAnswer:"


def build_text(question, answer):
    clean_answer = strip_calculator_annotations(answer.strip())
    return PROMPT_TEMPLATE.format(question=question.strip()) + " " + clean_answer


class SFTDataset(Dataset):
    """Tokenized GSM8K rows with loss masked to the answer part.

    The answer start is found by character offset, not by assuming
    the prompt tokens are a prefix of the full tokens. That prefix
    assumption breaks when the tokenizer merges across the boundary.
    If one token straddles the boundary, it is masked, so its
    answer characters get no loss. At most one token per row can
    be affected. The Kaggle smoke test counts straddling tokens
    across a sample of rows and prints the count.
    """

    def __init__(self, rows, tokenizer, max_len):
        self.examples = []
        self.dropped_indices = []
        for index, row in enumerate(rows):
            prompt = PROMPT_TEMPLATE.format(question=row["question"].strip())
            full = build_text(row["question"], row["answer"])
            encoding = tokenizer(
                full, add_special_tokens=True, return_offsets_mapping=True
            )
            full_ids = encoding["input_ids"]
            offsets = encoding["offset_mapping"]
            if len(full_ids) > max_len:
                self.dropped_indices.append(index)
                continue
            answer_start = len(prompt)
            split = len(full_ids)
            for token_index, (start, _end) in enumerate(offsets):
                if start >= answer_start:
                    split = token_index
                    break
            labels = [-100] * split + full_ids[split:]
            self.examples.append({"input_ids": full_ids, "labels": labels})

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


class Collator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, features):
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids = []
        labels = []
        attention = []
        for feature in features:
            pad = max_len - len(feature["input_ids"])
            input_ids.append(feature["input_ids"] + [self.pad_id] * pad)
            labels.append(feature["labels"] + [-100] * pad)
            attention.append([1] * len(feature["input_ids"]) + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention, dtype=torch.long),
        }


def load_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main():
    parser = argparse.ArgumentParser(description="QLoRA SFT of Qwen3-1.7B on GSM8K.")
    parser.add_argument("--config", default="configs/train_config.yaml")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help="Checkpoint dir to resume from, e.g. runs/run_seed42/checkpoint-455.",
    )
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if args.seed is not None:
        cfg["seed"] = args.seed
    output_dir = Path(args.output_dir or cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    set_seed(cfg["seed"])

    tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        cfg["base_model"],
        quantization_config=bnb_config,
        # Single-GPU training: pin the whole quantized model to
        # this GPU. device_map="auto" splits it across devices
        # and accelerate then refuses to train it ("can't train
        # a model loaded in 4-bit on a different device").
        device_map={"": torch.cuda.current_device()},
        trust_remote_code=False,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        target_modules=cfg["target_modules"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    rows = load_jsonl(cfg["train_file"])
    dataset = SFTDataset(rows, tokenizer, cfg["max_len"])
    print(f"training rows kept after length filter: {len(dataset)} of {len(rows)}")
    if dataset.dropped_indices:
        print(f"dropped {len(dataset.dropped_indices)} rows over {cfg['max_len']} tokens")
        print(f"dropped row indices: {dataset.dropped_indices}")

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=cfg["microbatch"],
        gradient_accumulation_steps=cfg["grad_accum"],
        num_train_epochs=cfg["epochs"],
        learning_rate=cfg["learning_rate"],
        lr_scheduler_type=cfg["lr_scheduler_type"],
        weight_decay=cfg["weight_decay"],
        max_grad_norm=cfg["max_grad_norm"],
        warmup_ratio=cfg["warmup_ratio"],
        logging_steps=cfg["logging_steps"],
        save_strategy="epoch",
        save_total_limit=cfg["save_total_limit"],
        fp16=True,
        optim="adamw_bnb_8bit",
        gradient_checkpointing=True,
        report_to=[],
        seed=cfg["seed"],
        data_seed=cfg["seed"],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=Collator(tokenizer.pad_token_id),
    )

    started = time.time()
    result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    elapsed = time.time() - started
    trainer.save_model(str(output_dir / "final_adapter"))
    tokenizer.save_pretrained(str(output_dir / "final_adapter"))

    versions = {}
    for package in ("torch", "transformers", "peft", "bitsandbytes", "accelerate"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed"
    manifest = {}
    manifest_path = Path(cfg["train_file"]).parent / "split_manifest.json"
    if manifest_path.exists():
        with open(manifest_path, encoding="utf-8") as handle:
            manifest = json.load(handle)

    log = {
        "base_model": cfg["base_model"],
        "train_file": cfg["train_file"],
        "train_rows_in_file": len(rows),
        "train_rows_kept": len(dataset),
        "dropped_row_count": len(dataset.dropped_indices),
        "dropped_row_indices": dataset.dropped_indices,
        "seed": cfg["seed"],
        "resumed_from": args.resume_from_checkpoint,
        "config": cfg,
        "loss_history": trainer.state.log_history,
        "train_loss": result.training_loss,
        "train_runtime_seconds": round(elapsed, 1),
        "train_runtime_minutes": round(elapsed / 60, 1),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "versions": versions,
        "data_hashes": {
            "train_sha256": manifest.get("train_sha256"),
            "test_sha256": manifest.get("test_sha256"),
            "tune_sha256": manifest.get("tune_sha256"),
            "final_train_sha256": manifest.get("final_train_sha256"),
            "eval_sample_sha256": manifest.get("eval_sample_sha256"),
        },
    }
    with open(output_dir / "training_log.json", "w", encoding="utf-8") as handle:
        json.dump(log, handle, indent=2)
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
