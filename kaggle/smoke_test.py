"""GPU smoke test for the Kaggle T4 run.

This test exercises the real training and eval path on a tiny
slice, so a bug in masking, checkpointing, or the eval batch
fails here instead of hours into the real run.

What it does:
  1. Loads Qwen3-1.7B in 4-bit NF4 with FP16 compute (the T4
     has no BF16 tensor cores) and attaches the LoRA config
     from configs/train_config.yaml.
  2. Counts tokens that straddle the prompt/answer boundary
     across 100 training rows. A straddling token is masked
     and gets no loss; the count is printed, not fatal.
  3. Runs one real Trainer step on 4 training rows with the
     real SFTDataset, Collator, and TrainingArguments, then
     saves and reloads one checkpoint.
  4. Runs one eval batch of 8 generations through the same
     generate path evaluate.py uses, to prove the batch fits.

Run: python kaggle/smoke_test.py
Needs torch, transformers, peft, bitsandbytes, accelerate.
"""

import json
import sys
from pathlib import Path

import torch
import yaml
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    set_seed,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from extract import strip_calculator_annotations  # noqa: E402
from train import Collator, SFTDataset  # noqa: E402

BASE_MODEL = "Qwen/Qwen3-1.7B"
PROMPT_TEMPLATE = "Question: {question}\nAnswer:"


def load_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main():
    set_seed(42)
    print("cuda available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("device:", torch.cuda.get_device_name(0))
        print(
            "memory total GB:",
            round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1),
        )

    with open("configs/train_config.yaml", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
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
    model = get_peft_model(
        model,
        LoraConfig(
            r=cfg["lora_r"],
            lora_alpha=cfg["lora_alpha"],
            lora_dropout=cfg["lora_dropout"],
            target_modules=cfg["target_modules"],
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()

    rows = load_jsonl("data/train_final.jsonl")

    # Boundary check: count tokens straddling prompt and answer.
    # Training text strips calculator annotations first, so the
    # count below uses the same cleaned text as training.
    straddling = 0
    for row in rows[:100]:
        prompt = PROMPT_TEMPLATE.format(question=row["question"].strip())
        clean_answer = strip_calculator_annotations(row["answer"].strip())
        full = prompt + " " + clean_answer
        encoding = tokenizer(
            full, add_special_tokens=True, return_offsets_mapping=True
        )
        for start, end in encoding["offset_mapping"]:
            if start < len(prompt) < end:
                straddling += 1
                break
    print(f"straddling tokens in first 100 rows: {straddling} (masked, no loss)")

    # One real Trainer step on 4 rows, then save and reload.
    dataset = SFTDataset(rows[:4], tokenizer, cfg["max_len"])
    print(f"smoke dataset rows kept: {len(dataset)} of 4")
    training_args = TrainingArguments(
        output_dir="runs/smoke",
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        max_steps=1,
        learning_rate=cfg["learning_rate"],
        lr_scheduler_type=cfg["lr_scheduler_type"],
        weight_decay=cfg["weight_decay"],
        max_grad_norm=cfg["max_grad_norm"],
        warmup_ratio=cfg["warmup_ratio"],
        logging_steps=1,
        save_strategy="steps",
        save_steps=1,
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
    result = trainer.train()
    print("trainer step loss:", round(result.training_loss, 4))
    trainer.save_model("runs/smoke/final_adapter")
    print("checkpoint saved and reloaded:")
    reloaded = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=False,
    )
    from peft import PeftModel as PeftReload

    PeftReload.from_pretrained(reloaded, "runs/smoke/final_adapter")
    print("reload done")

    # One eval batch of 8 generations through the real path.
    # The prompt ends with "Answer: " plus a trailing space,
    # exactly like training text and evaluate.py.
    prompts = [
        PROMPT_TEMPLATE.format(question=row["question"].strip()) + " "
        for row in rows[:8]
    ]
    inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=32,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    print(f"eval batch generated: {outputs.shape[0]} rows, {outputs.shape[1]} tokens")
    if torch.cuda.is_available():
        print("memory used GB:", round(torch.cuda.max_memory_allocated() / 1e9, 2))
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
