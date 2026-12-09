"""Evaluate a model on GSM8K with greedy decoding.

Modes:
  - base: evaluate the base model. Use --few-shot 4 for the fixed
    few-shot baseline, --few-shot 0 for the plain zero-shot prompt.
  - adapter: evaluate a LoRA adapter on top of the base model.

Prompt format matches training exactly: "Question: ...\nAnswer:".
Few-shot examples are drawn from the tune slice (never from the
eval set), in fixed order, and their questions are recorded in
metrics.json, so the baseline is reproducible from the outputs.
Training text and few-shot examples both use calculator
annotations stripped out, so the eval prompt matches training.

Scoring: exact match on the text after the final ####, after
numeric normalization. See src/extract.py for the rule.

Outputs (under --output-dir):
  - predictions.jsonl (one row per eval problem: question, gold,
    prediction, extracted answer, correct, extraction failure)
  - metrics.json (accuracy, counts, extraction failures, config,
    bootstrap 95% CI for the accuracy)

Variance repeats: run the same command with --seed N for seeded
sampling passes (temperature set by --temperature). The main
reported number is always the greedy pass (temperature 0).

Run: python src/evaluate.py --mode adapter --adapter runs/picked_adapter
     python src/evaluate.py --mode base --few-shot 4
"""

import argparse
import json
import random
from pathlib import Path

import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    set_seed,
)

from extract import score_prediction, strip_calculator_annotations

PROMPT_TEMPLATE = "Question: {question}\nAnswer:"


def load_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def build_prompt(question, few_shot_rows):
    parts = []
    for row in few_shot_rows:
        clean_answer = strip_calculator_annotations(row["answer"].strip())
        parts.append(
            PROMPT_TEMPLATE.format(question=row["question"].strip())
            + " "
            + clean_answer
        )
    # The final prompt ends with "Answer: " plus a trailing space,
    # exactly like training text. Without the space, generation
    # starts from a prompt the model never saw in training.
    parts.append(PROMPT_TEMPLATE.format(question=question.strip()) + " ")
    return "\n\n".join(parts)


def bootstrap_ci(correct_flags, n_resamples=10000, seed=42):
    """Paired bootstrap 95% CI for accuracy, standard library only."""
    rng = random.Random(seed)
    n = len(correct_flags)
    mean = sum(correct_flags) / n
    means = []
    for _ in range(n_resamples):
        total = sum(correct_flags[rng.randrange(n)] for _ in range(n))
        means.append(total / n)
    means.sort()
    low = means[int(0.025 * n_resamples)]
    high = means[int(0.975 * n_resamples) - 1]
    return {"accuracy": mean, "ci_low": low, "ci_high": high}


def main():
    parser = argparse.ArgumentParser(description="Greedy GSM8K evaluation.")
    parser.add_argument("--mode", choices=["base", "adapter"], required=True)
    parser.add_argument("--base-model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--eval-file", default="data/test.jsonl")
    parser.add_argument("--tune-file", default="data/tune.jsonl")
    parser.add_argument("--few-shot", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N eval rows (quick check).",
    )
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    if args.mode == "adapter" and not args.adapter:
        parser.error("--adapter is required in adapter mode")
    do_sample = args.temperature != 0.0

    set_seed(args.seed)

    eval_rows = load_jsonl(args.eval_file)
    if args.limit is not None:
        if args.limit <= 0:
            parser.error("--limit must be at least 1")
        eval_rows = eval_rows[: args.limit]
        print(f"limited to the first {len(eval_rows)} eval rows")
    if not eval_rows:
        parser.error(f"no eval rows in {args.eval_file}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    few_shot_rows = []
    if args.few_shot > 0:
        tune_rows = load_jsonl(args.tune_file)
        few_shot_rows = tune_rows[: args.few_shot]
        print(f"few-shot examples: {args.few_shot}, from tune slice, fixed order")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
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
        args.base_model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=False,
    )
    if args.mode == "adapter":
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    prompts = [build_prompt(row["question"], few_shot_rows) for row in eval_rows]
    predictions = []
    generator = None
    if do_sample:
        generator = torch.Generator(device=model.device).manual_seed(args.seed)
    for start in range(0, len(prompts), args.batch_size):
        batch_prompts = prompts[start : start + args.batch_size]
        inputs = tokenizer(
            batch_prompts, return_tensors="pt", padding=True
        ).to(model.device)
        generate_kwargs = {
            "max_new_tokens": args.max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": tokenizer.pad_token_id,
        }
        if do_sample:
            generate_kwargs["temperature"] = args.temperature
            generate_kwargs["generator"] = generator
        with torch.no_grad():
            outputs = model.generate(**inputs, **generate_kwargs)
        for index, output in enumerate(outputs):
            prompt_len = inputs["input_ids"][index].shape[0]
            generated = tokenizer.decode(
                output[prompt_len:], skip_special_tokens=True
            )
            row = eval_rows[start + index]
            scored = score_prediction(generated, row["answer"])
            predictions.append(
                {
                    "question": row["question"],
                    "gold_answer": row["answer"],
                    "prediction": generated,
                    "extracted": scored["extracted"],
                    "correct": scored["correct"],
                    "extraction_failed": scored["extraction_failed"],
                }
            )
        print(f"evaluated {min(start + args.batch_size, len(prompts))}/{len(prompts)}")

    correct_flags = [1 if p["correct"] else 0 for p in predictions]
    accuracy = sum(correct_flags) / len(correct_flags)
    failures = sum(1 for p in predictions if p["extraction_failed"])
    ci = bootstrap_ci(correct_flags)

    pred_path = output_dir / "predictions.jsonl"
    with open(pred_path, "w", encoding="utf-8") as handle:
        for pred in predictions:
            handle.write(json.dumps(pred, ensure_ascii=False) + "\n")

    metrics = {
        "mode": args.mode,
        "base_model": args.base_model,
        "adapter": args.adapter,
        "eval_file": args.eval_file,
        "eval_rows": len(eval_rows),
        "limit": args.limit,
        "few_shot": args.few_shot,
        "few_shot_questions": [row["question"] for row in few_shot_rows],
        "temperature": args.temperature,
        "seed": args.seed,
        "max_new_tokens": args.max_new_tokens,
        "correct": sum(correct_flags),
        "incorrect": len(correct_flags) - sum(correct_flags),
        "accuracy": accuracy,
        "ci_low": ci["ci_low"],
        "ci_high": ci["ci_high"],
        "extraction_failures": failures,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
    }
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
