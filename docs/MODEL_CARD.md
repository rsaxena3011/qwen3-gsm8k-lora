# Qwen3-1.7B GSM8K LoRA

Base model: Qwen/Qwen3-1.7B

## What this will be

A LoRA adapter to be fine-tuned on 7,273 GSM8K training
problems. Planned training: QLoRA on a single Kaggle Tesla
T4, 4-bit NF4, rank 16, alpha 32, 3 epochs, learning rate
2e-4.

Status: NOT YET RUN. This card is filled in after the locked
final eval. Do not use any number here until then.

## Intended use

Grade-school maths word problems in the GSM8K style. Short
answers with step by step working. Not a general maths model.

## Training data

GSM8K train split, 7,273 problems after holding out a
200-problem tune slice. MIT licence. Split manifest in the
repo under data/split_manifest.json.

## Eval

NOT YET RUN. Greedy decoding on the full 1,319-problem GSM8K
test set, exact match on the text after the final `####`.
Base model scores for comparison: NOT YET RUN.

## Files

In the repo, the picked adapter lives at
runs/picked_adapter/, copied from the epoch checkpoint with
the best tune-slice score. The pick record is
runs/picked_adapter/picked.json.

## Limits

- Single GPU, single final run, no hyperparameter search.
- The tune slice is 200 problems, so checkpoint selection
  on it is noisy.
- GSM8K is grade-school maths. Nothing here claims general
  maths ability.
- One final run and one final evaluation. Not a three-repeat
  result.
