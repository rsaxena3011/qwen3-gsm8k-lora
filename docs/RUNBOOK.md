# Runbook: Kaggle T4 steps

This is the step by step guide for running the GPU work on
Kaggle. The local repo is already built and tested. The steps
below need a browser and a Kaggle account, so they are run by
hand, one block at a time.

## Before you start

- Kaggle account with GPU quota. Free tier gives 30 GPU hours a
  week. Sessions last up to 12 hours.
- This repo, uploaded to the notebook or cloned from GitHub.
- A T4 GPU attached to the notebook. Confirm it with the smoke
  test before anything else.

## Block 0: setup (about 10 minutes)

1. Create a new Kaggle notebook, GPU accelerator on, T4.
2. Upload this repo, or clone it from GitHub.
3. Run: `bash kaggle/run_all.sh setup`
4. This installs the packages, runs the 29 unit tests, and
   rebuilds the data split. All tests must pass. If the split
   hashes differ from data/split_manifest.json, stop and report
   it. Do not train on a split that does not match.

## Block 1: smoke test (about 10 minutes)

1. Run: `bash kaggle/run_all.sh smoke`
2. Expect: 4-bit model loads, one forward and backward pass
   runs, memory used stays under 16 GB, SMOKE TEST PASSED.
3. If it runs out of memory, stop. Do not lower the rank
   silently. Record the error and the memory numbers.

## Block 2: base baselines (about 1 to 2 hours)

1. Run: `bash kaggle/run_all.sh baseline`
2. This evaluates the base model four ways: zero-shot and
   4-shot, each on the 200-problem tune slice and on the
   1,319-problem test set.
3. Save the four metrics.json files. They are the baseline
   every later gain is measured against.

## Block 3: final training (about 4 to 8 hours)

1. Run: `bash kaggle/run_all.sh train`
2. This trains on the 7,273-problem final split, 3 epochs,
   LoRA rank 16, learning rate 2e-4. Checkpoints and logs go
   to runs/run_seed42/. A repeat with another seed writes to
   its own dir, runs/run_seed43, and never overwrites the
   first run.
3. Checkpoints save every epoch. Download them between
   blocks. Kaggle sessions can end without warning, so do
   not leave the only copy in the notebook.
4. If the session dies mid-run, resume from the last
   checkpoint with:
   `RESUME=runs/run_seed42/checkpoint-455 bash kaggle/run_all.sh train`
   Use the real checkpoint number from runs/run_seed42, which
   lands near 455, 910, and 1365 for 3 epochs. The run
   continues from that checkpoint instead of restarting from
   epoch 0. Record the interruption in the run log.

## Block 4: pick the checkpoint (about 30 minutes)

1. Run: `bash kaggle/run_all.sh pick`
2. Each epoch checkpoint is scored on the 200-problem tune
   slice. The best tune score picks the adapter, and the
   winner is copied to runs/picked_adapter/ with a picked.json
   record. Ties keep the earliest checkpoint.
3. The test set is not touched in this step.

## Block 5: locked final eval (about 1 hour, run once)

1. Run: `bash kaggle/run_all.sh eval`
2. This is the one reported number: greedy decoding on the
   full 1,319-problem test set, on runs/picked_adapter.
   Run it once. The pipeline refuses a second run unless
   EVAL_FORCE=1, and a forced re-run is recorded in
   outputs/eval_final/eval_lock.json. Do not re-run it to
   shop for a better score.

Test set passes, named so nothing is hidden: two pre-training
base baselines (Block 2), this one locked greedy eval, and
three seeded sampling variance passes (Block 6). Each pass is
logged separately.

## Block 6: variance repeats (about 2 to 3 hours)

1. Run: `bash kaggle/run_all.sh variance`
2. Three seeded sampling passes at temperature 0.7 on the
   test set, on runs/picked_adapter. This measures decoding
   variance only.
3. Full training-seed repeats need three separate train
   runs. Do them only if GPU quota allows, and record each
   run separately.

## After the runs

1. Download runs/ and outputs/ in full.
2. Record exact package versions, GPU model, and runtimes
   in docs/WRITEUP.md. Fill in the result tables from the
   metrics.json files, not from memory.
3. Publish the picked adapter to Hugging Face with the model
   card in docs/MODEL_CARD.md. Then update the README links.

## What to do if something fails

- Out of memory: record the memory numbers first, then stop.
  Do not quietly shrink the model or the batch.
- `import torch` fails with `undefined symbol:
  ncclCommWindowRegister` or `ncclCommWindowDeregister`:
  torch 2.11 needs NCCL window symbols this Kaggle image
  cannot provide (system libnccl too old, pip NCCL 2.28.9
  lacks Deregister). Do NOT chase newer NCCL wheels. The
  fix is in the repo: torch is pinned to 2.6.0 with its
  matching torchvision 0.21.0, the pair the project was
  designed for. Pull, re-run setup, then smoke.
- `KeyError: 'qwen3'` when loading the model: transformers
  is older than 4.51.0 and does not know the Qwen3
  architecture. The repo pins transformers 4.51.x for this
  reason. Pull, re-run setup, then smoke.
- `ValueError: You can't train a model that has been loaded
  in 8-bit or 4-bit precision on a different device`: the
  model was loaded with device_map="auto", which splits it
  across devices, and accelerate refuses to train it. The
  training paths (src/train.py, kaggle/smoke_test.py) pin
  the model to one GPU with device_map={"": current
  device}. The eval-only load in evaluate.py keeps "auto";
  it never goes through Trainer. Pull, re-run setup, then
  smoke.
- Session timeout: download whatever checkpoints exist, then
  resume as described in Block 3.
- A metric looks wrong: check the predictions.jsonl file
  before re-running anything. The predictions are the truth.
