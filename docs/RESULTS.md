# Results — Qwen3-1.7B GSM8K LoRA (Kaggle T4, seed 42)

All numbers below are the recorded Kaggle run of Dec 9, 2026. The metric
files in `outputs/` are the exact files from that run, written into the
repo from the session because the session itself has no GitHub login
and could not push. The session's own baseline commit (27839d1) never
reached origin; these files are the same record.

## Baselines (Block 2, base Qwen/Qwen3-1.7B, greedy, max 256 new tokens)

| Split | Shot | Correct | Accuracy | Extraction failures |
| --- | --- | --- | --- | --- |
| test (1,319) | 0 | 0 | 0.0 | 1,319 |
| test (1,319) | 4 | 1 | 0.00076 | 65 |
| tune (200) | 0 | 0 | 0.0 | 200 |
| tune (200) | 4 | 0 | 0.0 | 7 |

The base model almost never emits an extractable `####` answer. 4-shot
fixes most extraction failures but still yields 1 correct answer.

## Training (Block 3)

- 3 epochs, 7,273 rows, LoRA rank 16, lr 2e-4 cosine, microbatch 1,
  grad accum 16, max len 512.
- 681 steps, 290.5 minutes, final train loss 0.2572 (loss fell from
  0.63 at step 10 to about 0.20-0.26 through the run).
- Checkpoints: checkpoint-228, checkpoint-456, checkpoint-681,
  plus final_adapter.
- Versions: torch 2.6.0+cu126, transformers 4.51.3, peft 0.14.0,
  bitsandbytes 0.45.5, accelerate 1.3.0, Tesla T4.
- Full loss history: `runs/run_seed42/training_log.json`.

## Checkpoint pick (Block 4, tune slice, 200 problems, greedy)

- checkpoint-228: 0.225 (45 correct) — not picked
- checkpoint-456: 0.275 (55 correct) — PICKED
- checkpoint-681: 0.215 (43 correct) — not picked

Tune numbers in full: 228: 45/200, CI [0.17, 0.285], extraction
failures 74. 456: 55/200, CI [0.215, 0.34], extraction failures 68.
681: 43/200, CI [0.16, 0.275], extraction failures 65.

Epoch 2 beat epoch 3 on tune, so the picked adapter is
checkpoint-456, copied to `runs/picked_adapter`.

## Locked eval (Block 5, one run, greedy, test set, 1,319 problems)

- **Accuracy 0.2055 (271 correct of 1,319)**, 95% CI [0.184, 0.227].
- Extraction failures 515. File: `outputs/eval_final/metrics.json`.
- Eval lock: `outputs/eval_final/eval_lock.json`, finished
  2026-12-09 15:13 UTC. Not re-run.

Note on a small discrepancy: the eval's printed stdout summary showed
CI [0.18420, 0.22775] and 513 extraction failures, while the
metrics.json file on disk shows CI [0.18423, 0.22745] and 515
extraction failures. Accuracy (0.20546) and correct count (271) agree
in both. The file governs; this note records the difference.

## What the number means

Base model: 0.0. Fine-tuned adapter: 0.2055. The training taught the
model the answer format and a real share of the maths. The biggest
remaining lever is extraction: 515 of 1,319 answers (39%) still do
not parse, so format compliance alone would lift the score a lot.

## Still owed (freeze Dec 10, 2026, 22:30 IST)

- Block 6 variance: three seeded sampling passes at temperature 0.7.
- Writeup filled from these metrics, README result tables updated.
- Publish the picked adapter to Hugging Face.
- The picked adapter (69.8 MB) was rescued from the Kaggle session
  before it expired; confirm it is in hand before publishing.
