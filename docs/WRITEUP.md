# Qwen3-1.7B: Efficient LoRA Fine-Tuning for Mathematical Reasoning

An independent engineering project. It fine-tunes Qwen3-1.7B on
GSM8K with QLoRA on a single Kaggle T4, and measures the gain
against the base model with a fixed, pre-registered scoring rule.

Status: build complete, GPU runs not yet done. Every number
below marked NOT YET RUN is a placeholder. No metric in this
file comes from a run that has not happened.

## What is planned

- Base model: Qwen/Qwen3-1.7B, to be loaded in 4-bit NF4.
- Method: QLoRA, rank 16, alpha 32, dropout 0.05, 3 epochs,
  learning rate 2e-4 with cosine decay, max length 512,
  microbatch 1 with 16 accumulation steps, 8-bit AdamW,
  gradient checkpointing. Loss applies to answer tokens only.
  Training text uses calculator annotations stripped out.
- Data: GSM8K, MIT licence. Train file 7,473 problems, test
  file 1,319 problems. A seed-42 shuffle holds out 200 train
  problems as a tune slice. Final training will use 7,273
  problems. The tune slice never enters training.
- Hardware: Kaggle Tesla T4, 16 GB. To be recorded honestly at
  run time in the run log.

## How it is scored

Exact match on the text after the final `####`, after numeric
normalization (so 72, 72.0 and $72 count as the same answer).
No match if `####` is absent. No substring matching. The rule
was fixed before any run, and the code is in src/extract.py.

Tuning will use only the 200-problem tune slice, never the
test set. Checkpoint selection will use the tune slice. The
reported number will come from one locked greedy pass on the
test set. The test set is also used for two pre-training base
baselines (zero-shot and 4-shot) and three seeded sampling
variance passes. Each pass is logged separately, and no pass
is re-run to shop for a better score.

## Results

NOT YET RUN. The table below is filled from metrics.json after
the locked final eval.

| Model | Exact-match accuracy |
| Base, zero-shot | NOT YET RUN |
| Base, 4-shot | NOT YET RUN |
| Tuned, zero-shot | NOT YET RUN |

Variance: three seeded sampling passes at temperature 0.7.
NOT YET RUN.

## What the numbers will and will not show

- The tuned model is compared against the stronger base prompt
  (4-shot), not only the zero-shot base. A gain over zero-shot
  alone would be a weak claim.
- Qwen3-1.7B already reasons well. A flat result, tuned equal
  to base, is a real outcome and will be reported as one, with
  the error analysis to explain it.
- One final run and one final locked evaluation. This is not a
  three-repeat result, and this file does not claim it is.

## How to reproduce

Quick check (under 30 minutes on a fresh GPU runtime, after
the adapter is published): load the published adapter from
runs/picked_adapter and evaluate the fixed 32-example sample.
NOT YET RUN, no adapter is published yet. See the Dockerfile
and docker-compose.yml.

Full reproduction: the training recipe and the full eval, with
real runtimes recorded separately. It does not reproduce in
minutes, and this file does not claim it does.

1. `bash kaggle/run_all.sh setup` (tests plus data split)
2. `bash kaggle/run_all.sh smoke` (GPU load check)
3. `bash kaggle/run_all.sh baseline` (base model scores)
4. `bash kaggle/run_all.sh train` (final SFT run)
5. `bash kaggle/run_all.sh pick` (checkpoint pick on tune,
   copies the winner to runs/picked_adapter)
6. `bash kaggle/run_all.sh eval` (locked eval of the picked
   adapter, once)

## Data

GSM8K train and test files, with SHA-256 hashes and the split
manifest, live in data/split_manifest.json. The split script is
src/prepare_data.py. Re-running it reproduces the same split.

## Limits

- Single GPU, single final run. No hyperparameter search is
  planned. The tune slice is 200 problems, so checkpoint
  selection on it is noisy.
- GSM8K is grade-school maths with short answers. Nothing here
  claims general maths ability.
- The adapter plus the eval script proves the pipeline runs.
  It does not prove full training reproduces quickly.
