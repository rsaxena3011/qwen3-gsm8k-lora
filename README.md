# Qwen3-1.7B: Efficient LoRA Fine-Tuning for Mathematical Reasoning

Fine-tune Qwen3-1.7B on GSM8K with QLoRA on a single Kaggle T4,
and measure the gain against the base model with a fixed scoring
rule. Small model, small GPU, honest numbers.

## Status

Build complete. GPU runs not yet done. Results in docs/WRITEUP.md
are marked NOT YET RUN until the locked final eval lands.

## What is inside

- `src/prepare_data.py` downloads GSM8K, verifies it, and builds
  the fixed split: 7,273 train, 200 tune, 1,319 eval.
- `src/train.py` runs QLoRA SFT: 4-bit NF4, rank 16, 3 epochs.
- `src/evaluate.py` runs greedy eval with exact-match scoring
  on the text after the final `####`.
- `src/extract.py` holds the scoring rule. It is fixed before
  any run and covered by tests.
- `tests/` runs with the standard library only:
  `python -m unittest discover tests`
- `kaggle/` holds the GPU smoke test and the ordered pipeline
  script. `docs/RUNBOOK.md` walks through it block by block.
- `docs/WRITEUP.md` is the full report.

## Quick start

```bash
pip install -r requirements.txt
python src/prepare_data.py --data-dir data
python -m unittest discover tests
```

GPU work needs a T4. See `docs/RUNBOOK.md`.

## Data

GSM8K, MIT licence, from the openai grade-school-math
repository. Hashes and the split manifest are in
`data/split_manifest.json`. The tune slice stays out of
training. The test set is run once for the reported number.

## Results

NOT YET RUN. See docs/WRITEUP.md. When the runs land, the
picked adapter will sit at runs/picked_adapter/, and the
locked eval will sit at outputs/eval_final/.

## Licence

Code is MIT. See LICENSE. GSM8K data keeps its own MIT licence.
