"""Download GSM8K, verify it, and build the fixed train/tune/eval split.

Source: the openai grade-school-math repository, train.jsonl and
test.jsonl. GSM8K is released under the MIT licence.

Split rule (fixed before any training):
  - Train file has 7,473 problems. A seed-42 shuffle holds out the
    first 200 as the tune slice. Final training uses the other 7,273.
  - The tune slice stays out of training for the whole project.
  - The 1,319-problem test file is the eval set. It is run once
    at the end as the reported number. It is never used for tuning.

This script writes:
  - data/train_final.jsonl  (7,273 rows)
  - data/tune.jsonl         (200 rows)
  - data/test.jsonl          (1,319 rows, verified copy)
  - data/eval_sample_32.jsonl (first 32 test rows, quick check)
  - data/split_manifest.json (counts, hashes, tune indices, seed)

The downloaded files must match the pinned SHA-256 values in
this file. If they do not, the script stops before any split
is written.

Run: python src/prepare_data.py [--data-dir data] [--seed 42]
Only the Python standard library is needed for this step.
"""

import argparse
import hashlib
import json
import random
import urllib.request
from pathlib import Path

TRAIN_URL = (
    "https://raw.githubusercontent.com/openai/grade-school-math/"
    "master/grade_school_math/data/train.jsonl"
)
TEST_URL = (
    "https://raw.githubusercontent.com/openai/grade-school-math/"
    "master/grade_school_math/data/test.jsonl"
)

EXPECTED_TRAIN_ROWS = 7473
EXPECTED_TEST_ROWS = 1319
TUNE_SIZE = 200
SAMPLE_SIZE = 32
DEFAULT_SEED = 42

# Golden hashes for the upstream files, verified by direct
# download on Dec 9. The split is only built when the downloaded
# files match these. Never regenerate the manifest from files
# that fail this check.
EXPECTED_TRAIN_SHA256 = "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465"
EXPECTED_TEST_SHA256 = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url, dest):
    if dest.exists():
        print("keeping existing", dest)
        return
    print("downloading", url)
    urllib.request.urlretrieve(url, dest)


def verify_hash(path, expected, name):
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(
            f"{name} hash mismatch: got {actual}, expected {expected}. "
            "Delete the file and re-run."
        )
    print(f"{name} hash matches the pinned value")


def load_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def check_answers(rows, name):
    missing = 0
    for row in rows:
        if "####" not in row.get("answer", ""):
            missing += 1
    if missing:
        raise ValueError(f"{name}: {missing} rows have no #### answer marker")
    print(f"{name}: all {len(rows)} rows carry a #### final answer")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    train_path = data_dir / "train.jsonl"
    test_path = data_dir / "test.jsonl"
    download(TRAIN_URL, train_path)
    download(TEST_URL, test_path)
    verify_hash(train_path, EXPECTED_TRAIN_SHA256, "train.jsonl")
    verify_hash(test_path, EXPECTED_TEST_SHA256, "test.jsonl")

    train = load_jsonl(train_path)
    test = load_jsonl(test_path)
    if len(train) != EXPECTED_TRAIN_ROWS:
        raise ValueError(f"train rows {len(train)}, expected {EXPECTED_TRAIN_ROWS}")
    if len(test) != EXPECTED_TEST_ROWS:
        raise ValueError(f"test rows {len(test)}, expected {EXPECTED_TEST_ROWS}")
    print(f"train rows: {len(train)}, test rows: {len(test)}")

    check_answers(train, "train")
    check_answers(test, "test")

    train_questions = [row["question"].strip() for row in train]
    test_questions = {row["question"].strip() for row in test}
    if len(set(train_questions)) != len(train_questions):
        raise ValueError("duplicate questions inside train")
    if len(set(test_questions)) != len(test_questions):
        raise ValueError("duplicate questions inside test")
    if set(train_questions) & test_questions:
        raise ValueError("train and test share questions")
    print("no duplicate questions, no train/test overlap")

    order = list(range(len(train)))
    random.Random(args.seed).shuffle(order)
    tune_idx = sorted(order[:TUNE_SIZE])
    final_idx = sorted(order[TUNE_SIZE:])
    assert len(tune_idx) == TUNE_SIZE
    assert len(final_idx) == EXPECTED_TRAIN_ROWS - TUNE_SIZE
    assert not (set(tune_idx) & set(final_idx))

    tune_rows = [train[i] for i in tune_idx]
    final_rows = [train[i] for i in final_idx]

    tune_path = data_dir / "tune.jsonl"
    final_path = data_dir / "train_final.jsonl"
    with open(tune_path, "w", encoding="utf-8") as handle:
        for row in tune_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(final_path, "w", encoding="utf-8") as handle:
        for row in final_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Fixed 32-example sample of the test set for the quick check.
    # First 32 rows, in file order. Never used for tuning.
    sample_path = data_dir / "eval_sample_32.jsonl"
    with open(sample_path, "w", encoding="utf-8") as handle:
        for row in test[:SAMPLE_SIZE]:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "source": "openai grade-school-math repository, train.jsonl and test.jsonl",
        "licence": "MIT",
        "train_url": TRAIN_URL,
        "test_url": TEST_URL,
        "train_sha256": sha256_file(train_path),
        "test_sha256": sha256_file(test_path),
        "train_rows": len(train),
        "test_rows": len(test),
        "seed": args.seed,
        "tune_size": len(tune_rows),
        "tune_indices": tune_idx,
        "final_train_rows": len(final_rows),
        "tune_file": "tune.jsonl",
        "final_train_file": "train_final.jsonl",
        "eval_file": "test.jsonl",
        "eval_sample_file": "eval_sample_32.jsonl",
        "eval_sample_rows": SAMPLE_SIZE,
        "eval_sample_sha256": sha256_file(sample_path),
        "tune_sha256": sha256_file(tune_path),
        "final_train_sha256": sha256_file(final_path),
        "rules": [
            "Tune slice stays out of training for the whole project.",
            "Checkpoint selection uses the tune slice only.",
            "The reported number comes from one locked greedy pass on the test set.",
            "The test set is also used for two pre-training base baselines (zero-shot and 4-shot) and three seeded sampling variance passes. Each pass is logged separately. No pass is re-run to shop for a better score.",
            "Eval answers are never used for tuning.",
        ],
    }
    manifest_path = data_dir / "split_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    print(f"wrote {tune_path} ({len(tune_rows)} rows)")
    print(f"wrote {final_path} ({len(final_rows)} rows)")
    print(f"wrote {sample_path} ({SAMPLE_SIZE} rows)")
    print(f"wrote {manifest_path}")


if __name__ == "__main__":
    main()
