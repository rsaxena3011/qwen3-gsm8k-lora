"""Tests for the fixed GSM8K split. Run: python -m unittest discover tests"""

import hashlib
import json
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


class TestSplit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((DATA / "split_manifest.json").read_text())
        cls.train = load_jsonl(DATA / "train.jsonl")
        cls.test = load_jsonl(DATA / "test.jsonl")
        cls.tune = load_jsonl(DATA / "tune.jsonl")
        cls.final = load_jsonl(DATA / "train_final.jsonl")

    def test_counts(self):
        self.assertEqual(len(self.train), 7473)
        self.assertEqual(len(self.test), 1319)
        self.assertEqual(len(self.tune), 200)
        self.assertEqual(len(self.final), 7273)

    def test_manifest_counts_match(self):
        self.assertEqual(self.manifest["train_rows"], 7473)
        self.assertEqual(self.manifest["test_rows"], 1319)
        self.assertEqual(self.manifest["tune_size"], 200)
        self.assertEqual(self.manifest["final_train_rows"], 7273)

    def test_manifest_hashes_match_files(self):
        self.assertEqual(
            self.manifest["train_sha256"], sha256_file(DATA / "train.jsonl")
        )
        self.assertEqual(
            self.manifest["test_sha256"], sha256_file(DATA / "test.jsonl")
        )
        self.assertEqual(
            self.manifest["tune_sha256"], sha256_file(DATA / "tune.jsonl")
        )
        self.assertEqual(
            self.manifest["final_train_sha256"],
            sha256_file(DATA / "train_final.jsonl"),
        )

    def test_tune_and_final_partition_train(self):
        train_q = {row["question"] for row in self.train}
        tune_q = {row["question"] for row in self.tune}
        final_q = {row["question"] for row in self.final}
        self.assertEqual(tune_q | final_q, train_q)
        self.assertFalse(tune_q & final_q)

    def test_tune_not_in_test(self):
        tune_q = {row["question"] for row in self.tune}
        test_q = {row["question"] for row in self.test}
        self.assertFalse(tune_q & test_q)

    def test_tune_indices_reproduce_from_seed(self):
        import random

        order = list(range(len(self.train)))
        random.Random(self.manifest["seed"]).shuffle(order)
        self.assertEqual(sorted(order[:200]), self.manifest["tune_indices"])

    def test_eval_sample_is_first_32_test_rows(self):
        sample = load_jsonl(DATA / "eval_sample_32.jsonl")
        self.assertEqual(len(sample), 32)
        self.assertEqual(sample, self.test[:32])
        self.assertEqual(
            self.manifest["eval_sample_sha256"],
            sha256_file(DATA / "eval_sample_32.jsonl"),
        )

    def test_every_row_has_final_answer(self):
        for rows in (self.train, self.test, self.tune, self.final):
            for row in rows:
                self.assertIn("####", row["answer"])


if __name__ == "__main__":
    unittest.main()
