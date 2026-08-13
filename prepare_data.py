"""Build PubMedQA splits in instruction format.

Uses the official PubMedQA test set (500 expert-annotated questions) so results
stay comparable with published numbers. The remaining 500 labelled questions are
split into train/validation.
"""

import argparse
import json
import random
from pathlib import Path

import requests
from datasets import load_dataset

from prompts import format_evidence

TEST_IDS_URL = (
    "https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/test_ground_truth.json"
)


def load_official_test_ids(cache_path: Path) -> set[str]:
    if not cache_path.exists():
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        response = requests.get(TEST_IDS_URL, timeout=60)
        response.raise_for_status()
        cache_path.write_text(response.text)
    return set(json.loads(cache_path.read_text()).keys())


def to_record(row) -> dict:
    context = row["context"]
    return {
        "pubid": str(row["pubid"]),
        "question": row["question"],
        "evidence": format_evidence(context["contexts"], context.get("labels")),
        "long_answer": row["long_answer"],
        "label": row["final_decision"].strip().lower(),
    }


def write_jsonl(path: Path, records: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--val-size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    test_ids = load_official_test_ids(args.out_dir / "raw" / "test_ground_truth.json")
    dataset = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train")

    test, pool = [], []
    for row in dataset:
        record = to_record(row)
        (test if record["pubid"] in test_ids else pool).append(record)

    random.Random(args.seed).shuffle(pool)
    val, train = pool[: args.val_size], pool[args.val_size :]

    for name, records in (("train", train), ("val", val), ("test", test)):
        write_jsonl(args.out_dir / f"{name}.jsonl", records)
        counts = {}
        for record in records:
            counts[record["label"]] = counts.get(record["label"], 0) + 1
        print(f"{name:5s} {len(records):4d}  {counts}")


if __name__ == "__main__":
    main()
