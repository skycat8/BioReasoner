"""Annotator calibration: label examples blind, then score against expert labels.

    python annotation.py make            # writes annotation/task.md + answers.txt
    python annotation.py score           # reads answers.txt, reports accuracy + kappa

Items are drawn from the training split so the official test set stays untouched.
The annotator sees only the question and the evidence, never the conclusion --
the same information the model gets at evaluation time.
"""

import argparse
import json
import random
import re
from pathlib import Path

LABELS = ("yes", "no", "maybe")

INSTRUCTIONS = """# Annotation calibration set

Label each item **from the text alone**. The question is the article's own title;
the evidence is its abstract with the conclusion removed.

## Decision rule

- `yes` / `no` -- the evidence points in a direction, **even when hedged**.
  Academic softening is normal scientific writing, not indecision: *may*,
  *suggests*, *probably*, *could be useful*, *further study is required* still
  count as a directional answer if a direction is named.
- `maybe` -- reserved for the absence of a direction: findings that contradict
  each other across subgroups or outcomes, or evidence that never addresses the
  question in the title.

The single most common calibration error is over-using `maybe`. If you can say
which way the authors are leaning, do not label `maybe`.

Two rules that matter more than they look:

1. Judge what the evidence states, not what is medically true. If you believe the
   authors are wrong, label what the text supports anyway. Otherwise the labels
   stop being reproducible.
2. Decide before scrolling on. Do not revise earlier answers after seeing later
   items -- that leaks information across examples and inflates agreement.

Record answers in `annotation/answers.txt`, one per line, as `<id> <label>`.

---

"""


def load_records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().split("\n") if line]


def cohens_kappa(gold: list[str], pred: list[str]) -> float:
    n = len(gold)
    observed = sum(g == p for g, p in zip(gold, pred)) / n
    expected = sum(
        (gold.count(label) / n) * (pred.count(label) / n) for label in LABELS
    )
    return (observed - expected) / (1 - expected) if expected < 1 else 1.0


def cmd_make(args: argparse.Namespace):
    records = load_records(args.data)
    if args.exclude:
        # A later round must not reuse items whose gold labels are already known.
        seen = {k["pubid"] for k in load_records(args.exclude)}
        records = [r for r in records if r["pubid"] not in seen]
        print(f"excluded {len(seen)} previously annotated items, {len(records)} remain")
    sample = random.Random(args.seed).sample(records, args.n)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    lines = [INSTRUCTIONS]
    for index, record in enumerate(sample, start=1):
        lines.append(f"## {index}\n")
        lines.append(f"**Question:** {record['question']}\n")
        lines.append(f"{record['evidence']}\n")
        lines.append("---\n")
    (out_dir / "task.md").write_text("\n".join(lines))

    template = ["# one line per item: <id> <yes|no|maybe>\n"]
    template += [f"{i} " for i in range(1, args.n + 1)]
    (out_dir / "answers.txt").write_text("\n".join(template) + "\n")

    key = [{"id": i, "pubid": r["pubid"], "label": r["label"]}
           for i, r in enumerate(sample, start=1)]
    (out_dir / "key.jsonl").write_text(
        "\n".join(json.dumps(k) for k in key) + "\n"
    )

    # Deliberately not printing the label distribution: knowing the class balance
    # lets an annotator back into answers and inflates measured agreement.
    print(f"wrote {out_dir/'task.md'} ({args.n} items)")
    print(f"wrote {out_dir/'answers.txt'} (fill this in)")
    print(f"wrote {out_dir/'key.jsonl'} -- do not open until you are done")


def cmd_score(args: argparse.Namespace):
    key = {k["id"]: k["label"] for k in load_records(args.out_dir / "key.jsonl")}

    answers = {}
    for line in (args.out_dir / "answers.txt").read_text().split("\n"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = re.match(r"^(\d+)\s+(yes|no|maybe)$", line, re.IGNORECASE)
        if not match:
            raise SystemExit(f"cannot parse line: {line!r} (expected '<id> <yes|no|maybe>')")
        answers[int(match.group(1))] = match.group(2).lower()

    missing = sorted(set(key) - set(answers))
    if missing:
        raise SystemExit(f"unlabelled items: {missing}")

    ids = sorted(key)
    gold = [key[i] for i in ids]
    pred = [answers[i] for i in ids]

    accuracy = sum(g == p for g, p in zip(gold, pred)) / len(ids)
    kappa = cohens_kappa(gold, pred)

    print(f"n         {len(ids)}")
    print(f"accuracy  {accuracy:.3f}")
    print(f"kappa     {kappa:.3f}")
    print("\nper class (gold -> your recall):")
    for label in LABELS:
        total = gold.count(label)
        hit = sum(g == label and p == label for g, p in zip(gold, pred))
        print(f"  {label:6s} {hit:3d}/{total:<3d}" + ("  --" if not total else ""))

    print("\nconfusion (rows = gold, cols = yours):")
    header = "        " + "".join(f"{l:>7s}" for l in LABELS)
    print(header)
    for g_label in LABELS:
        row = "".join(
            f"{sum(g == g_label and p == p_label for g, p in zip(gold, pred)):>7d}"
            for p_label in LABELS
        )
        print(f"  {g_label:6s}{row}")

    disagreements = [i for i in ids if key[i] != answers[i]]
    print(f"\ndisagreed on {len(disagreements)} items: {disagreements}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("annotation"))
    sub = parser.add_subparsers(dest="cmd", required=True)

    make = sub.add_parser("make")
    make.add_argument("--data", type=Path, default=Path("data/train.jsonl"))
    make.add_argument("-n", type=int, default=100)
    make.add_argument("--seed", type=int, default=7)
    make.add_argument("--exclude", type=Path, help="key.jsonl from an earlier round")
    make.set_defaults(func=cmd_make)

    score = sub.add_parser("score")
    score.set_defaults(func=cmd_score)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
