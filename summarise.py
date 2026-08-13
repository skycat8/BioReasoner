"""Print a markdown table of every scored run in results/.

Per-class F1 and mean generation length are here because accuracy alone hid the
two things that actually went wrong in v1: the model quietly stopped predicting
`maybe`, and its answers collapsed to a quarter of their original length.
"""

import argparse
import json
from pathlib import Path

from prompts import LABELS

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--skip", default="smoke", help="ignore runs whose name contains this")
    args = parser.parse_args()

    paths = [p for p in args.results.glob("*.json") if args.skip not in p.stem]
    rows = []
    for path in sorted(paths, key=lambda p: p.stat().st_mtime):
        data = json.loads(path.read_text())
        summary = data.get("summary")
        if not summary:
            continue
        lengths = [len(p["generation"]) for p in data["predictions"]]
        rows.append((path.stem, summary, sum(lengths) // len(lengths)))

    header = ["run", "acc", "macro-F1"] + [f"F1 {label}" for label in LABELS] + ["invalid", "gen chars"]
    print("| " + " | ".join(header) + " |")
    print("|" + "|".join(["---"] * len(header)) + "|")
    for name, summary, gen_chars in rows:
        cells = [
            name,
            f"{summary['accuracy']:.3f}",
            f"{summary['macro_f1']:.3f}",
            *(f"{summary['per_class_f1'].get(label, 0.0):.3f}" for label in LABELS),
            f"{summary['invalid_rate']:.3f}",
            str(gen_chars),
        ]
        print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
