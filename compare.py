"""Compare two eval runs over the same test items.

Same items both times, so the comparison is paired: McNemar looks only at the
items the two runs disagree on, which picks up smaller differences than holding
two independent confidence intervals next to each other.
"""

import argparse
import json
import random
from math import comb
from pathlib import Path

from metrics import macro_f1


def load(path):
    data = json.loads(path.read_text())
    graded = {p["pubid"]: (p["gold"], p["pred"] or "<invalid>") for p in data["predictions"]}
    return data["summary"], graded


def mcnemar_exact(b, c):
    """Two-sided exact p-value for discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(0, min(b, c) + 1))
    return min(1.0, 2 * tail / 2**n)


def bootstrap_ci(pubids, base, other, statistic, iterations=10000, seed=17):
    """Percentile CI for other-minus-base, resampling items with replacement.

    The same resample scores both runs, which keeps the pairing intact and gives a
    tighter interval than bootstrapping each run on its own.
    """
    rng = random.Random(seed)
    n = len(pubids)
    diffs = []
    for _ in range(iterations):
        sample = [pubids[rng.randrange(n)] for _ in range(n)]
        diffs.append(statistic(sample, other) - statistic(sample, base))
    diffs.sort()
    return diffs[int(0.025 * iterations)], diffs[int(0.975 * iterations)]


def accuracy_of(pubids, graded):
    return sum(graded[p][0] == graded[p][1] for p in pubids) / len(pubids)


def macro_f1_of(pubids, graded):
    gold = [graded[p][0] for p in pubids]
    pred = [graded[p][1] for p in pubids]
    return macro_f1(gold, pred)[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--other", type=Path, required=True)
    args = parser.parse_args()

    base_summary, base_graded = load(args.base)
    other_summary, other_graded = load(args.other)

    pubids = sorted(set(base_graded) & set(other_graded))
    if len(pubids) != len(base_graded) or len(pubids) != len(other_graded):
        raise SystemExit("the two runs cover different items; cannot pair them")

    right = lambda graded, p: graded[p][0] == graded[p][1]
    b = sum(right(base_graded, p) and not right(other_graded, p) for p in pubids)
    c = sum(right(other_graded, p) and not right(base_graded, p) for p in pubids)
    p_value = mcnemar_exact(b, c)

    acc_delta = accuracy_of(pubids, other_graded) - accuracy_of(pubids, base_graded)
    acc_low, acc_high = bootstrap_ci(pubids, base_graded, other_graded, accuracy_of)
    f1_delta = macro_f1_of(pubids, other_graded) - macro_f1_of(pubids, base_graded)
    f1_low, f1_high = bootstrap_ci(pubids, base_graded, other_graded, macro_f1_of)

    name = lambda s: s.get("lora") or s["model"]
    print(f"{'':22s} {'acc':>7s} {'macroF1':>8s} {'invalid':>8s}")
    for summary in (base_summary, other_summary):
        print(
            f"{name(summary)[:22]:22s} {summary['accuracy']:7.3f} "
            f"{summary['macro_f1']:8.3f} {summary['invalid_rate']:8.3f}"
        )
    print()
    print(f"n                 {len(pubids)}")
    print(f"only base right   {b}")
    print(f"only other right  {c}")
    print(f"accuracy delta    {acc_delta:+.3f}  95% CI [{acc_low:+.3f}, {acc_high:+.3f}]")
    print(f"macro-F1 delta    {f1_delta:+.3f}  95% CI [{f1_low:+.3f}, {f1_high:+.3f}]")
    print(f"McNemar exact p   {p_value:.4f}  (accuracy only)")
    print("significant at 0.05" if p_value < 0.05 else "not significant at 0.05")


if __name__ == "__main__":
    main()
