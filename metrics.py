"""Scoring shared by eval.py and compare.py.

Both need macro-F1 and they must agree to the last digit, so it lives in one
place rather than being written out twice.
"""

from prompts import LABELS


def macro_f1(gold, pred):
    """Macro-F1 over yes/no/maybe. Returns the mean and the per-class breakdown.

    Averaged over LABELS rather than over classes present in `pred`: a model that
    stops predicting `maybe` should be charged a zero for it, not quietly scored
    on the two classes it still uses.
    """
    per_class = {}
    for label in LABELS:
        tp = sum(g == label and p == label for g, p in zip(gold, pred))
        fp = sum(g != label and p == label for g, p in zip(gold, pred))
        fn = sum(g == label and p != label for g, p in zip(gold, pred))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        per_class[label] = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
    return sum(per_class.values()) / len(LABELS), per_class
