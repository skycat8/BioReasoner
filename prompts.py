"""Shared prompt construction and answer parsing for PubMedQA."""

import re

LABELS = ("yes", "no", "maybe")

SYSTEM_PROMPT = (
    "You are a biomedical research assistant. You are given a research question "
    "and evidence extracted from a PubMed abstract. Reason over the evidence, then "
    "commit to a verdict."
)

USER_TEMPLATE = """### Question
{question}

### Evidence
{evidence}

### Instructions
Think step by step about what the evidence does and does not establish, then state
your verdict. Respond in exactly this format:

### Reasoning
<your step-by-step reasoning>

### Final answer
<yes, no, or maybe>"""

ANSWER_RE = re.compile(
    r"###\s*Final answer\s*:?\s*\**\s*(yes|no|maybe)\b", re.IGNORECASE
)
FALLBACK_RE = re.compile(r"\b(yes|no|maybe)\b", re.IGNORECASE)


def format_evidence(contexts, labels=None):
    """Join abstract sections into a labelled evidence block."""
    if labels and len(labels) == len(contexts):
        return "\n\n".join(f"{lab.title()}: {ctx}" for lab, ctx in zip(labels, contexts))
    return "\n\n".join(contexts)


def build_messages(question, evidence):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(question=question, evidence=evidence)},
    ]


def parse_answer(text):
    """Extract the verdict. Returns None when the model never commits to a label.

    None is reported separately as an invalid-format rate rather than silently
    scored as wrong, since format adherence is itself a signal worth tracking.
    """
    match = ANSWER_RE.search(text)
    if match:
        return match.group(1).lower()
    # Model ignored the template: fall back to the last bare label it uttered.
    candidates = FALLBACK_RE.findall(text)
    if candidates:
        return candidates[-1].lower()
    return None
