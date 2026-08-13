"""Generate chain-of-thought targets for the training set.

PubMedQA ships a conclusion, not a derivation, so training on `long_answer`
teaches the model to emit two terse sentences and stop. This replaces that target
with an actual reasoning trace.

Follows STaR: sample traces without showing the answer and keep the ones that
land on the gold label; only for the leftovers do we reveal the label and ask for
a justification. Traces earned the first way are worth more than rationalised
ones, so the split is recorded per example and can be filtered later.

Output has the same schema as data/train.jsonl with `long_answer` swapped for the
trace, so train.py consumes it with no changes:

    python distil.py --out data/train_cot.jsonl
    ./run_pipeline.sh v1.2 --train data/train_cot.jsonl
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from vllm import LLM, SamplingParams

from prompts import SYSTEM_PROMPT, USER_TEMPLATE, parse_answer

RATIONALISE_SUFFIX = """

### Hint
The correct verdict is: {label}

Explain the reasoning that leads to it. Do not mention that you were told the
answer; write as if you had worked it out from the evidence."""


def build_prompt(record, label=None):
    user = USER_TEMPLATE.format(question=record["question"], evidence=record["evidence"])
    if label:
        user += RATIONALISE_SUFFIX.format(label=label)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def extract_reasoning(text):
    """Pull the body out of a '### Reasoning ... ### Final answer ...' response."""
    body = text.split("### Reasoning", 1)[-1]
    body = body.split("### Final answer", 1)[0]
    return body.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", default="Qwen/Qwen2.5-14B-Instruct-AWQ")
    parser.add_argument("--data", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("data/train_cot.jsonl"))
    parser.add_argument("--attempts", type=int, default=4,
                        help="samples drawn per example before falling back to a hint")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max-new-tokens", type=int, default=640)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--min-chars", type=int, default=200,
                        help="drop traces too short to be a derivation")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    records = [json.loads(line) for line in args.data.read_text().split("\n") if line]

    llm = LLM(
        model=args.teacher,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        seed=args.seed,
    )

    # Round 1: no hint. Draw several samples at temperature and accept the first
    # one that both reaches the gold label and is long enough to be a derivation.
    sampling = SamplingParams(
        n=args.attempts,
        temperature=args.temperature,
        max_tokens=args.max_new_tokens,
        seed=args.seed,
    )
    outputs = llm.chat([build_prompt(r) for r in records], sampling)

    traces = {}
    for record, output in zip(records, outputs):
        for candidate in output.outputs:
            reasoning = extract_reasoning(candidate.text)
            if parse_answer(candidate.text) == record["label"] and len(reasoning) >= args.min_chars:
                traces[record["pubid"]] = (reasoning, "sampled")
                break

    # Round 2: whatever is left gets the answer handed to it.
    leftover = [r for r in records if r["pubid"] not in traces]
    if leftover:
        greedy = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)
        outputs = llm.chat([build_prompt(r, r["label"]) for r in leftover], greedy)
        for record, output in zip(leftover, outputs):
            reasoning = extract_reasoning(output.outputs[0].text)
            if len(reasoning) >= args.min_chars:
                traces[record["pubid"]] = (reasoning, "rationalised")

    kept = []
    for record in records:
        if record["pubid"] not in traces:
            continue
        reasoning, origin = traces[record["pubid"]]
        kept.append({**record, "long_answer": reasoning, "trace_origin": origin})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r) + "\n" for r in kept))

    origins = Counter(r["trace_origin"] for r in kept)
    lengths = sorted(len(r["long_answer"]) for r in kept)
    print(f"kept {len(kept)}/{len(records)} examples -> {args.out}")
    print(f"  sampled {origins['sampled']}, rationalised {origins['rationalised']}, "
          f"dropped {len(records) - len(kept)}")
    print(f"  trace length: median {lengths[len(lengths) // 2]} chars "
          f"(was {sum(len(r['long_answer']) for r in records) // len(records)} for conclusions)")
    print("  label mix:", dict(Counter(r["label"] for r in kept)))


if __name__ == "__main__":
    main()
