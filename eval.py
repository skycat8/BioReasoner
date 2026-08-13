"""Score a model on PubMedQA with vLLM: accuracy, macro-F1, and how often it
failed to commit to a verdict at all."""

import argparse
import json
from pathlib import Path

from vllm import LLM, SamplingParams

from metrics import macro_f1
from prompts import build_messages, parse_answer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", type=Path, default=Path("data/test.jsonl"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lora", type=Path, help="path to a LoRA adapter directory")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--quantization", choices=["bitsandbytes", "awq", "gptq"])
    parser.add_argument("--limit", type=int, help="evaluate only the first N examples")
    args = parser.parse_args()

    # Not splitlines(): abstracts contain \x85 and \u2028, which it splits on but
    # json.dumps leaves unescaped.
    records = [json.loads(line) for line in args.data.read_text().split("\n") if line]
    if args.limit:
        records = records[: args.limit]

    llm = LLM(
        model=args.model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        quantization=args.quantization,
        enable_lora=bool(args.lora),
        max_lora_rank=64,
    )
    sampling = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)

    lora_request = None
    if args.lora:
        from vllm.lora.request import LoRARequest

        lora_request = LoRARequest("adapter", 1, str(args.lora))

    conversations = [build_messages(r["question"], r["evidence"]) for r in records]
    outputs = llm.chat(conversations, sampling, lora_request=lora_request)

    predictions = []
    for record, output in zip(records, outputs):
        text = output.outputs[0].text
        predictions.append(
            {
                "pubid": record["pubid"],
                "gold": record["label"],
                "pred": parse_answer(text),
                "generation": text,
            }
        )

    gold = [p["gold"] for p in predictions]
    # Sentinel matches no gold label, so unparseable output costs accuracy instead
    # of quietly vanishing from the denominator.
    pred = [p["pred"] or "<invalid>" for p in predictions]

    accuracy = sum(g == p for g, p in zip(gold, pred)) / len(gold)
    f1, per_class = macro_f1(gold, pred)
    invalid_rate = sum(p == "<invalid>" for p in pred) / len(pred)

    summary = {
        "model": args.model,
        "lora": str(args.lora) if args.lora else None,
        "n": len(records),
        "accuracy": round(accuracy, 4),
        "macro_f1": round(f1, 4),
        "invalid_rate": round(invalid_rate, 4),
        "per_class_f1": {k: round(v, 4) for k, v in per_class.items()},
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "predictions": predictions}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
