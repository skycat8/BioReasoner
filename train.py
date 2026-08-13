"""LoRA fine-tuning on PubMedQA.

The target is the article's own CONCLUSIONS section plus the verdict. That
section never appears in the evidence the model reads, so it has to arrive at the
conclusion rather than copy it.
"""

# Unsloth patches transformers/TRL on import and must come first.
from unsloth import FastLanguageModel  # isort: skip

import argparse
import json
import time
from pathlib import Path

import torch
from datasets import Dataset
from trl import SFTConfig, SFTTrainer

from prompts import build_messages

TARGET_TEMPLATE = """### Reasoning
{reasoning}

### Final answer
{label}"""


def load_split(path, oversample_maybe=1):
    """Build prompt/completion pairs. `maybe` is 11% of the data, and without
    repeating those examples the model drops the class altogether."""
    records = [json.loads(line) for line in path.read_text().split("\n") if line]
    rows = []
    for record in records:
        prompt = build_messages(record["question"], record["evidence"])
        completion = TARGET_TEMPLATE.format(
            reasoning=record["long_answer"].strip(), label=record["label"]
        )
        row = {"prompt": prompt, "completion": [{"role": "assistant", "content": completion}]}
        copies = oversample_maybe if record["label"] == "maybe" else 1
        rows.extend([row] * copies)
    return Dataset.from_list(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--train", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--val", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("weights/lora-qwen7b"))
    parser.add_argument("--max-seq-length", type=int, default=4096)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--max-steps", type=int, default=-1, help="cap steps for smoke runs")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--oversample-maybe", type=int, default=1,
                        help="repeat each maybe-labelled training example N times")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq_length,
        load_in_4bit=True,
        dtype=None,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
    )

    config = SFTConfig(
        output_dir=str(args.out_dir),
        max_length=args.max_seq_length,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        optim="adamw_8bit",
        bf16=True,
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        seed=args.seed,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        args=config,
        train_dataset=load_split(args.train, args.oversample_maybe),
        eval_dataset=load_split(args.val),
    )

    torch.cuda.reset_peak_memory_stats()
    started = time.time()
    result = trainer.train()
    elapsed = time.time() - started

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.out_dir))
    tokenizer.save_pretrained(str(args.out_dir))

    (args.out_dir / "train_log.json").write_text(
        json.dumps(
            {
                "config": {k: str(v) for k, v in vars(args).items()},
                "train_runtime_sec": round(elapsed, 1),
                "train_loss": result.training_loss,
                "peak_vram_gb": round(torch.cuda.max_memory_reserved() / 1024**3, 2),
                "log_history": trainer.state.log_history,
            },
            indent=2,
        )
    )
    print(f"saved adapter to {args.out_dir}")
    print(f"peak VRAM {torch.cuda.max_memory_reserved() / 1024**3:.2f} GB, {elapsed / 60:.1f} min")


if __name__ == "__main__":
    main()
