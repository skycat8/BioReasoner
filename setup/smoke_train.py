"""
Smoke test: 20-step QLoRA run on Qwen2.5-7B-Instruct.

Purpose is NOT to learn anything - it is to prove that the box can hold
a 7B QLoRA run at seq_len 2048 without OOM, and that the
unsloth/trl/peft version triple actually works together.

Run:  python setup/smoke_train.py
Expect: peak VRAM well under 24GB, loss decreasing from noise, no crash.
"""

# unsloth must be imported before transformers/trl to apply its patches
from unsloth import FastLanguageModel, is_bfloat16_supported

import torch
from datasets import Dataset
from trl import SFTTrainer, SFTConfig

MAX_SEQ_LEN = 2048
MODEL = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL,
    max_seq_length=MAX_SEQ_LEN,
    dtype=None,          # auto: bf16 on Ampere
    load_in_4bit=True,
)

model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    lora_alpha=32,
    lora_dropout=0.0,
    bias="none",
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    use_gradient_checkpointing="unsloth",
    random_state=3407,
)

# Synthetic data shaped like the real target format, padded out to a
# realistic length so the VRAM number is meaningful.
filler = "The abstract reports a randomized controlled trial. " * 60
sample = (
    "### Question\nDoes aspirin reduce colorectal cancer risk?\n\n"
    f"### Evidence\n{filler}\n\n"
    "### Reasoning\nThe trial reports a relative risk below 1 with a "
    "confidence interval excluding unity, so the effect is significant.\n\n"
    "### Final answer\nyes"
)
dataset = Dataset.from_dict({"text": [sample] * 64})

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    args=SFTConfig(
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LEN,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        warmup_steps=2,
        max_steps=20,
        learning_rate=2e-4,
        logging_steps=1,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="linear",
        seed=3407,
        bf16=is_bfloat16_supported(),
        fp16=not is_bfloat16_supported(),
        output_dir="outputs/smoke",
        report_to="none",
    ),
)

start_reserved = torch.cuda.max_memory_reserved() / 1024**3
trainer.train()
peak = torch.cuda.max_memory_reserved() / 1024**3
total = torch.cuda.get_device_properties(0).total_memory / 1024**3

print(f"\nafter model load : {start_reserved:.2f} GB")
print(f"peak reserved    : {peak:.2f} GB / {total:.2f} GB "
      f"({100 * peak / total:.1f}%)")
print("\nSmoke test passed.")
