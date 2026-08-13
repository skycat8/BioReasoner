# BioReasoner

QLoRA adaptation of Qwen2.5-7B-Instruct on PubMedQA, single RTX 3090.

Every number below has a paired significance test behind it, and the two things
that broke in the first run are written down rather than averaged away.

## Results

Official 500-item test split.

| run | acc | macro-F1 | F1 yes | F1 no | F1 maybe | invalid | gen chars |
|---|---|---|---|---|---|---|---|
| base | 0.518 | 0.473 | 0.697 | 0.508 | 0.215 | 0.000 | 1080 |
| v1 QLoRA | **0.740** | 0.520 | 0.813 | 0.746 | 0.000 | 0.000 | 260 |
| v1.1 + oversampling | 0.732 | **0.572** | 0.821 | 0.742 | 0.152 | 0.000 | 293 |

| comparison | Δ accuracy | Δ macro-F1 | McNemar p |
|---|---|---|---|
| base → v1 | +0.222 [+0.172, +0.274] | +0.046 [+0.002, +0.092] | < 0.0001 |
| base → v1.1 | +0.214 [+0.164, +0.266] | +0.098 [+0.046, +0.154] | < 0.0001 |
| v1 → v1.1 | −0.008 [−0.038, +0.022] | +0.052 [+0.011, +0.095] | 0.70 |

95% bootstrap intervals over items, 10k resamples, one resample scoring both runs
so the pairing survives. The PubMedQA paper puts a single human at 0.780 accuracy
and 0.722 macro-F1.

## What v1 actually learned

+22 accuracy points, and two failures hidden underneath.

**It stopped predicting `maybe`** — 5 of 500 against 55 in gold, per-class F1
exactly zero. The base model did the reverse, answering `maybe` 224 times. Most
of the gain is the label prior and the output format, not evidence weighing.

**It stopped reasoning** — generations fell from 1080 characters to 260, because
the training target is PubMedQA's `long_answer` (the CONCLUSIONS section, mean
268 characters). The model matched the target length almost exactly.

v1.1 repeats `maybe` examples 3× (49 → 147). Macro-F1 rises with an interval
excluding zero while the accuracy interval contains zero — the class came back
for free. Still below the base model's 0.215 on that class. The reasoning
collapse is unfixed.

## Setup

RTX 3090 24 GB, driver 550.163, CUDA 12.4, Python 3.10.

```bash
bash setup/train_env.sh    # unsloth, trl, peft, torch cu128
bash setup/eval_env.sh     # vllm 0.11, torch 2.8 cu128
```

Separate venvs: Unsloth and vLLM want incompatible torch builds, and each wants
the whole GPU, so they run in sequence. Torch must be `cu128` — the default PyPI
wheel is `cu130` and driver 550 will not load it. vLLM is pinned at 0.11.0
because newer builds link `libcudart.so.13`.

QLoRA r=16 on attention and MLP projections, NF4 base, bf16, seq 4096. Peak VRAM
9.2 GB, training 11–15 min.

## Running

```bash
python prepare_data.py                       # PubMedQA splits
python fetch_metadata.py                     # iCite + NCBI metadata
./run_pipeline.sh v1
./run_pipeline.sh v1.1 --oversample-maybe 3
python summarise.py
```

Anything after the run name goes to `train.py`. `eval.py` runs at temperature 0
and scores unparseable output against a sentinel, so refusing to answer cannot
help. `compare.py` does the paired tests.

## Limitations

- One seed per configuration; seed variance is unmeasured.
- 500 test items — anything under ~5 points is unresolvable unpaired.
- `maybe` is the weak class for every model tried.
- v1.1 is a better-calibrated classifier, not a better reasoner.

## Next

**In progress.** `distil.py` swaps the conclusion-shaped target for reasoning
traces (STaR: sample from a 14B teacher blind to the answer, keep traces that
reach the gold label, rationalise only the leftovers). 340 of 450 earned blind,
110 rationalised, median 1306 characters. No model trained on them yet.

**Not started.**

1. **PubMed tool** — retrieve the evidence instead of being handed it.
2. **UniProt and ChEMBL tools** — answer across sources, not from one abstract.
3. **Agent** — a small drug-discovery workflow it plans and runs itself.

Queued behind those: an immunology eval set from question-titled abstracts, and
weighting examples by the publication metadata already collected.
