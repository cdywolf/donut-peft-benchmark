# donut-peft-benchmark
Benchmarking PEFT methods (LoRA, QLoRA, MTLoRA, PTQ) on Donut for OCR-free document understanding

# Donut PEFT Benchmark

A comparative study of parameter-efficient fine-tuning (PEFT) methods applied to
[Donut](https://github.com/clovaai/donut), an OCR-free document understanding
transformer.

**16 configurations benchmarked** across full fine-tuning, LoRA, QLoRA,
post-training quantization and MTLoRA — measured on character error rate,
model size, trainable parameter ratio and inference latency.

Engineering thesis project (ENSA Khouribga, 2024), carried out in the R&D team
at Medtech Group.

---

## The problem

Extracting structured data from bank checks and receipts normally requires an
OCR engine plus a downstream parser. Donut removes the OCR step entirely: the
image goes in, structured text comes out.

The catch is cost. Full fine-tuning of Donut updates 100% of the weights and
produces an 809 MB checkpoint per task. In a production setting with several
document types, that does not scale.

**Question this repo answers:** how much of Donut's fine-tuning performance can
you keep while training a fraction of the parameters?

---

## Headline result

LoRA (rank 8, fp16) matches full fine-tuning quality while training **0.57% of
the parameters** and shipping a model **4× smaller**.

| | Full fine-tuning (fp32) | LoRA r=8 (fp16) |
|---|---|---|
| Character Error Rate | 0.02 | **0.02** |
| Recognition rate | 83.13% | 76.51% |
| Trainable parameters | 100% | **0.57%** |
| Model size | 809.22 MB | **203.89 MB** |
| Inference time / doc | 0.33 s | 0.49 s |

Baseline Donut, before any fine-tuning, sits at **CER 0.25** with 181 broken
outputs — so fine-tuning takes the error rate down by roughly an order of
magnitude, and LoRA gets there for 1/175th of the trainable parameters.

---

## Datasets

All three are public. **No proprietary or customer data is used in this repo.**

| Dataset | Content | Train / Val / Test |
|---|---|---|
| [Kaggle handwriting-recognition](https://www.kaggle.com/datasets/landlord/handwriting-recognition) | Handwritten name images | 6,000 / 600 / 600 |
| [shivi/cheques_sample_data](https://huggingface.co/datasets/shivi/cheques_sample_data) | Bank check images + ground truth | 2,800 / 800 / 400 |
| ICDAR-2019-SROIE | Scanned receipts, structured fields | 626 / — / 360 |

SROIE annotations cover company, date, address and total.

---

## Metrics

- **CER** — Levenshtein distance normalised by the length of the longer string
  (prediction vs reference, lowercased).
- **Recognition rate** — share of characters matching at the same index.
  Note this is a strict positional metric: a single inserted character shifts
  everything after it and tanks the score. CER is the more meaningful of the two;
  recognition rate is reported for continuity with the original study.
- **Model size** (MB), **trainable parameter ratio** (%), **mean inference time** (s).

---

## Results — single-task

### Bank checks / handwritten (shivi + Kaggle)

| Configuration | CER | Rec. rate | Size (MB) | Params trained | Inference (s) |
|---|---|---|---|---|---|
| Full fine-tuning fp32 | 0.02 | **83.13%** | 809.22 | 100% | 0.33 |
| Full fine-tuning fp16 | **0.01** | 75.47% | 405.50 | 100% | 0.33 |
| LoRA r=8 fp16 | 0.02 | 76.51% | **203.89** | **0.57%** | 0.49 |
| LoRA r=8 fp32 | 0.02 | 72.17% | 407.37 | 0.57% | 0.49 |
| Combined model fp32 | 0.10 | 74.90% | 809.26 | 100% | 0.54 |
| QLoRA 4-bit | 0.22 | 63.23% | 287.70 | 0.57% | 0.72 |
| Full FT + 4-bit PTQ | 1.00 | 0.00% | 328.77 | 100% | **17.34** |
| LoRA + 8-bit PTQ | 1.00 | 0.00% | 269.91 | 0.57% | 6.43 |

### Receipts (SROIE)

| Configuration | CER | Rec. rate | Size (MB) | Params trained | Inference (s) |
|---|---|---|---|---|---|
| Full fine-tuning fp32 | **0.14** | 69.77% | 809.21 | 100% | 0.51 |
| Full fine-tuning fp16 | 0.18 | **74.12%** | 405.49 | 100% | 0.70 |
| Full fine-tuning bf16 | 0.19 | 70.12% | 405.49 | 100% | 1.50 |
| LoRA fp32 | 0.23 | 64.48% | 642.42 | 0.28% | 1.27 |
| LoRA bf16 | 0.31 | 49.77% | 642.42 | 0.28% | 0.67 |
| QLoRA int4 | 0.32 | 53.23% | 207.71 | 0.29% | 3.23 |
| LoRA 4-bit | 1.00 | 0.00% | 642.42 | 0.28% | 0.86 |

SROIE is markedly harder than the check dataset — smaller training set (626
examples), noisier scans, and structured multi-field extraction rather than
single-line transcription.

---

## Results — multi-task

Four controlled experiments, one variable at a time.

**1. Multi-task vs single-task.** Equivalent quality (CER 0.01 both), but the
multi-task model is **2× slower at inference** (2.14 s vs 1.20 s) and consumes
more GPU during training. On these two tasks, multi-task buys nothing.

**2. LoRA vs full fine-tuning, multi-task.** CER 0.017 vs 0.014 — effectively
equivalent. LoRA uses **half the training GPU memory** but takes noticeably
longer to converge. Adapter layers add 0.30 s at inference when kept separate;
merging them back into the base weights removes the penalty entirely.

**3. Encoder-only adaptation.** Freezing the decoder and training only the
encoder **fails to converge** — best CER reached was 0.31. The decoder is not
optional for this task.

**4. MTLoRA (rank 16).** With the same frozen decoder, MTLoRA is the **only
encoder-side adaptation that converges**, reaching **CER 0.04** where plain
encoder-only training plateaus at 0.31.

That last result is the one worth taking away: MTLoRA's split between
task-agnostic (TA-LoRA) and task-specific (TS-LoRA) modules is what makes
encoder-side multi-task adaptation viable at all here.

---

## What did not work

Reported because negative results are the useful part of a benchmark.

- **Post-training quantization destroys this model.** Every PTQ variant
  collapsed to CER 1.00 — complete failure, not degradation. Worse, 4-bit PTQ
  made inference **41× slower** (17.34 s vs 0.42 s baseline), because the
  dequantization path had no hardware acceleration in this setup. Compact and
  useless.
- **QLoRA underperformed LoRA** on both datasets (CER 0.22 vs 0.02 on checks).
  The memory savings did not justify the quality loss at this model scale.
- **Multi-task was a net loss here.** Same accuracy, double the latency.
  Worth revisiting with more than two tasks, where shared-backbone economics change.

---

## Quick start

```bash
git clone https://github.com/cdywolf/donut-peft-benchmark
cd donut-peft-benchmark
pip install -r requirements.txt

python src/inference.py --image data/samples/check_01.png
```

```python
from transformers import DonutProcessor, VisionEncoderDecoderModel

processor = DonutProcessor.from_pretrained("naver-clova-ix/donut-base")
model = VisionEncoderDecoderModel.from_pretrained("naver-clova-ix/donut-base", config=config)
```

---

## Repository structure

| Path | Description |
|---|---|
| `notebooks/01_full_finetuning_handwritten.ipynb` | Full fine-tuning, handwritten dataset |
| `notebooks/02_full_finetuning_numeric.ipynb` | Full fine-tuning, numeric/check dataset |
| `notebooks/03_lora_sroie.ipynb` | LoRA on SROIE |
| `notebooks/04_multitask_lora.ipynb` | Multi-task Donut + LoRA |
| `notebooks/05_quantization.ipynb` | QLoRA and post-training quantization |
| `notebooks/06_mtlora.ipynb` | MTLoRA adaptation |
| `src/preprocess.py` | JSONL metadata extraction, `DonutDataset` |
| `src/train.py` | PyTorch Lightning training module |
| `src/inference.py` | Single-document inference |
| `src/metrics.py` | Levenshtein, CER, recognition rate |
| `results/metrics.json` | All 16 configurations, raw |

Live notebooks on Kaggle (with outputs):
[handwritten](https://www.kaggle.com/code/cdythewolf/full-finetuning-of-donut-on-handwritten-data) ·
[numeric](https://www.kaggle.com/code/cdythewolf/full-finetuning-of-donut-on-numeric-data) ·
[LoRA SROIE](https://www.kaggle.com/code/cdythewolf/lora-on-sroie) ·
[multi-task](https://www.kaggle.com/code/cdythewolf/adapting-donujt-for-multitask-and-applying-lora) ·
[quantization](https://www.kaggle.com/code/cdythewolf/quantization-training-of-donut) ·
[MTLoRA](https://www.kaggle.com/code/cdythewolf/preparing-donut-for-mtlora-application)

---

## Stack

PyTorch · PyTorch Lightning · HuggingFace Transformers & PEFT · `naver-clova-ix/donut-base` ·
Weights & Biases · Kaggle GPU

---

## Limitations

- Recognition rate is a strict positional metric and penalises insertions
  disproportionately; CER should be preferred when comparing configurations.
- Only two tasks were benchmarked in the multi-task setting. MTLoRA's advantages
  are expected to widen with more tasks, which this study does not verify.
- Single training run per configuration — no seed variance reported.
- SROIE results are limited by a small training set (626 examples).
- PTQ latency figures reflect this specific hardware setup and would differ on
  hardware with native low-precision kernels.

---

## Credits

Built on [Donut](https://github.com/clovaai/donut) (Kim et al., NAVER Clova AI),
[LoRA](https://arxiv.org/abs/2106.09685) (Hu et al.),
[QLoRA](https://arxiv.org/abs/2305.14314) (Dettmers et al.) and
[MTLoRA](https://arxiv.org/abs/2403.20320) (Agiza, Neseem & Reda).
See each project for its original license.
