# Submission for Fine-Tuning Large Language Models

- **Student** Sajjad Ranjbar Yazdi · 405522012
- **Course** Neural Networks, Shahid Beheshti University, Fall 2026
- **Instructor** Dr. Kheradpisheh

1. [fine-tuning.ipynb](fine-tuning.ipynb) is the executed notebook. It
   displays the fixed evaluation bank, runtime checks, and measured CPU
   comparisons. Execution flags start fresh runs with access to the repo.
2. [report.pdf](report.pdf) answers the written questions in the previous
   assignment's LaTeX layout. It includes the data inspection, experiment
   design, measured results, and conclusions supported by the evidence.

The editable report is in [report.tex](report.tex) and [sections](sections/).
[Results](results/) contains the benchmark JSON and CSV, the LoRA pipeline
smoke record, and two private Kaggle runtime checks. [Figures](figures/) has
the throughput plot in PDF and PNG. [manifest.json](manifest.json) records
the SHA-256 digest of each submission file.

The required full Qwen3-0.6B comparison, real LoRA adapter, and human ratings
are pending. The Cloud proxy blocked downloads redirected to
`us.aws.cdn.hf.co`. Kaggle accepted both the T4 and L4 requests and reported
no CUDA device inside either run. CPU figures are for the previous
Transformer. The smoke test used the real Qwen3 tokenizer with a small random
Qwen3 and fabricated fixture conversations, so its adapter and scores are
excluded from the assignment evidence.

## Run the exercises

From the repository root, use Python 3.12 and a PyTorch installation built for
the target device. The required Persian run uses a single NVIDIA GPU and
CUDA-enabled PyTorch. The commands below use the packages declared in
[requirements.txt](../requirements.txt).

```sh
python3 -m pip install -r requirements.txt
mkdir -p runs
CUDA_VISIBLE_DEVICES=0 HF_HUB_DISABLE_XET=1 \
  python3 src/persian_sft.py --device cuda --output runs/persian
python3 src/evaluate_responses.py runs/persian/comparison.json --output runs/persian/review
```

The model and `fa` data are pinned to Hugging Face revisions in the training
script. The command uses the Hub's standard HTTPS downloads via its download
host. A full run saves corpus and split statistics, chat-mask evidence,
the configuration and training history, validation and test losses, a
Safetensors adapter, and paired responses in JSON and CSV. The review script
writes randomized pairs and an answer key in separate files. Review the
pairs before opening the key. Enter 1–5 scores and reasons in the review
sheet, use `N/A` for English Persian fluency, and use `not assessed` where
correctness cannot be checked.

The GPU utilization exercise uses the
[previous Transformer repository](https://github.com/Neural-Network-SBU-fall-2026/transformers)
at commit `fc752399638af449a97de68fb38084a24b214e3d`. Use an existing checkout
of that revision. The benchmark checks the source and corpus digests.

```sh
CUDA_VISIBLE_DEVICES=0 python3 src/gpu_benchmark.py \
  --reference ../transformers --device cuda --output runs/gpu-benchmark
python3 src/gpu_benchmark.py \
  --reference ../transformers --device cpu --output runs/cpu-benchmark
python3 scripts/smoke_persian.py --output runs/pipeline-smoke
```

Use a new output directory for every run. The CPU benchmark records each
trial and verifies forward and gradient parity for the attention rewrite.
The fixture run can use `--tokenizer-files PATH` with the pinned Qwen3
tokenizer configuration, vocabulary and merge rules.

## Rebuild the hand-in

The build requires Matplotlib, pandas, nbformat, nbclient, ipykernel, and
PDFLaTeX. Place genuine benchmark or Persian run outputs in the corresponding
`submission/results/` directories. Keep the small fixture in its separate
smoke record. Complete the qualitative answers with the scored paired
responses before handing in the full experiment.

```sh
python3 scripts/build_submission.py --pdf
```
