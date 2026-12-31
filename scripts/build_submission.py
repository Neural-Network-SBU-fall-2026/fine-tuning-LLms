"""Render the submission notebook and LaTeX tables from the recorded runs."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
SUBMISSION = ROOT / "submission"
RESULTS = SUBMISSION / "results"
GENERATED = SUBMISSION / "generated"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def tex_escape(text):
    substitutions = {"&": r"\&", "%": r"\%", "_": r"\_", "#": r"\#", "$": r"\$"}
    return "".join(substitutions.get(character, character) for character in text)


def plot_benchmark(evidence, filename):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [entry for entry in evidence["variants"] if entry["status"] == "measured"]
    labels = [row["name"] for row in rows]
    medians = [row["median_tokens_per_second"] / 1000 for row in rows]
    ranges = [[r["tokens_per_second"] / 1000 for r in row["repeats"]] for row in rows]
    errors = [[middle - min(row) for middle, row in zip(medians, ranges)],
              [max(row) - middle for middle, row in zip(medians, ranges)]]
    fig, ax = plt.subplots(figsize=(8.0, 3.1), layout="constrained")
    title_blue, teal = "#16324F", "#007F82"
    ax.barh(labels, medians, color=[title_blue] + [teal] * (len(labels) - 1), height=0.55,
            xerr=errors, capsize=3, error_kw={"ecolor": title_blue, "elinewidth": 1})
    ax.invert_yaxis()
    ax.set_xlabel("Training throughput (thousand characters per second)")
    ax.set_title(f"{evidence['device'].upper()}  |  {evidence['repeats']} runs per variant", loc="left",
                 fontsize=12, color=title_blue)
    ax.xaxis.grid(alpha=0.22)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    (SUBMISSION / "figures").mkdir(exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(SUBMISSION / "figures" / f"{filename}.{extension}", dpi=160)
    plt.close(fig)


def benchmark_tex(evidence, filename):
    rows = []
    for entry in evidence["variants"]:
        if entry["status"] == "measured":
            rate = f"{entry['median_tokens_per_second']:,.0f}"
            relative = f"{entry['speedup']:.2f}"
            flop = f"{entry['estimated_tflops']:.3f}"
            mfu = f"{entry['t4_fp16_mfu_pct']:.2f}\\%" if entry["t4_fp16_mfu_pct"] is not None else "--"
        else:
            rate, relative, flop, mfu = "Unavailable", "--", "--", "--"
        rows.append(f"{tex_escape(entry['name'])} & {rate} & {relative} & {flop} & {mfu} " + r"\\")
    measured = evidence["variants"]
    ranked = sorted((r for r in measured if r["status"] == "measured"), key=lambda r: r["speedup"], reverse=True)
    fastest = ranked[0]
    name = tex_escape(fastest["name"])
    rate = fastest["median_tokens_per_second"]
    if fastest is measured[0]:
        interpretation = f"The eager FP32 baseline had the highest median at {rate:,.0f} characters/s."
    else:
        interpretation = (f"{name} reached {rate:,.0f} characters/s, the highest median and "
                          f"{fastest['speedup']:.2f} times the eager FP32 baseline.")
    base_range = [run["tokens_per_second"] for run in measured[0]["repeats"]]
    overlaps = []
    for entry in ranked:
        if entry is not measured[0]:
            trial_rates = [run["tokens_per_second"] for run in entry["repeats"]]
            overlaps.append(min(trial_rates) <= max(base_range) and max(trial_rates) >= min(base_range))
    if overlaps and all(overlaps):
        interpretation += (" All variant ranges overlap the baseline range, so the median ordering "
                           "is descriptive for this set of runs.")
    compile_run = next((entry for entry in measured if entry["name"] == "torch.compile" and
                        entry["status"] == "measured"), None)
    if compile_run:
        overhead = compile_run["repeats"][0]["warmup_seconds"]
        interpretation += (
            f" The compiled variant reached {compile_run['speedup']:.2f} times the baseline "
            f"after a first warmup of {overhead:.1f} seconds including compilation."
        )
    return "\n".join([
        f"Each measured row contains {evidence['repeats']} independent trials with "
        f"{evidence['warmup_steps']} warmup updates and {evidence['timed_steps']} timed updates.",
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Training throughput on the measured device}",
        r"\small\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r"Variant & Chars/s & Relative rate & Est. TFLOP/s & T4 MFU \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        r"\begin{figure}[H]",
        r"\centering",
        rf"\includegraphics[width=0.93\linewidth]{{{filename}.pdf}}",
        r"\caption{Median throughput and range across the repeated trials.}",
        r"\end{figure}",
        interpretation,
    ])


def render_report():
    persian_dir = RESULTS / "persian"
    smoke = read_json(RESULTS / "pipeline-smoke.json")
    probes = read_json(RESULTS / "kaggle-probes.json")
    persian_complete = (persian_dir / "heldout_metrics.json").is_file()
    gpu_complete = (RESULTS / "gpu-benchmark" / "benchmark.json").is_file()
    status = []
    if persian_complete:
        model_run = read_json(persian_dir / "environment.json")
        status.append(f"The Persian experiment ran on {tex_escape(model_run['device_name'])} "
                      f"with {model_run['train_cap']:,} as the training cap.")
    else:
        status.append(
            "\\textbf{Execution status.} The full Qwen3-0.6B run remains pending. The "
            "Hugging Face model weights and Parquet data redirected to a host blocked by "
            "the Cloud network policy. The two Kaggle runs returned CPU environments."
        )
    smoke_line = (
        f"A separate CPU smoke test used a randomly initialized one-layer Qwen3, the official tokenizer, "
        f"and constructed data. It completed {smoke['optimizer_steps']} optimizer update, verified "
        "that adapter weights changed, and reloaded the adapter for held-out scoring and paired generation."
    )
    status.append(smoke_line)
    write_text(GENERATED / "status.tex", "\n\n".join(status))

    if persian_complete:
        scores = read_json(persian_dir / "heldout_metrics.json")
        splits = read_json(persian_dir / "dataset.json")["splits"]
        settings = read_json(persian_dir / "environment.json")
        rows = []
        for split in ("validation", "test"):
            base, lora = scores["base"][split], scores["lora"][split]
            rows.append(
                f"{split.title()} & {base['assistant_tokens']:,} & {base['nll_per_assistant_token']:.4f} "
                f"& {lora['nll_per_assistant_token']:.4f} " + r"\\"
            )
        report = [
            f"The run trained {settings['trainable_parameters']:,} adapter weights using "
            f"{splits['train']['used_rows']:,} conversations in {settings['training_seconds']:.1f} seconds.",
            r"\begin{table}[H]\centering\caption{Held-out nats per assistant token}",
            r"\begin{tabular}{lrrr}\toprule Split & Tokens & Baseline & LoRA \\\midrule",
            *rows, r"\bottomrule\end{tabular}\end{table}",
            "Complete paired replies are saved with the submission. Any reviewer scores are "
            "reported separately from automatic format and answer checks.",
        ]
    else:
        report = [
            "The validation and test losses for the pretrained model and adapted model are pending. "
            "Persian instruction following, Persian fluency and English retention require real paired replies. "
            "The fixture run checks the pipeline and supplies no evidence about those outcomes.",
        ]
    write_text(GENERATED / "persian-results.tex", "\n".join(report))

    gpu_lines = []
    for probe in probes:
        measured = probe["runtime"]
        gpu_lines.append(f"Kaggle accepted {tex_escape(probe['requested_label'])} for version "
                         f"{probe['version']}. Its process reported PyTorch "
                         f"\\texttt{{{tex_escape(measured['torch'])}}} and zero CUDA devices.")
    if not gpu_complete:
        gpu_lines.append("T4 FP16 throughput, speedups and model FLOP utilization remain unmeasured.")
    for dirname, chart in (("cpu-benchmark", "cpu-throughput"), ("gpu-benchmark", "gpu-throughput")):
        path = RESULTS / dirname / "benchmark.json"
        if path.exists():
            evidence = read_json(path)
            plot_benchmark(evidence, chart)
            gpu_lines.append(benchmark_tex(evidence, chart))
    write_text(GENERATED / "gpu-results.tex", "\n\n".join(gpu_lines))


def build_notebook():
    md = nbformat.v4.new_markdown_cell
    code = nbformat.v4.new_code_cell
    cells = [
        md("""# Fine-Tuning Large Language Models
**Persian Instruction Tuning and GPU Utilization**

Shahid Beheshti University · Faculty of Mathematical Sciences · Computer Science

Neural Networks · Fall 2026 · Dr. Kheradpisheh

**Student** Sajjad Ranjbar Yazdi · 405522012

The written report follows the previous assignment's LaTeX layout. This notebook
shows the protocol and the recorded results. Open it with the repository available.
The optional execution flags start fresh runs and keep the supplied evidence intact."""),
        code("""import json
import os
from pathlib import Path
from subprocess import run
import sys
from IPython.display import Image, Markdown, display

ROOT = Path.cwd()
if ROOT.name == "submission":
    ROOT = ROOT.parent
SUBMISSION = ROOT / "submission"
RESULTS = SUBMISSION / "results"
assert (ROOT / "src" / "persian_sft.py").is_file()
sys.path.insert(0, str(ROOT / "src"))

RUN_PERSIAN = False
RUN_GPU_BENCHMARK = False
REFERENCE = ROOT.parent / "transformers"  # Set this to the pinned earlier checkout.
FRESH = ROOT / "runs"

def load_record(path):
    return json.loads(path.read_text(encoding="utf-8"))
"""),
        md("""## 1. Data and preprocessing

The original assignment notebook reports 84,612 conversations in the \x60fa\x60 split.
Its archived inspection output lists 14 columns and 395 QC-flagged rows.
The provenance counts are 35,107 synthetic-translated, 23,000 synthetic,
1,505 human and 25,000 missing. The two useful examples and the example
excluded for explicit reasoning are discussed in the written report.

The pipeline filters QC flags, reasoning and tool interactions, malformed turns,
and conversations whose recorded or rendered length exceeds 512 tokens. It
deduplicates exact normalized user messages across splits. A seeded 90/5/5 split
precedes sample caps. The training targets contain assistant responses and
end-of-turn tokens. The system and user tokens are context."""),
        code("""PERSIAN = RESULTS / "persian"
if RUN_PERSIAN:
    FRESH.mkdir(exist_ok=True)
    PERSIAN = FRESH / "persian"
    run([sys.executable, str(ROOT / "src/persian_sft.py"),
         "--device", "cuda", "--output", str(PERSIAN)],
        cwd=ROOT, check=True, env=os.environ | {"CUDA_VISIBLE_DEVICES": "0", "HF_HUB_DISABLE_XET": "1"})

if (PERSIAN / "dataset.json").is_file():
    dataset = load_record(PERSIAN / "dataset.json")
    display(dataset["splits"])
    display(load_record(PERSIAN / "chat_template.json"))
else:
    smoke = load_record(RESULTS / "pipeline-smoke.json")
    display(Markdown("The required model and dataset run is pending. "
                     "The separate CPU fixture verifies the execution path."))
    display({key: smoke[key] for key in
             ("status", "model", "data", "optimizer_steps", "verified")})
"""),
        md("""## 2. Baseline and LoRA experiment

The base and adapted model are Qwen3-0.6B at the same pinned revision. The
training procedure uses TRL SFTTrainer, PEFT LoRA at rank 8 and alpha 16, a
microbatch of one, eight accumulation steps, and one epoch on at most 2,500
examples. Both systems use the original Qwen3 inference template with thinking
disabled, greedy decoding, and identical prompts and generation limits.

Validation and test comparisons measure the average negative log likelihood
over assistant target tokens. A separate evaluation bank measures output
requirements and language quality."""),
        code("""import pandas as pd
from persian_prompts import PROMPTS
from evaluate_responses import exact_checks

display(pd.DataFrame(PROMPTS)[["id", "language", "task", "prompt"]])
if (PERSIAN / "comparison.json").is_file():
    metrics = load_record(PERSIAN / "heldout_metrics.json")
    display(pd.DataFrame([
        {"model": model, "split": split, **value}
        for model, records in metrics.items() for split, value in records.items()
    ]))
    replies = load_record(PERSIAN / "comparison.json")
    display(pd.DataFrame([
        {"id": row["id"], "baseline": row["base"]["text"], "LoRA": row["lora"]["text"],
         "baseline checks": exact_checks(row["id"], row["base"]["text"]),
         "LoRA checks": exact_checks(row["id"], row["lora"]["text"])}
        for row in replies
    ]))
else:
    display(Markdown("Baseline/LoRA comparison and reviewer scores await the full Qwen3 run."))
"""),
        md("""## 3. GPU utilization

The benchmark uses the previous exercise's final character Transformer and
pinned Tiny Shakespeare data. Each variant reports the median of independently
initialized trials. Input preparation is outside the timed region. Warmup and
compilation times are separate. The CPU results measure the executable host
variants. The T4 path additionally measures mixed FP16 and attempts the
supported attention backends.

The CPU timings do not estimate GPU throughput. The report gives the T4
specifications, the precision and architecture comparisons, and the conditional
compute and cost estimate for training a 100-billion-parameter model."""),
        code("""if RUN_GPU_BENCHMARK:
    FRESH.mkdir(exist_ok=True)
    run([sys.executable, str(ROOT / "src/gpu_benchmark.py"),
         "--reference", str(REFERENCE), "--device", "cuda",
         "--output", str(FRESH / "gpu-benchmark")], cwd=ROOT, check=True)
    benchmarks = [FRESH / "gpu-benchmark" / "benchmark.json"]
else:
    benchmarks = sorted(RESULTS.glob("*-benchmark/benchmark.json"))

probes = load_record(RESULTS / "kaggle-probes.json")
display(pd.DataFrame([
    {"requested": p["requested_label"], "run status": p["status"],
     "PyTorch": p["runtime"]["torch"], "CUDA available": p["runtime"]["cuda"]}
    for p in probes
]))
for path in benchmarks:
    bench = load_record(path)
    display(Markdown(f"**{bench['device'].upper()} training throughput**"))
    table = pd.DataFrame(bench["variants"])
    columns = ["name", "status", "batch", "length", "median_tokens_per_second", "speedup"]
    display(table.reindex(columns=columns).round(2))
figure = SUBMISSION / "figures" / "cpu-throughput.png"
if figure.is_file() and not RUN_GPU_BENCHMARK:
    display(Image(filename=str(figure), width=820))
"""),
        md("""## 4. Findings and evidence

The written report answers the theoretical questions, discusses the available
measurements, and states which empirical conclusions depend on further runs.
The original assignment sources are preserved in \x60Assignments/\x60. Reusable commands
and source references are listed in \x60submission/README.md\x60."""),
    ]
    for cell in cells:
        cell.id = hashlib.sha256(cell.source.encode()).hexdigest()[:12]
    notebook = nbformat.v4.new_notebook(
        cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}
    )
    nbformat.validate(notebook)
    executor = NotebookClient(notebook, timeout=120, kernel_name="python3",
                              resources={"metadata": {"path": str(ROOT)}})
    executor.execute()
    nbformat.validate(notebook)
    nbformat.write(notebook, SUBMISSION / "fine-tuning.ipynb")


def write_manifest():
    ignored = {".aux", ".out", ".log", ".toc", ".fls", ".fdb_latexmk"}
    files = sorted(path for path in SUBMISSION.rglob("*") if path.is_file()
                   and path.suffix not in ignored and path.name != "manifest.json"
                   and ".ipynb_checkpoints" not in path.parts)
    records = {}
    for path in files:
        with path.open("rb") as handle:
            records[path.relative_to(SUBMISSION).as_posix()] = hashlib.file_digest(handle, "sha256").hexdigest()
    write_text(SUBMISSION / "manifest.json", json.dumps(records, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", action="store_true", help="Compile the report with pdflatex")
    args = parser.parse_args()
    render_report()
    build_notebook()
    if args.pdf:
        for _ in range(2):
            subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "-no-shell-escape", "report.tex"],
                           cwd=SUBMISSION, check=True, env=os.environ | {"FORCE_SOURCE_DATE": "1"})
    write_manifest()


if __name__ == "__main__":
    main()
