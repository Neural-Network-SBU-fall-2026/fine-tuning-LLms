"""Measure training throughput of the previous assignment's final Transformer."""

import argparse
import csv
import hashlib
import importlib.util
import math
import os
import platform
import statistics
import sys
import time
import warnings
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import MethodType

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch._dynamo.exc import BackendCompilerFailed

from persian_sft import write_json

REFERENCE_COMMIT = "fc752399638af449a97de68fb38084a24b214e3d"
REFERENCE_SOURCE_SHA256 = "8ce5242a0bdc3ec98cabd9edb58123b32e19656ede67dc1f4ac019081a8c0f92"
# Dense FP16 Tensor Core marketing peak on one T4, with an FMA counted as two FLOPs.
T4_FP16_PEAK = 65e12


@dataclass(frozen=True)
class Variant:
    name: str
    batch: int = 32
    length: int = 128
    amp: bool = False
    attention: str = "manual"
    fused: bool = False
    compiled: bool = False


def load_reference(checkout):
    path = checkout / "src" / "transformer_lab.py"
    spec = importlib.util.spec_from_file_location("reference_transformer_lab", path)
    lab = importlib.util.module_from_spec(spec)
    if hashlib.sha256(path.read_bytes()).hexdigest() != REFERENCE_SOURCE_SHA256:
        raise ValueError(f"Use transformer_lab.py from reference commit {REFERENCE_COMMIT}.")
    sys.modules[spec.name] = lab
    spec.loader.exec_module(lab)
    return lab


def sdpa_forward(module, x):
    batch, length, width = x.shape
    shape = (batch, length, module.heads, module.head_width)
    q = module.query(x).view(shape).transpose(1, 2)
    k = module.key(x).view(shape).transpose(1, 2)
    v = module.value(x).view(shape).transpose(1, 2)
    dropout = module.attention_dropout.p if module.training else 0.0
    out = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout, is_causal=True)
    return module.output_dropout(module.projection(out.transpose(1, 2).contiguous().view(batch, length, width)))


def use_sdpa(model):
    for block in model.blocks:
        block.attention.forward = MethodType(sdpa_forward, block.attention)


def attention_context(backend):
    if backend == "flash":
        return sdpa_kernel(SDPBackend.FLASH_ATTENTION)
    if backend == "efficient":
        return sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION)
    return nullcontext()


def check_attention(lab, config, device, vocab_size):
    base = lab.build_model(config, vocab_size).to(device).eval()
    alternate = lab.build_model(config, vocab_size).to(device).eval()
    alternate.load_state_dict(base.state_dict())
    use_sdpa(alternate)
    x = torch.arange(48, device=device).view(2, 24) % vocab_size
    reference, actual = base(x), alternate(x)
    torch.testing.assert_close(reference, actual, atol=2e-5, rtol=2e-4)
    reference.square().mean().backward()
    actual.square().mean().backward()
    for original, new in zip(base.parameters(), alternate.parameters()):
        torch.testing.assert_close(original.grad, new.grad, atol=2e-5, rtol=2e-4)


def synchronize(device):
    if device == "cuda":
        torch.cuda.synchronize()


def benchmark_once(lab, corpus, bank, variant, device, warmup, steps):
    config = lab.Config(name=variant.name, stage="transformer", context_length=128, heads=1)
    lab.seed_everything(config.seed)
    model = lab.build_model(config, corpus.vocab_size).to(device)
    if variant.attention != "manual":
        use_sdpa(model)
    if variant.compiled:
        forward = torch.compile(model, fullgraph=True, dynamic=False)
    else:
        forward = model
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay,
                                  fused=variant.fused, foreach=False)
    scaler = torch.amp.GradScaler("cuda", init_scale=256, enabled=variant.amp)
    stream = lab.BatchStream(corpus.train, variant.length, variant.batch, config.batch_seed, device)
    batches = [stream.next() for _ in range(warmup + steps)]
    losses = []
    skipped = 0

    def train_step(batch):
        x, y = batch
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=variant.amp):
            logits = forward(x)
            loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        return loss.detach()

    with attention_context(variant.attention):
        synchronize(device)
        start = time.perf_counter()
        for batch in batches[:warmup]:
            train_step(batch)
        synchronize(device)
        warmup_seconds = time.perf_counter() - start
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        scale_before = scaler.get_scale()
        # Static growth interval far exceeds the timed step count. A decrease
        # signals overflow, so the throughput sample cannot count those updates.
        start = time.perf_counter()
        for batch in batches[warmup:]:
            losses.append(train_step(batch))
        synchronize(device)
        seconds = time.perf_counter() - start
        if scaler.get_scale() < scale_before:
            skipped = 1
        peak = torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None
    losses = torch.stack(losses).cpu().tolist()
    if skipped or not all(math.isfinite(loss) for loss in losses):
        raise RuntimeError("A timed loss was nonfinite or GradScaler skipped an optimizer update.")
    validation = lab.evaluate(model, corpus, bank, "val", 128, device, batch_size=32)
    return {"timed_seconds": seconds, "warmup_seconds": warmup_seconds,
            "tokens_per_second": variant.batch * variant.length * steps / seconds,
            "mean_train_loss": statistics.mean(losses), "validation_nll": validation,
            "peak_cuda_mib": peak}


def variants(device, include_compile):
    result = [
        Variant("FP32 eager baseline"), Variant("Unaligned dimensions", batch=31, length=127),
        Variant("SDPA", attention="auto"), Variant("Fused AdamW", fused=True),
    ]
    if include_compile:
        result.append(Variant("torch.compile", compiled=True))
    if device == "cuda":
        result.extend([
            Variant("FP16 autocast", amp=True),
            Variant("FP16 and efficient SDPA", amp=True, attention="efficient"),
            Variant("FP16 and FlashAttention", amp=True, attention="flash"),
            Variant("FP16 and fused AdamW", amp=True, fused=True),
            Variant("Combined FP16", amp=True, fused=True, attention="auto", compiled=include_compile),
        ])
    return result


def run(reference, output, device, steps=40, warmup=8, repeats=3, include_compile=True):
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for a T4 benchmark.")
    if min(steps, warmup, repeats) < 1 or steps + warmup >= 2000:
        raise ValueError("Use positive steps, warmup, and repeats, with fewer than 2000 steps per repetition.")
    torch.set_num_threads(min(4, len(os.sched_getaffinity(0))))
    lab = load_reference(reference)
    corpus = lab.Corpus(reference / "data" / "tinyshakespeare.txt")
    bank = lab.EvaluationBank(corpus, count=128, max_context=128)
    config = lab.Config(name="parity", stage="transformer")
    check_attention(lab, config, device, corpus.vocab_size)
    base = lab.build_model(config, corpus.vocab_size)
    parameters = sum(p.numel() for p in base.parameters())
    linear_weights = sum(module.weight.numel() for module in base.modules() if isinstance(module, torch.nn.Linear))
    gpu = torch.cuda.get_device_name() if device == "cuda" else None
    output.mkdir(parents=True, exist_ok=False)
    evidence = {
        "reference_commit": REFERENCE_COMMIT, "reference_source_sha256": REFERENCE_SOURCE_SHA256,
        "corpus_sha256": corpus.sha256, "python": platform.python_version(), "torch": torch.__version__,
        "platform": platform.machine(), "device": device, "gpu": gpu, "cuda_runtime": torch.version.cuda,
        "cpu_threads": torch.get_num_threads(), "parameters": parameters, "linear_weights": linear_weights,
        "width": config.width, "layers": config.layers, "heads": config.heads,
        "seed": config.seed, "timed_steps": steps, "warmup_steps": warmup, "repeats": repeats,
        "validation_targets": 128, "attention_forward_and_gradient_parity": True, "variants": [],
    }
    for variant in variants(device, include_compile):
        print(f"Benchmarking {variant.name}", flush=True)
        entry = vars(variant).copy()
        timings = []
        try:
            with warnings.catch_warnings(record=True) as notices:
                for _ in range(repeats):
                    timings.append(benchmark_once(lab, corpus, bank, variant, device, warmup, steps))
                entry["warnings"] = sorted({str(notice.message).splitlines()[0] for notice in notices})
            median = statistics.median(run["tokens_per_second"] for run in timings)
            flops_per_token = 6 * linear_weights + 12 * config.layers * variant.length * config.width
            entry.update(status="measured", repeats=timings, median_tokens_per_second=median,
                         estimated_tflops=median * flops_per_token / 1e12,
                         t4_fp16_mfu_pct=100 * median * flops_per_token / T4_FP16_PEAK
                         if gpu and "T4" in gpu and variant.amp else None)
        except (RuntimeError, NotImplementedError, BackendCompilerFailed) as error:
            if variant.name == "FP32 eager baseline":
                raise
            entry.update(status="unavailable", reason=str(error).splitlines()[0][:350])
        evidence["variants"].append(entry)
        write_json(output / "benchmark.json", evidence)
    baseline = evidence["variants"][0]["median_tokens_per_second"]
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        names = ("name", "status", "batch", "length", "median_tokens_per_second", "speedup",
                 "estimated_tflops", "t4_fp16_mfu_pct", "reason")
        writer = csv.DictWriter(handle, fieldnames=names, extrasaction="ignore")
        writer.writeheader()
        for entry in evidence["variants"]:
            if entry["status"] == "measured":
                entry["speedup"] = entry["median_tokens_per_second"] / baseline
            writer.writerow(entry)
    write_json(output / "benchmark.json", evidence)
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--without-compile", action="store_true")
    args = parser.parse_args()
    run(args.reference, args.output, args.device, args.steps, args.warmup, args.repeats, not args.without_compile)
