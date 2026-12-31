"""Train and evaluate the required Persian Qwen3 LoRA experiment."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path

import torch
from datasets import Dataset, load_dataset
from huggingface_hub import hf_hub_download
from peft import LoraConfig, TaskType
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, set_seed
from trl import SFTConfig, SFTTrainer
from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

from persian_prompts import PROMPTS

MODEL_ID = "Qwen/Qwen3-0.6B"
MODEL_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
DATASET_ID = "amiralifirouzi/Persian-SFT-102K"
DATASET_REVISION = "32984d48720b0d35951d50675e41675660515a51"
DATASET_CONFIG = "fa"
SEED = 42
MAX_LENGTH = 512
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
CHAT_MARKERS = re.compile(r"<(?:/think|think|/?tool_(?:call|response)|\|im_(?:start|end)\|)>", re.I)

# Standard Qwen3 chat format for the filtered non-tool conversations. Earlier
# assistant turns have the usual history format. The last assistant header
# has the same empty thinking block as enable_thinking=False at generation.
MASKED_TEMPLATE = r"""{%- for message in messages %}
    {{- '<|im_start|>' + message.role + '\n' }}
    {%- if message.role == 'assistant' %}
        {%- if loop.last %}{{- '<think>\n\n</think>\n\n' }}{%- endif %}
        {%- generation %}{{- message.content + '<|im_end|>' }}{%- endgeneration %}
    {%- else %}
        {{- message.content + '<|im_end|>' }}
    {%- endif %}
    {{- '\n' }}
{%- endfor %}"""


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def normalize(text):
    # Keep diacritics and ZWNJ from deciding whether two prompts are duplicates.
    text = unicodedata.normalize("NFKC", text).translate(str.maketrans({"ي": "ی", "ك": "ک", "\u200c": " "}))
    text = "".join(char for char in text if unicodedata.category(char) != "Mn")
    return " ".join(text.casefold().split())


def value_is_present(value):
    return bool(value) and str(value).strip().casefold() not in {"0", "false", "none", "no", "null", ""}


def filter_record(record):
    if any(record.get("qc_flags") or []):
        return "qc_flags", None
    if (
        str(record.get("task", "")).casefold() in {"thinking", "reasoning", "tool_call", "tool_calling"}
        or value_is_present(record.get("thinking"))
        or value_is_present(record.get("reasoning"))
    ):
        return "reasoning_or_tool_task", None
    length = record.get("length_tokens")
    if not isinstance(length, int) or not 0 < length <= MAX_LENGTH:
        return "recorded_length", None
    messages = record.get("messages") or []
    cleaned = []
    expected_role = "user"
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            return "invalid_conversation", None
        role, content = message.get("role"), message.get("content")
        if (
            not isinstance(content, str)
            or not content.strip()
            or CHAT_MARKERS.search(content)
            or message.get("tool_calls")
            or message.get("reasoning_content")
        ):
            return "invalid_or_special_content", None
        if role != "system" or index != 0:
            if role != expected_role:
                return "invalid_conversation", None
            expected_role = "assistant" if role == "user" else "user"
        cleaned.append({"role": role, "content": content.strip()})
    if not cleaned or cleaned[-1]["role"] != "assistant":
        return "invalid_conversation", None
    return None, cleaned


def prepare_data(raw, tokenizer, train_cap, eval_cap):
    raw_stats = {field: Counter() for field in ("role", "task", "source", "synthetic_or_human", "thinking")}
    reasons = Counter()
    prompt_matches = set()
    bank = {normalize(p["prompt"]): p["id"] for p in PROMPTS}
    usable = []
    seen = set()
    examples = {}
    # The stable randomized order determines which duplicate conversation survives.
    order = list(range(len(raw)))
    random.Random(SEED).shuffle(order)
    for index in order:
        record = raw[index]
        user_turns = []
        for message in record.get("messages") or []:
            if not isinstance(message, dict):
                continue
            role = message.get("role")
            raw_stats["role"][str(role)] += 1
            if role == "user" and isinstance(message.get("content"), str):
                user_turns.append(normalize(message["content"]))
        prompt_matches.update(bank[prompt] for prompt in user_turns if prompt in bank)
        for field in ("task", "source", "synthetic_or_human", "thinking"):
            value = record.get(field)
            raw_stats[field]["missing" if value is None else str(value)] += 1
        reason, messages = filter_record(record)
        if reason:
            reasons[reason] += 1
            if reason == "qc_flags":
                examples.setdefault("questioned", example_metadata(index, record, reason))
            continue
        if len(user_turns) != len(set(user_turns)) or seen.intersection(user_turns):
            reasons["duplicate_user_turn"] += 1
            continue
        if bank.keys() & set(user_turns):
            reasons["matches_evaluation_prompt"] += 1
            continue
        seen.update(user_turns)
        usable.append((index, messages))
        if record.get("task") in {"qa", "instruction"}:
            examples.setdefault(str(record["task"]), example_metadata(index, record, "eligible"))
    assert len(usable) + sum(reasons.values()) == len(raw)
    held_size = len(usable) // 20
    if held_size == 0:
        raise ValueError("Insufficient distinct conversations for three splits.")
    pools = {"train": usable[2 * held_size:], "validation": usable[:held_size],
             "test": usable[held_size:2 * held_size]}
    encoded = {}
    split_stats = {}
    for name, items in pools.items():
        cap = train_cap if name == "train" else eval_cap
        rows, fingerprint, too_long = [], [], 0
        for index, messages in items:
            row = encode_conversation(tokenizer, messages)
            if len(row["input_ids"]) > MAX_LENGTH:
                too_long += 1
                continue
            rows.append(row)
            fingerprint.append(index)
            if len(rows) == cap:
                break
        if not rows:
            raise ValueError(f"No usable {name} rows after tokenization.")
        encoded[name] = Dataset.from_list(rows)
        split_stats[name] = {
            "pool_rows": len(items),
            "used_rows": len(rows),
            "total_tokens": sum(len(row["input_ids"]) for row in rows),
            "assistant_target_tokens": sum(sum(row["assistant_masks"][1:]) for row in rows),
            "actual_over_length_skipped_before_cap": too_long,
            "row_indices_sha256": hashlib.sha256(json.dumps(fingerprint).encode()).hexdigest(),
        }
    stats = {
        "rows": len(raw),
        "columns": raw.column_names,
        "schema": raw.features.to_dict(),
        "distributions": {name: dict(count.most_common()) for name, count in raw_stats.items()},
        "filter_rejections": dict(reasons.most_common()),
        "eligible_rows": len(usable),
        "exact_matches_in_full_source": sorted(prompt_matches),
        "inspection_examples": examples,
        "splits": split_stats,
    }
    return encoded, stats


def example_metadata(index, row, decision):
    return {"row_index": index, "id": row.get("id"), "source": row.get("source"), "task": row.get("task"),
            "thinking": row.get("thinking"), "synthetic_or_human": row.get("synthetic_or_human"),
            "roles": [m.get("role") for m in row["messages"] if isinstance(m, dict)],
            "qc_flags": row.get("qc_flags") or [], "decision": decision,
            "messages": [{"role": m.get("role"), "excerpt": (m.get("content") or "")[:180]}
                         for m in row["messages"] if isinstance(m, dict) and isinstance(m.get("content"), str)][:4]}


def encode_conversation(tokenizer, messages):
    row = tokenizer.apply_chat_template(
        messages, chat_template=MASKED_TEMPLATE, add_generation_prompt=False,
        tokenize=True, return_dict=True, return_assistant_tokens_mask=True,
    )
    ids, mask = row["input_ids"], row["assistant_masks"]
    if len(ids) != len(mask) or not any(mask[1:]) or mask[0]:
        raise ValueError("Invalid assistant loss mask.")
    end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if sum(token == end_id and keep for token, keep in zip(ids, mask)) != sum(
        message["role"] == "assistant" for message in messages
    ):
        raise ValueError("Every assistant reply must have a supervised end token.")
    return {"input_ids": ids, "assistant_masks": mask}


def template_check(tokenizer):
    example = [
        {"role": "system", "content": "کوتاه پاسخ بده."},
        {"role": "user", "content": "سلام"},
        {"role": "assistant", "content": "درود"},
        {"role": "user", "content": "حالت چطور است؟"},
        {"role": "assistant", "content": "خوبم."},
    ]
    rendered = tokenizer.apply_chat_template(example, chat_template=MASKED_TEMPLATE, tokenize=False)
    official = tokenizer.apply_chat_template(example, tokenize=False, enable_thinking=False)
    prefix = tokenizer.apply_chat_template(example[:-1], tokenize=False, add_generation_prompt=True,
                                          enable_thinking=False)
    assert rendered == official == prefix + example[-1]["content"] + "<|im_end|>\n"
    row = encode_conversation(tokenizer, example)
    target = tokenizer.decode([token for token, keep in zip(row["input_ids"], row["assistant_masks"]) if keep])
    assert target == "درود<|im_end|>خوبم.<|im_end|>", repr(target)
    return {"rendered_chat": rendered, "assistant_targets": target}


@torch.inference_mode()
def score(model, dataset, collate, device):
    model.eval()
    nll, count = 0.0, 0
    for start in range(0, len(dataset), 2):
        batch = collate([dataset[i] for i in range(start, min(start + 2, len(dataset)))])
        targets = int(batch["labels"][:, 1:].ne(-100).sum())
        batch = {name: tensor.to(device) for name, tensor in batch.items()}
        loss = model(**batch, use_cache=False).loss.item()
        if not math.isfinite(loss):
            raise RuntimeError("Nonfinite held-out loss.")
        nll += targets * loss
        count += targets
    loss = nll / count
    return {"nll_per_assistant_token": loss, "perplexity": math.exp(loss), "assistant_tokens": count}


@torch.inference_mode()
def predict(model, tokenizer, device, max_new_tokens):
    model.eval()
    eos_ids = model.generation_config.eos_token_id
    if eos_ids is None:
        eos_ids = [tokenizer.eos_token_id]
    elif isinstance(eos_ids, int):
        eos_ids = [eos_ids]
    config = GenerationConfig(
        do_sample=False, max_new_tokens=max_new_tokens, eos_token_id=eos_ids,
        pad_token_id=tokenizer.pad_token_id, bos_token_id=model.generation_config.bos_token_id, use_cache=True,
    )
    results = {}
    for item in PROMPTS:
        batch = tokenizer.apply_chat_template(
            [{"role": "user", "content": item["prompt"]}], enable_thinking=False, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        ).to(device)
        generated = model.generate(**batch, generation_config=config)[0, batch["input_ids"].shape[1]:]
        results[item["id"]] = {
            "text": tokenizer.decode(generated, skip_special_tokens=True).strip(),
            "new_tokens": generated.numel(),
            "ended_by_eos": generated[-1].item() in eos_ids,
        }
    return results


def run(output, train_cap=2500, eval_cap=128, device_name="cuda", max_new_tokens=128):
    if not 1 <= train_cap <= 2500 or eval_cap < 1 or max_new_tokens < 1:
        raise ValueError("Train cap must be 1–2500. Evaluation and generation require positive counts.")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The FP16 assignment requires a CUDA device. Use --device cpu for an explicitly labeled FP32 run.")
    if device_name == "cuda" and torch.cuda.device_count() != 1:
        raise ValueError("Set CUDA_VISIBLE_DEVICES=0 before launching Python to use one GPU for the assignment.")
    if device_name == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    device = torch.device(device_name)
    is_cuda = device.type == "cuda"
    weight_dtype = torch.float16 if is_cuda else torch.float32
    run_start = time.perf_counter()
    output.mkdir(parents=True, exist_ok=False)
    set_seed(SEED)
    settings = {
        "seed": SEED, "model": MODEL_ID, "model_revision": MODEL_REVISION,
        "dataset": DATASET_ID, "dataset_revision": DATASET_REVISION, "dataset_config": DATASET_CONFIG,
        "device": device_name, "device_name": torch.cuda.get_device_name() if is_cuda else platform.processor() or platform.machine(),
        "cuda_runtime": torch.version.cuda, "python": platform.python_version(),
        "packages": {pkg: importlib.metadata.version(pkg) for pkg in
                     ("torch", "transformers", "datasets", "trl", "peft", "accelerate", "huggingface-hub")},
        "weight_dtype": str(weight_dtype), "quantization": None, "train_cap": train_cap,
        "evaluation_cap_per_split": eval_cap, "max_length": MAX_LENGTH, "epochs": 1,
        "rank": 8, "lora_alpha": 16, "lora_dropout": 0.05, "target_modules": LORA_TARGETS,
        "learning_rate": 2e-4, "micro_batch": 1, "gradient_accumulation": 8,
        "gradient_checkpointing": True, "generation": "greedy", "max_new_tokens": max_new_tokens,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "prompt_bank_sha256": hashlib.sha256(json.dumps(PROMPTS, ensure_ascii=False).encode()).hexdigest(),
    }
    write_json(output / "environment.json", settings)
    print(f"Loading {DATASET_ID} and {MODEL_ID} tokenizer on {settings['device_name']}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, use_fast=True)
    write_json(output / "chat_template.json", template_check(tokenizer))
    parquet = hf_hub_download(DATASET_ID, "fa-00000-of-00001.parquet", repo_type="dataset", revision=DATASET_REVISION)
    raw = load_dataset("parquet", data_files=parquet, split="train")
    splits, inspection = prepare_data(raw, tokenizer, train_cap, eval_cap)
    write_json(output / "dataset.json", inspection)
    print("Data splits:", {name: len(data) for name, data in splits.items()}, flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, dtype=weight_dtype, attn_implementation="sdpa", use_safetensors=True,
    ).to(device)
    collator = DataCollatorForLanguageModeling(pad_token_id=tokenizer.pad_token_id, pad_to_multiple_of=8)
    phase = time.perf_counter()
    metrics = {"base": {name: score(model, splits[name], collator, device) for name in ("validation", "test")}}
    baseline = predict(model, tokenizer, device, max_new_tokens)
    write_json(output / "baseline.json", baseline)
    settings["base_evaluation_seconds"] = time.perf_counter() - phase
    print("Baseline evaluation complete:", metrics["base"], flush=True)

    lora = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, task_type=TaskType.CAUSAL_LM,
                      target_modules=LORA_TARGETS, bias="none")
    optimizer_steps = math.ceil(len(splits["train"]) / settings["gradient_accumulation"])
    training = SFTConfig(
        output_dir=str(output / "trainer"), learning_rate=settings["learning_rate"], num_train_epochs=1,
        per_device_train_batch_size=1, gradient_accumulation_steps=8, fp16=is_cuda, bf16=False,
        use_cpu=not is_cuda, seed=SEED, data_seed=SEED, logging_steps=max(1, min(10, train_cap // 64)),
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="none", save_strategy="no", eval_strategy="no", optim="adamw_torch",
        lr_scheduler_type="cosine", warmup_steps=int(0.03 * optimizer_steps), max_length=MAX_LENGTH,
        dataset_kwargs={"skip_prepare_dataset": True}, dataloader_pin_memory=is_cuda,
    )
    # The explicit masks in the pretokenized dataset are consumed by TRL's own collator.
    trainer = SFTTrainer(model=model, args=training, train_dataset=splits["train"],
                         processing_class=tokenizer, peft_config=lora, data_collator=collator)
    sample = splits["train"][0]
    check_batch = collator([sample])
    check_labels = check_batch["labels"][0, :len(sample["input_ids"])]
    assert check_labels.ne(-100).tolist() == list(map(bool, sample["assistant_masks"]))
    assert all(not p.requires_grad or "lora_" in name for name, p in trainer.model.named_parameters())
    trainable, total = trainer.model.get_nb_trainable_parameters()
    assert 0 < trainable < total
    settings["trainable_parameters"], settings["total_parameters"] = trainable, total
    if is_cuda:
        torch.cuda.reset_peak_memory_stats()
    training_start = time.perf_counter()
    fit = trainer.train()
    settings["training_seconds"] = time.perf_counter() - training_start
    settings["peak_training_gpu_gib"] = torch.cuda.max_memory_allocated() / 2**30 if is_cuda else None
    assert fit.global_step == optimizer_steps
    assert math.isfinite(fit.training_loss)
    assert any(p.detach().count_nonzero().item() for name, p in trainer.model.named_parameters() if "lora_B" in name), (
        "No initially zero LoRA B weight changed during training."
    )
    write_json(output / "training_history.json", trainer.state.log_history)
    write_json(output / "training_summary.json", {"optimizer_steps": fit.global_step, "training_loss": fit.training_loss})
    adapter_dir = output / "adapter"
    trainer.model.save_pretrained(adapter_dir, safe_serialization=True, save_embedding_layers=False)
    print(f"Completed {fit.global_step} optimizer updates in {settings['training_seconds']:.1f} s", flush=True)

    phase = time.perf_counter()
    # Load the exported adapter under a fresh name and evaluate that copy.
    adapter = trainer.model
    adapter.load_adapter(adapter_dir, adapter_name="exported", is_trainable=False)
    adapter.set_adapter("exported")
    adapter.delete_adapter("default")
    metrics["lora"] = {name: score(adapter, splits[name], collator, device) for name in ("validation", "test")}
    for name in ("validation", "test"):
        assert metrics["base"][name]["assistant_tokens"] == metrics["lora"][name]["assistant_tokens"]
    adapted = predict(adapter, tokenizer, device, max_new_tokens)
    settings["adapter_evaluation_seconds"] = time.perf_counter() - phase
    rows = [item | {"base": baseline[item["id"]], "lora": adapted[item["id"]]} for item in PROMPTS]
    write_json(output / "comparison.json", rows)
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "language", "task", "prompt", "baseline_response", "lora_response"])
        writer.writerows([row["id"], row["language"], row["task"], row["prompt"], row["base"]["text"],
                          row["lora"]["text"]] for row in rows)
    write_json(output / "heldout_metrics.json", metrics)
    settings["total_seconds"] = time.perf_counter() - run_start
    write_json(output / "environment.json", settings)
    print("Paired held-out results:", metrics, flush=True)
    return settings


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--train-cap", type=int, default=2500)
    parser.add_argument("--eval-cap", type=int, default=128)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()
    run(args.output, args.train_cap, args.eval_cap, args.device, args.max_new_tokens)
