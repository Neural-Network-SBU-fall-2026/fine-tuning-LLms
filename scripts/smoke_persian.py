"""Exercise the SFT pipeline with the real tokenizer and a fresh tiny model."""

import argparse
import json
import shutil
import sys
from pathlib import Path
from unittest.mock import patch

from datasets import Dataset
from huggingface_hub import hf_hub_download
from transformers import Qwen3Config, Qwen3ForCausalLM, set_seed

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import persian_sft as project


def run(output, tokenizer_files):
    working = output / "fixture"
    model_dir = working / "model"
    model_dir.mkdir(parents=True, exist_ok=False)
    for name in ("tokenizer_config.json", "vocab.json", "merges.txt"):
        file = tokenizer_files / name if tokenizer_files else hf_hub_download(
            project.MODEL_ID, name, revision=project.MODEL_REVISION
        )
        shutil.copyfile(file, model_dir / name)
    set_seed(project.SEED)
    config = Qwen3Config(
        vocab_size=151936, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=512,
        eos_token_id=151645, pad_token_id=151643,
    )
    Qwen3ForCausalLM(config).save_pretrained(model_dir)
    numbers = "صفر یک دو سه چهار پنج شش هفت هشت نه ده یازده دوازده سیزده چهارده پانزده شانزده هفده هجده نوزده بیست"
    rows = []
    for index, number in enumerate(numbers.split()):
        rows.append({
            "id": f"smoke-{index}", "source": "constructed_test", "task": "instruction" if index % 2 else "qa",
            "length_tokens": 35, "qc_flags": [], "thinking": False, "reasoning": None,
            "synthetic_or_human": "synthetic", "messages": [
                {"role": "user", "content": f"عدد «{number}» را به رقم بنویس."},
                {"role": "assistant", "content": str(index)},
            ],
        })
    rows.append(rows[0] | {"id": "flagged", "qc_flags": ["fixture_flag"]})
    parquet = working / "fixture.parquet"
    Dataset.from_list(rows).to_parquet(parquet)
    result = output / "run"
    with patch.object(project, "MODEL_ID", str(model_dir)), patch.object(
        project, "hf_hub_download", return_value=str(parquet)
    ):
        settings = project.run(result, train_cap=8, eval_cap=1, device_name="cpu", max_new_tokens=4)
    metrics = json.loads((result / "heldout_metrics.json").read_text())
    comparison = json.loads((result / "comparison.json").read_text())
    assert len(comparison) == 12
    assert all(metrics[model][split]["assistant_tokens"] == 2
               for model in ("base", "lora") for split in ("validation", "test"))
    assert (result / "adapter" / "adapter_model.safetensors").stat().st_size > 0
    summary = json.loads((result / "training_summary.json").read_text())
    project.write_json(output / "smoke.json", {
        "status": "passed",
        "device": settings["device"],
        "torch": settings["packages"]["torch"],
        "tokenizer": "Qwen/Qwen3-0.6B",
        "tokenizer_revision": project.MODEL_REVISION,
        "model": "randomly initialized one-layer Qwen3 fixture",
        "data": "22 constructed short conversations, including one flagged fixture",
        "train_rows": 8, "validation_rows": 1, "test_rows": 1,
        "optimizer_steps": summary["optimizer_steps"],
        "paired_generation_count": len(comparison),
        "verified": [
            "Official Qwen3 prompt rendering and assistant mask of two turns",
            "Quality filter, deterministic disjoint splits, and masked loss",
            "Finite training loss and at least one LoRA B weight changed",
            "Safetensors adapter saved and loaded for paired scoring",
        ],
        "pipeline_source_sha256": settings["source_sha256"],
    })
    print("Pipeline smoke check passed. The model and data were fixtures.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokenizer-files", type=Path, help="Optional directory of pinned tokenizer files")
    args = parser.parse_args()
    run(args.output, args.tokenizer_files)
