"""Apply exact checks where the prompt defines an unambiguous output format."""

import argparse
import csv
import json
import random
import re
from pathlib import Path

from persian_prompts import PROMPTS

JSON_TARGETS = {
    "FA3": {"city": "شیراز", "province": "فارس"},
    "EN3": {"item": "notebook", "quantity": 3},
}
BULLET_TARGETS = {"FA2": (3, r"[-*•]"), "FA8": (2, "-"), "EN2": (3, "-")}
NUMBER_TARGETS = {"FA7": 42, "EN4": 29}


def unique_json_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON keys")
    return result


def exact_checks(prompt_id, text):
    text = text.strip()
    if prompt_id in JSON_TARGETS:
        expected = JSON_TARGETS[prompt_id]
        try:
            parsed = json.loads(text, object_pairs_hook=unique_json_object)
        except ValueError:
            return {"format": False, "correct": False}
        correct_shape = isinstance(parsed, dict) and parsed.keys() == expected.keys()
        correct = correct_shape and all(
            parsed[key] == value and type(parsed[key]) is type(value) for key, value in expected.items()
        )
        return {"format": correct_shape, "correct": correct}
    if prompt_id in BULLET_TARGETS:
        count, marker = BULLET_TARGETS[prompt_id]
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return {"format": len(lines) == count and all(re.fullmatch(rf"{marker}\s+\S.*", line) for line in lines)}
    if prompt_id in NUMBER_TARGETS:
        match = re.fullmatch(r"\d+", text)
        return {"format": bool(match), "correct": bool(match) and int(text) == NUMBER_TARGETS[prompt_id]}
    if prompt_id == "FA6":
        return {"format": text in {"مثبت", "منفی", "خنثی"}, "correct": text == "مثبت"}
    return {}


def prepare_review(comparison, output):
    expected_ids = [entry["id"] for entry in PROMPTS]
    if [row["id"] for row in comparison] != expected_ids:
        raise ValueError("Comparison does not contain the fixed evaluation bank in order.")
    output.mkdir(parents=True, exist_ok=True)
    counts = {}
    blind_key = {}
    rng = random.Random(101)
    review_fields = ["id", "language", "label", "prompt", "criteria", "response", "instruction_adherence",
                     "persian_fluency", "helpfulness_correctness", "format_compliance", "reason"]
    with (output / "blind_review.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=review_fields)
        writer.writeheader()
        for row in comparison:
            pid = row["id"]
            counts[pid] = {model: exact_checks(pid, row[model]["text"]) for model in ("base", "lora")}
            models = ["base", "lora"]
            rng.shuffle(models)
            blind_key[pid] = dict(zip(["A", "B"], models))
            for label, model in blind_key[pid].items():
                writer.writerow({
                    "id": pid, "language": row["language"], "label": label, "prompt": row["prompt"],
                    "criteria": row["criteria"], "response": row[model]["text"],
                })
    for name, data in (("blind_key.json", blind_key), ("exact_checks.json", counts)):
        (output / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path, help="comparison.json from the real model run")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = json.loads(args.comparison.read_text(encoding="utf-8"))
    prepare_review(rows, args.output)
