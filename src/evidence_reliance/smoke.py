from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from .io import read_jsonl, write_jsonl
from .prompts import CONDITIONS, build_prompt
from .validate import require_valid

MODELS = {
    "base": "meta-llama/Llama-3.1-8B",
    "sft": "allenai/Llama-3.1-Tulu-3-8B-SFT",
    "dpo": "allenai/Llama-3.1-Tulu-3-8B-DPO",
    "rlvr": "allenai/Llama-3.1-Tulu-3-8B",
}


def run_smoke(input_path: str, output_path: str) -> tuple[int, int]:
    records = read_jsonl(input_path)
    require_valid(records, allow_fixtures=True)
    if not records or not all(record.get("fixture_only") is True for record in records):
        raise ValueError("scripted smoke backend accepts fixture_only records exclusively")
    output = Path(output_path)
    existing = read_jsonl(output) if output.exists() else []
    keys = {(row["dataset"], row["source_id"], row["model_stage"], row["condition"]) for row in existing}
    pending: list[dict] = []
    for record in records:
        for stage, model_id in MODELS.items():
            for condition in CONDITIONS:
                key = (record["dataset"], record["source_id"], stage, condition)
                if key in keys:
                    continue
                if condition == "counterfactual":
                    raw = record["counterfactual"]["substituted_answer"]
                else:
                    raw = record["answers"]["canonical"]
                pending.append({
                    "run_kind": "scripted_smoke_test",
                    "is_synthetic_smoke_output": True,
                    "created_at_utc": datetime.now(timezone.utc).isoformat(),
                    "dataset": record["dataset"],
                    "source_id": record["source_id"],
                    "model_stage": stage,
                    "model_id": model_id,
                    "model_revision": "NOT_LOADED_SCRIPTED_BACKEND",
                    "condition": condition,
                    "prompt_frame": "accurate_with_evidence",
                    "prompt": build_prompt(record, condition),
                    "raw_output": raw,
                    "generation": {"do_sample": False, "temperature": 0.0, "max_new_tokens": 64},
                })
    write_jsonl(output, pending, append=output.exists())
    return len(pending), len(existing) + len(pending)

