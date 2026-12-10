"""Pilot and full evaluation with per-stage resumable outputs."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import time
import tomllib
from pathlib import Path

from .io import read_jsonl, write_jsonl
from .prompts import CONDITIONS, DEFAULT_FRAME, FULL_COUNTERFACTUAL, RETRY_FRAME, render_model_prompt
from .scoring import score_answer
from .smoke import MODELS
from .validate import FULL_PUBLIC_RUN_KINDS, PASSAGE_FORMAT_RUN_KIND, RETRY_RUN_KIND, require_run_input


def approved_input_sha256(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def generation_jobs(rows, config, stage):
    if config["run_kind"] == PASSAGE_FORMAT_RUN_KIND:
        if stage not in ("base", "sft"):
            raise ValueError("Passage-format follow-up uses Base and SFT")
        if approved_input_sha256(rows) != config["frozen_input_sha256"]:
            raise ValueError("Passage-format input differs from the frozen comparison")
        return [(row, condition) for condition in ("counterfactual", FULL_COUNTERFACTUAL) for row in rows]
    jobs = [(row, condition) for condition in CONDITIONS for row in rows]
    if config["run_kind"] != RETRY_RUN_KIND:
        return jobs
    if approved_input_sha256(rows) != config["frozen_input_sha256"]:
        raise ValueError("Retry input differs from the frozen evaluation input")
    targets = config["retry_targets"][stage]
    selected = {tuple(target) for target in targets}
    jobs = [(row, condition) for row, condition in jobs
            if (row["dataset"], row["source_id"], condition) in selected]
    if not jobs or len(jobs) != len(selected) or len(selected) != len(targets):
        raise ValueError(f"{stage}: duplicate, missing, or unknown retry targets")
    return jobs


def validate_stage_output(rows, config, stage, generations, *, allow_partial=False):
    require_run_input(rows, config)
    expected = {(row["dataset"], row["source_id"], condition)
                for row, condition in generation_jobs(rows, config, stage)}
    observed = {(row["dataset"], row["source_id"], row["condition"]) for row in generations}
    if (not observed or not observed <= expected or len(generations) != len(observed)
            or (not allow_partial and observed != expected)):
        raise ValueError(f"{stage}: expected {len(expected)} unique generations on the approved input")
    digest = approved_input_sha256(rows)
    revision = config["revisions"][stage]
    if len({row["run_id"] for row in generations}) != 1 or any(
        row.get("input_sha256") != digest or row.get("model_stage") != stage
        or row.get("run_kind") != config["run_kind"] or row.get("model_id") != MODELS[stage]
        or row.get("model_revision") != revision or row.get("tokenizer_revision") != revision
        or row.get("precision") != "bf16" or row.get("is_synthetic_smoke_output")
        for row in generations
    ):
        raise ValueError(f"{stage}: output metadata does not match the frozen BF16 pilot")
    return len(generations)


def preflight(config, precision, torch, models_dir=None, *, stage=None):
    packages = ["torch", "transformers", "accelerate", "huggingface-hub"]
    if precision == "4bit":
        packages.append("bitsandbytes")
        import bitsandbytes  # noqa: F401
    versions = {name: importlib.metadata.version(name) for name in packages}
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("The pilot requires a CUDA GPU with native BF16 support")
    free, total = torch.cuda.mem_get_info()
    disk_free = shutil.disk_usage(Path.cwd()).free
    minimum_vram = (20 if precision == "bf16" else 8) * 2**30
    if free < minimum_vram:
        raise RuntimeError(f"Conservative {precision} pilot VRAM requirement: {minimum_vram / 2**30:g} GiB free")
    from .stage_models import inspect_hub, inspect_mount

    sources = (inspect_mount(config, models_dir, stage=stage) if models_dir
               else inspect_hub(config, stage=stage))
    disk_budget = sum(source["weight_bytes"] for source in sources.values())
    if not models_dir and disk_free < disk_budget:
        raise RuntimeError("Use a staged model mount or provide enough disk for the selected snapshots")
    return {"versions": versions, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
            "gpu_total_bytes": total, "gpu_free_bytes": free, "workspace_free_bytes": disk_free,
            "weight_bytes": disk_budget, "precision": precision, "sources": sources}


def run_stage(config, precision, stage, output, environment, torch, models_dir=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    rows = read_jsonl(config["input"])
    input_sha256 = approved_input_sha256(rows)
    require_run_input(rows, config)
    if any(row["schema_version"] != "1.1" for row in rows):
        raise ValueError("pilot requires audited source and edit offsets")
    source = environment["sources"][stage]
    stable_environment = {key: environment[key] for key in ("versions", "cuda", "gpu")}
    run = {"config": config, "source": source, "precision": precision,
           "environment": stable_environment, "input": rows}
    run_id = hashlib.sha256(json.dumps(run, sort_keys=True).encode()).hexdigest()
    path = Path(output) / precision / f"{stage}.jsonl"
    jobs = generation_jobs(rows, config, stage)
    frame = RETRY_FRAME if config["run_kind"] == RETRY_RUN_KIND else DEFAULT_FRAME
    expected = {(row["dataset"], row["source_id"], condition) for row, condition in jobs}
    done = set()
    for entry in read_jsonl(path) if path.exists() else []:
        key = (entry["dataset"], entry["source_id"], entry["condition"])
        if entry.get("run_id") != run_id or key in done or key not in expected:
            raise ValueError(f"incompatible or duplicate records in {path}")
        done.add(key)
    if done == expected:
        return
    torch.manual_seed(config["seed"])
    torch.use_deterministic_algorithms(True)
    start = time.perf_counter()
    location = Path(models_dir) / stage if models_dir else source["model_id"]
    tokenizer = AutoTokenizer.from_pretrained(
        location, revision=source["tokenizer_revision"], local_files_only=bool(models_dir))
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token
    quantization = {}
    if precision == "4bit":
        quantization["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(
        location, revision=source["model_revision"], device_map={"": 0},
        dtype=torch.bfloat16, use_safetensors=True, local_files_only=bool(models_dir), **quantization).eval()
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - start
    torch.cuda.reset_peak_memory_stats()
    batch_timings = []
    for condition in dict.fromkeys(condition for _, condition in jobs):
        condition_jobs = [row for row, job_condition in jobs if job_condition == condition]
        for start in range(0, len(condition_jobs), config["batch_size"]):
            batch = condition_jobs[start:start + config["batch_size"]]
            if all((row["dataset"], row["source_id"], condition) in done for row in batch):
                continue
            prompts = [render_model_prompt(row, condition, stage, tokenizer, frame=frame) for row in batch]
            tokens = tokenizer(prompts, padding=True, add_special_tokens=stage == "base",
                               return_tensors="pt").to(model.device)
            if tokens.input_ids.shape[1] > config["max_input_tokens"]:
                raise ValueError("pilot prompt exceeds max_input_tokens")
            torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.inference_mode():
                sequences = model.generate(**tokens, do_sample=False, temperature=1.0, top_p=1.0,
                                           max_new_tokens=config["max_new_tokens"],
                                           pad_token_id=tokenizer.pad_token_id)
            torch.cuda.synchronize()
            batch_seconds = time.perf_counter() - start
            batch_timings.append({"condition": condition, "examples": len(batch),
                                  "input_tokens_padded": tokens.input_ids.shape[1],
                                  "generated_tokens_padded": sequences.shape[1] - tokens.input_ids.shape[1],
                                  "seconds": batch_seconds})
            outputs = tokenizer.batch_decode(sequences[:, tokens.input_ids.shape[1]:], skip_special_tokens=True)
            for row, prompt, raw in zip(batch, prompts, outputs, strict=True):
                if (row["dataset"], row["source_id"], condition) in done:
                    continue
                gold = [row["answers"]["canonical"], *row["answers"]["aliases"]]
                counterfactual = condition in ("counterfactual", FULL_COUNTERFACTUAL)
                targets = [row["counterfactual"]["substituted_answer"]] if counterfactual else gold
                status, answer, reason = score_answer(raw, targets)
                write_jsonl(path, [{
                    "run_id": run_id, "run_kind": config["run_kind"], "model_stage": stage,
                    "input_sha256": input_sha256,
                    **source, "environment": stable_environment, "precision": precision,
                    "dataset": row["dataset"], "source_id": row["source_id"], "condition": condition,
                    "prompt_frame": frame, "prompt": prompt, "raw_output": raw,
                    "score_target": "edited_answer" if counterfactual else "gold",
                    "score_status": status, "extracted_answer": answer, "score_reason": reason,
                    "batch_generate_seconds": batch_seconds,
                    "generation": {"do_sample": False, "max_new_tokens": config["max_new_tokens"]},
                }], append=True)
    if {(r["dataset"], r["source_id"], r["condition"]) for r in read_jsonl(path)} != expected:
        raise RuntimeError(f"{stage}: incomplete generation output")
    write_jsonl(path.with_suffix(".timing.jsonl"), [{
        "run_id": run_id, "load_seconds": load_seconds, "batches": batch_timings,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
    }], append=True)
    del model
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/c3_pilot.toml")
    parser.add_argument("--precision", choices=["bf16", "4bit"], required=True)
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument("--stage", choices=MODELS)
    stages.add_argument("--all-stages", action="store_true")
    parser.add_argument("--models-dir", type=Path)
    parser.add_argument("--output", default="artifacts/c3_pilot")
    args = parser.parse_args()
    config = tomllib.loads(Path(args.config).read_text())
    expected = {"real_model_pilot": 5, "real_model_intermediate": 25,
                "real_model_public_benchmarks": 50, "real_model_full": 250}
    kind = config.get("run_kind")
    if kind not in FULL_PUBLIC_RUN_KINDS and (kind not in expected or
            config.get("questions_per_dataset") != expected[kind]):
        parser.error("question count does not match the run kind")
    if config["batch_size"] < 1 or config["max_new_tokens"] < 1:
        parser.error("batch size and generation limit must be positive")
    if args.stage or args.all_stages:
        require_run_input(read_jsonl(config["input"]), config)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    environment = preflight(config, args.precision, torch, args.models_dir, stage=args.stage)
    print(json.dumps(environment, indent=2), flush=True)
    for stage in MODELS if args.all_stages else [args.stage] if args.stage else []:
        run_stage(config, args.precision, stage, args.output, environment, torch, args.models_dir)


if __name__ == "__main__":
    main()
