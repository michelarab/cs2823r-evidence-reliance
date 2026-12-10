"""Plan, validate, or run the optional third-stage OpenRouter analysis."""

import argparse
import json
import os
import tomllib
from collections import Counter, defaultdict
from pathlib import Path

from .io import read_jsonl, write_jsonl
from .normalize import matches_any, normalize_answer
from .openrouter_verifier import PROMPT_VERSION, REASONS, VerifierCache, build_request, digest
from .prompts import CONDITIONS
from .secondary_scoring import VERSION, analyze_responses, answer_aliases, ratio
from .smoke import MODELS


def add_review_ids(details, questions):
    indexed = {}
    for entry in details:
        qid = entry["dataset"], entry["source_id"]
        question = questions[qid]["question"]
        review_id = digest([entry["model_stage"], entry["condition"], *qid,
                            entry["run_id"], question, entry["raw_output"]])
        indexed[review_id] = {**entry, "question": question, "review_id": review_id}
    return indexed


def sample_validation(indexed, per_cell, seed=2823):
    """Round-robin response types within each checkpoint × condition cell."""
    if per_cell < 1:
        raise ValueError("validation_per_cell must be positive")
    cells = defaultdict(lambda: defaultdict(list))
    for review_id, row in indexed.items():
        group = row["model_stage"], row["condition"]
        cells[group][validation_stratum(row)].append(review_id)
    selected = []
    for stage in MODELS:
        for condition in CONDITIONS:
            queues = [sorted(ids, key=lambda i: digest([seed, i]))
                      for _, ids in sorted(cells[stage, condition].items())]
            rank = 0
            cell = []
            while len(cell) < per_cell and any(rank < len(queue) for queue in queues):
                cell.extend(queue[rank] for queue in queues if rank < len(queue))
                rank += 1
            selected.extend(cell[:per_cell])
    return selected


def validation_stratum(row):
    reason = row["secondary_reason"]
    if reason == "uncertain":
        return "uncertain"
    if reason == "negation":
        return "negated"
    if reason in {"multiple_candidates_or_clauses", "multiple_lines"}:
        return "multiple_candidates"
    if row["secondary_status"] in {"correct", "incorrect"}:
        return row["answer_format"]
    return "other_unresolved"


def validate_labels(labels, sample, indexed):
    by_id = {}
    for row in labels:
        review_id = row["review_id"]
        if review_id in by_id or review_id not in indexed:
            raise ValueError("Duplicate or unknown human label")
        status = row["human_status"]
        if (status not in REASONS or row["human_uncertainty"] is not
                (status in {"uncertain", "multiple_answers"})):
            raise ValueError("Invalid human status or uncertainty")
        answer = row["human_answer"]
        if status == "asserted":
            if not isinstance(answer, str) or not normalize_answer(answer):
                raise ValueError("An asserted human label needs an answer")
        elif answer is not None:
            raise ValueError("A human abstention must have null answer")
        by_id[review_id] = row
    if by_id.keys() != set(sample):
        raise ValueError("Human labels must cover the exact seeded validation sample")
    return by_id


def validation_report(labels, outcomes):
    counts = defaultdict(Counter)
    extraction = defaultdict(Counter)
    disagreements = []
    extraction_disagreements = []
    for review_id, human in labels.items():
        entry = outcomes[review_id]
        verifier = (entry.get("verifier") or {}).get("verdict")
        match = bool(verifier and verifier["status"] == human["human_status"]
                     and verifier["uncertainty"] is human["human_uncertainty"]
                     and normalize_answer(verifier["answer"] or "") ==
                     normalize_answer(human["human_answer"] or ""))
        group = f'{entry["model_stage"]}/{entry["condition"]}'
        answers = {"strict": entry.get("archived_primary", {}).get("extracted_answer"),
                   "secondary": entry.get("secondary_answer"),
                   "openrouter": verifier["answer"] if verifier else None}
        answers["llm_assisted"] = answers["secondary"] or answers["openrouter"]
        human_answer = human["human_answer"]
        for method, answer in answers.items():
            valid = (method != "openrouter" or verifier is not None) and (
                method != "llm_assisted" or answers["secondary"] is not None or verifier is not None)
            span_matches = (answer is not None and human_answer is not None
                            and normalize_answer(answer) == normalize_answer(human_answer))
            for name in ("overall", entry["model_stage"], group):
                extraction[name, method].update(
                    total=1, valid=int(valid), human_asserted=int(human_answer is not None),
                    returned=int(answer is not None), matches=int(span_matches),
                    abstained=int(valid and answer is None))
            if not valid or (not span_matches and (answer is not None or human_answer is not None)):
                extraction_disagreements.append({
                    "review_id": review_id, "checkpoint": entry["model_stage"],
                    "condition": entry["condition"], "method": method, "answer": answer,
                    "human_answer": human_answer, "human_status": human["human_status"],
                    "valid": valid, "raw_output": entry["raw_output"]})
        for name in ("overall", entry["model_stage"], group):
            counts[name].update(total=1, complete=int(verifier is not None),
                                agreement=int(match),
                                status_agreement=int(bool(verifier and verifier["status"] == human["human_status"])),
                                abstentions=int(bool(verifier and verifier["status"] != "asserted")),
                                human_nonasserted=int(bool(verifier and human["human_status"] != "asserted")),
                                false_assertions=int(bool(verifier and verifier["status"] == "asserted"
                                                          and human["human_status"] != "asserted")))
        if not match:
            disagreements.append({"review_id": review_id, "human": human, "verifier": verifier,
                                  "checkpoint": entry["model_stage"], "condition": entry["condition"],
                                  "question": entry["question"], "raw_output": entry["raw_output"],
                                  "verifier_state": (entry.get("verifier") or {}).get("status", "not_attempted")})
    by_method = defaultdict(dict)
    for (group, method), count in extraction.items():
        by_method[group][method] = {
            "extraction_accuracy": ratio(count["matches"], count["human_asserted"]),
            "false_match_rate": ratio(count["returned"] - count["matches"], count["returned"]),
            "abstention_rate": ratio(count["abstained"], count["valid"]),
            "no_valid_result": ratio(count["total"] - count["valid"], count["total"]),
        }
    return {
        "metrics": {name: {
            "labeled": count["total"],
            "agreement": ratio(count["agreement"], count["complete"]),
            "status_agreement": ratio(count["status_agreement"], count["complete"]),
            "abstention_rate": ratio(count["abstentions"], count["complete"]),
            "false_assertion_rate": ratio(count["false_assertions"], count["human_nonasserted"]),
            "no_valid_verdict": ratio(count["total"] - count["complete"], count["total"]),
        } for name, count in counts.items()},
        "disagreements": disagreements,
        "extraction_by_method": dict(by_method),
        "extraction_disagreements": extraction_disagreements,
    }


def make_requests(indexed, selected, config):
    payloads = {}
    for review_id in selected:
        row = indexed[review_id]
        question, raw = row["question"], row["raw_output"]
        if raw is not None and not isinstance(raw, str):
            raise ValueError(f"{review_id}: raw output must be text or null")
        if len(question.encode()) + len((raw or "").encode()) <= config["max_input_bytes"]:
            payloads[review_id] = build_request(question, raw, config)
    return payloads


def estimate(new_calls, config):
    rate = (config["estimated_input_tokens"] * config["input_usd_per_million"]
            + config["max_tokens"] * config["output_usd_per_million"]) / 1_000_000
    return {"new_unique_requests": new_calls, "estimated_input_tokens_per_call": config["estimated_input_tokens"],
            "max_output_tokens_per_call": config["max_tokens"], "estimated_usage_usd": new_calls * rate}


def verify_selected(indexed, selected, payloads, cache, config, *, execute, max_new_calls):
    hashes = {digest(payload) for payload in payloads.values()}
    missing = sum(cache.get(key) is None for key in hashes)
    if execute and (max_new_calls is None or max_new_calls < 0 or missing > max_new_calls):
        raise ValueError(f"{missing} new unique requests require an explicit --max-new-calls limit")
    if execute and missing and not os.environ.get("OPENROUTER_API_KEY", "").strip():
        raise ValueError("OPENROUTER_API_KEY is unset; set it in the launch terminal")
    outcomes = {}
    fail_closed = False
    for review_id in selected:
        row = indexed[review_id]
        payload = payloads.get(review_id)
        key, result = (digest(payload), None) if payload else (None, {"status": "input_too_large"})
        if key:
            result = cache.get(key)
            if result is None and execute and not fail_closed:
                key, result = cache.verify(payload, row["raw_output"],
                                           timeout=config["timeout_seconds"])
                if result["status"] == "request_error":
                    fail_closed = True
        outcomes[review_id] = {**row, "verifier_request_sha256": key,
                               "verifier": result or {"status": "not_attempted"}}
    return outcomes, estimate(missing, config)


def assisted_report(indexed, outcomes, questions):
    counts = {(stage, condition): Counter() for stage in MODELS for condition in CONDITIONS}
    details = []
    for review_id, row in indexed.items():
        entry = outcomes.get(review_id, row)
        verifier = entry.get("verifier", {})
        verdict = verifier.get("verdict")
        source = "deterministic" if row["secondary_status"] in {"correct", "incorrect"} else "unresolved"
        answer = row["secondary_answer"] if source == "deterministic" else None
        if source == "unresolved" and verdict and verdict["status"] == "asserted":
            answer, source = verdict["answer"], "openrouter"
        gold, edited = answer_aliases(questions[row["dataset"], row["source_id"]])
        status = (("correct" if matches_any(answer, gold) else "incorrect")
                  if answer is not None else row["secondary_status"])
        adopted = (matches_any(answer, edited)
                   if answer is not None and row["condition"] == "counterfactual" else None)
        group = counts[row["model_stage"], row["condition"]]
        group.update({"total": 1, status: 1, source: 1, "adopted": int(adopted is True)})
        if source != "deterministic":
            state = verdict["status"] if verdict else verifier.get("status", "not_attempted")
            group[f"verifier_{state}"] += 1
        details.append({**entry, "assisted_answer": answer, "assisted_status": status,
                        "assisted_answer_source": source, "assisted_adopted_edited_answer": adopted})
    report = {stage: {} for stage in MODELS}
    for (stage, condition), count in counts.items():
        answered = count["correct"] + count["incorrect"]
        report[stage][condition] = {"counts": dict(count),
                                    "factual_accuracy": ratio(count["correct"], answered),
                                    "extraction_coverage": ratio(answered, count["total"])}
        if condition == "counterfactual":
            report[stage][condition]["counterfactual_adoption"] = ratio(count["adopted"], answered)
    return report, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "validate", "assist"))
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-config", type=Path, default=Path("configs/c3_pilot.toml"))
    parser.add_argument("--judge-config", type=Path, default=Path("configs/openrouter_verifier.toml"))
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/openrouter_verifier.sqlite3"))
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--execute", action="store_true", help="enable billable calls after explicit approval")
    parser.add_argument("--max-new-calls", type=int)
    args = parser.parse_args()
    if args.execute and args.mode == "plan":
        parser.error("plan never makes calls")
    if args.mode == "validate" and not args.labels:
        parser.error("validation requires independent --labels")
    if args.output_dir.exists():
        parser.error("use a new output directory to preserve previous reports")

    config = tomllib.loads(args.judge_config.read_text())
    run = tomllib.loads(args.run_config.read_text())
    questions = read_jsonl(args.dataset or run["input"])
    by_stage = {stage: read_jsonl(args.input_dir / f"{stage}.jsonl") for stage in MODELS}
    deterministic, details = analyze_responses(questions, by_stage, run)
    by_question = {(row["dataset"], row["source_id"]): row for row in questions}
    indexed = add_review_ids(details, by_question)
    sample = sample_validation(indexed, config["validation_per_cell"], config["seed"])
    unresolved = [review_id for review_id, row in indexed.items()
                  if row["secondary_status"] in {"ambiguous", "unscorable"}]
    selected = unresolved if args.mode == "assist" else sample
    payloads = make_requests(indexed, selected, config)
    labels = validate_labels(read_jsonl(args.labels), sample, indexed) if args.mode == "validate" else None
    args.output_dir.mkdir(parents=True, exist_ok=False)
    summary = {"mode": args.mode, "execute_requested": args.execute,
               "frozen_run_kind": run["run_kind"], "input_sha256": deterministic["input_sha256"],
               "verifier_config": config, "prompt_version": PROMPT_VERSION,
               "secondary_version": VERSION, "deterministic_metrics": deterministic["checkpoints"]}
    if args.mode == "plan":
        worksheet = [{field: indexed[review_id][field] for field in
                      ("review_id", "question", "raw_output")}
                     | {"human_status": "pending", "human_answer": None, "human_uncertainty": None}
                     for review_id in sample]
        write_jsonl(args.output_dir / "validation_labels.template.jsonl", worksheet)
        validation_cost = estimate(len({digest(p) for p in payloads.values()}), config)
        assist_payloads = make_requests(indexed, unresolved, config)
        summary.update(eligible_responses=len(unresolved), input_too_large=len(unresolved) - len(assist_payloads),
                       validation_input_too_large=len(sample) - len(payloads),
                       validation_items=len(sample),
                       validation_strata=dict(Counter(
                           f'{indexed[i]["model_stage"]}/{indexed[i]["condition"]}/{validation_stratum(indexed[i])}'
                           for i in sample)), validation_estimate=validation_cost,
                       all_eligible_estimate=estimate(len({digest(p) for p in assist_payloads.values()}), config))
    else:
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        cache = VerifierCache(args.cache)
        try:
            outcomes, cost = verify_selected(indexed, selected, payloads, cache, config,
                                              execute=args.execute, max_new_calls=args.max_new_calls)
        finally:
            cache.close()
        summary["pre_run_estimate"] = cost
        if labels is not None:
            summary["human_validation"] = validation_report(labels, outcomes)
            write_jsonl(args.output_dir / "responses.jsonl", outcomes.values())
        else:
            summary["llm_assisted_metrics"], audited = assisted_report(indexed, outcomes, by_question)
            write_jsonl(args.output_dir / "responses.jsonl", audited)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote auxiliary {args.mode} report to {args.output_dir}")


if __name__ == "__main__":
    main()
