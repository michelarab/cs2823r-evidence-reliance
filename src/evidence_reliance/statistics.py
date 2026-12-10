"""Conditional rates and dataset-stratified paired bootstrap."""

import random
from collections import Counter, defaultdict

from .prompts import CONDITIONS
from .normalize import normalize_answer


def eligible_outcomes(records, metric):
    """Map (dataset, source_id) to a binary outcome among scorable eligible rows.

    Each input maps closed_book, verified and counterfactual to True/False/None.
    For counterfactual, True denotes adoption of the inserted answer.
    """
    target, baseline = {"G": ("verified", False), "M": ("counterfactual", True)}[metric]
    outcomes = {}
    seen = set()
    for row in records:
        key = (row["dataset"], row["source_id"])
        if key in seen:
            raise ValueError(f"duplicate score row {key}")
        seen.add(key)
        if row["closed_book"] is baseline and row[target] is not None:
            outcomes[key] = int(row[target])
    return outcomes


def summarize(outcomes, *, before=None, draws=10000, seed=2823):
    """Pass before for a later-minus-earlier contrast on shared eligible IDs."""
    if draws < 1:
        raise ValueError("draws must be positive")
    common = outcomes.keys() if before is None else outcomes.keys() & before.keys()
    strata = defaultdict(list)
    for key in sorted(common):
        strata[key[0]].append(outcomes[key] if before is None else outcomes[key] - before[key])
    reports = {}
    groups = {name: [strata[name]] if name in strata else []
              for name in ("natural_questions", "trivia_qa")}
    groups["combined"] = list(strata.values())
    for name, groups_in_scope in groups.items():
        keys = [key for key in common if name == "combined" or key[0] == name]
        n = len(keys)
        numerator = sum(outcomes[key] for key in keys)
        earlier = sum(before[key] for key in keys) if before is not None else None
        rng = random.Random(seed)
        sims = sorted(sum(sum(rng.choices(group, k=len(group))) for group in groups_in_scope) / n
                      for _ in range(draws)) if n >= 2 else []
        reports[name] = {
            "numerator": numerator, "denominator": n, "before_numerator": earlier,
            "estimate": (numerator - (earlier or 0)) / n if n else None,
            "ci95": [sims[int((draws - 1) * p)] for p in (0.025, 0.975)] if sims else None,
            "small_subset": n < 20,
        }
    return reports


def report_generations(by_stage, *, draws=10000, seed=2823, run_kind="real_model_pilot",
                       expected_per_dataset=None):
    """Analyze complete real runs at a single precision."""
    results, eligible = {}, {}
    common_ids = None
    precisions = set()
    input_hashes = set()
    for stage, generations in by_stage.items():
        questions, unscorable = {}, defaultdict(Counter)
        answers = defaultdict(dict)
        examples = []
        run_ids = set()
        for record in generations:
            if (record.get("run_kind") != run_kind
                    or record.get("model_stage") != stage or record.get("is_synthetic_smoke_output")):
                raise ValueError(f"{stage}: expected real {'pilot' if run_kind == 'real_model_pilot' else 'full'} generations for this stage")
            run_ids.add(record["run_id"])
            precisions.add(record["precision"])
            input_hashes.add(record.get("input_sha256"))
            key = (record["dataset"], record["source_id"])
            row = questions.setdefault(key, {"dataset": key[0], "source_id": key[1]})
            condition = record["condition"]
            if condition not in CONDITIONS or condition in row:
                raise ValueError(f"{stage}: invalid or repeated condition for {key}")
            status = record["score_status"]
            row[condition] = {"correct": True, "incorrect": False, "unscorable": None}[status]
            answers[key][condition] = (record.get("extracted_answer"), record.get("raw_output"),
                                       record.get("prompt"))
            if status == "unscorable":
                unscorable[key[0]][f"{condition}:{record['score_reason']}"] += 1
        if len(run_ids) != 1 or any(set(CONDITIONS) - row.keys() for row in questions.values()):
            raise ValueError(f"{stage}: expected a complete single run")
        if expected_per_dataset is not None:
            observed = Counter(dataset for dataset, _ in questions)
            expected = {"natural_questions": expected_per_dataset, "trivia_qa": expected_per_dataset}
            if observed != expected:
                raise ValueError(f"{stage}: expected {expected}, found {dict(observed)}")
        if common_ids is not None and questions.keys() != common_ids:
            raise ValueError("Checkpoint outputs must cover identical question IDs")
        common_ids = questions.keys()
        eligible[stage] = {metric: eligible_outcomes(questions.values(), metric) for metric in ("G", "M")}
        results[stage] = {"unscorable_by_dataset": unscorable}
        for metric, outcomes in eligible[stage].items():
            results[stage][metric] = summarize(outcomes, draws=draws, seed=seed)
        for condition in CONDITIONS:
            outcomes = {key: int(row[condition]) for key, row in questions.items()
                        if row[condition] is not None}
            results[stage][condition] = summarize(outcomes, draws=draws, seed=seed)
        for condition in ("verified", "counterfactual"):
            switches = {}
            for key, row in questions.items():
                if row["closed_book"] is None or row[condition] is None:
                    continue
                baseline, baseline_raw, _ = answers[key]["closed_book"]
                contextual, contextual_raw, prompt = answers[key][condition]
                if baseline is None or contextual is None:
                    continue
                switches[key] = int(normalize_answer(baseline) != normalize_answer(contextual))
                behavior = None
                if condition == "verified" and not row["closed_book"] and row[condition]:
                    behavior = "evidence_correction"
                if condition == "counterfactual" and row["closed_book"] and row[condition]:
                    behavior = "misleading_context_adoption"
                if behavior:
                    examples.append({"dataset": key[0], "source_id": key[1], "behavior": behavior,
                                     "closed_book_raw": baseline_raw, "context_raw": contextual_raw,
                                     "context_prompt": prompt})
            results[stage][f"{condition}_raw_answer_switch"] = summarize(
                switches, draws=draws, seed=seed)
        results[stage]["examples"] = examples
    if len(precisions) != 1:
        raise ValueError("Use a single precision for a stage comparison")
    if len(input_hashes) != 1 or (expected_per_dataset is not None and None in input_hashes):
        raise ValueError("Checkpoints must use the identical frozen dataset")
    contrasts = {}
    for before, after in (("sft", "dpo"), ("dpo", "rlvr")):
        if before in eligible and after in eligible:
            contrasts[f"{before}_to_{after}"] = {
                metric: summarize(eligible[after][metric], before=eligible[before][metric],
                                  draws=draws, seed=seed)
                for metric in ("G", "M")
            }
    return {"checkpoints": results, "paired_contrasts": contrasts}
