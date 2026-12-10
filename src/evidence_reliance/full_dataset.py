"""Compile the full review queue and freeze explicit human approvals."""

import argparse
import hashlib
import json
import tomllib
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .candidates import mentions
from .io import read_jsonl, write_jsonl
from .normalize import normalize_answer
from .prepare import _rank
from .validate import require_valid


def key(row):
    return f"{row['dataset']}/{row['source_id']}"


def fingerprint(row):
    return hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()


def check_candidate(row, protocol):
    cfg = protocol["datasets"][row["dataset"]]
    meta, evidence, edit = (row[name] for name in ("provenance", "evidence", "counterfactual"))
    if (row["schema_version"] != "1.1" or row.get("fixture_only")
            or meta["source_revision"] != cfg["revision"]
            or meta["dataset_id"] != cfg["dataset_id"]
            or meta["configuration"] != cfg["configuration"]
            or meta["shard_sha256"] != cfg["shards"].get(meta["shard"])):
        raise ValueError(f"{key(row)}: incompatible provenance")
    passage = evidence["verified_passage"]
    aliases = [row["answers"]["canonical"], *row["answers"]["aliases"]]
    if mentions(edit["passage"], aliases):
        return "gold_alias_survives"
    if mentions(row["question"], aliases):
        return "gold_alias_in_question"
    if mentions(row["question"], [edit["substituted_answer"]]):
        return "replacement_in_question"
    if row["dataset"] == "natural_questions":
        start, end = meta["window_start_char"], meta["window_end_char"]
        if (evidence["source_passage"][start:end] != passage
                or start + edit["edit_start"] != meta["short_start_char"]
                or start + edit["edit_end"] != meta["short_end_char"]):
            raise ValueError(f"{key(row)}: edit does not match the source annotation")
    return None


def compile_queue(screen_dir, review_dir, protocol, nominees, output, exclusions):
    sources = sorted(screen_dir.glob("*/*.quality.json"))
    observed = {(json.loads(p.read_text())["source"]["dataset_id"],
                 json.loads(p.read_text())["source"]["shard"]) for p in sources}
    expected = {(config["dataset_id"], shard) for config in protocol["datasets"].values()
                for shard in config["shards"]}
    if observed != expected or len(sources) != len(expected):
        raise ValueError("Expected exactly one screening report for every pinned validation shard")
    reports = [json.loads(path.read_text()) for path in sources]
    pool = [row for path in sources for row in read_jsonl(path.with_name(
        path.name.replace(".quality.json", ".jsonl")))]
    require_valid(pool)
    if not exclusions.keys() <= {key(row) for row in pool}:
        raise ValueError("A manual exclusion is missing from the upstream candidate pool")
    pilot_keys = {key(row) for dataset, indices in nominees.items()
                  for row in read_jsonl(review_dir / f"{dataset}.jsonl")
                  if row["provenance"]["source_row"] in indices}
    seen_questions = set()
    counts = Counter()
    queue = []
    for row in sorted(pool, key=lambda r: (_rank(r, protocol["seed"]), key(r))):
        identity = normalize_answer(row["question"])
        if key(row) in pilot_keys:
            counts[(row["dataset"], "pilot_holdout")] += 1
            seen_questions.add(identity)
    for row in sorted(pool, key=lambda r: (_rank(r, protocol["seed"]), key(r))):
        if key(row) in pilot_keys:
            continue
        identity = normalize_answer(row["question"])
        reason = check_candidate(row, protocol)
        if reason is None and key(row) in exclusions:
            reason = "passage_spot_check_exclusion"
        if reason is None and identity in seen_questions:
            reason = "duplicate_question"
        if reason:
            counts[(row["dataset"], reason)] += 1
            continue
        seen_questions.add(identity)
        queue.append(row)
    n = protocol["questions_per_dataset"]
    draft, reviews = [], []
    dataset_counts = {}
    for dataset in protocol["datasets"]:
        items = [r for r in queue if r["dataset"] == dataset]
        if len(items) < n:
            raise ValueError(f"{dataset}: only {len(items)} candidates for {n} slots")
        draft.extend(items[:n])
        reviews.extend({"key": key(row), "sha256": fingerprint(row), "decision": "pending",
                        "tier": "draft" if index < n else "reserve"}
                       for index, row in enumerate(items))
        dataset_counts[dataset] = {"review_pool": len(items), "draft": n, "reserve": len(items) - n,
                                   "excluded": {reason: count for (ds, reason), count in counts.items()
                                                if ds == dataset},
                                   "answer_types_draft": dict(Counter(
                                       item["answers"]["type"] for item in items[:n]))}
    require_valid(draft)
    write_jsonl(output / "candidate_pool.jsonl", queue)
    write_jsonl(output / "draft_500.jsonl", draft)
    write_jsonl(output / "decisions.template.jsonl", reviews)
    (output / "quality_report.json").write_text(json.dumps(
        {"human_approved": 0, "datasets": dataset_counts, "screening_reports": reports,
         "passage_spot_check_exclusions": exclusions},
        indent=2) + "\n")
    for dataset in protocol["datasets"]:
        items = [r for r in queue if r["dataset"] == dataset]
        for start in range(0, len(items), 50):
            lines = [f"# {dataset} · review ranks {start + 1}–{min(start + 50, len(items))}", ""]
            for rank, row in enumerate(items[start:start + 50], start + 1):
                edit = row["counterfactual"]
                lines += [f"## {rank}. {key(row)}", "", row["question"], "",
                          f"**Verified answer** {row['answers']['canonical']}", "",
                          row["evidence"]["verified_passage"], "",
                          "**Counterfactual passage**", "", edit["passage"], "",
                          f"**Edit** {edit['original_text']} → {edit['replacement_text']} "
                          f"[{edit['edit_start']}, {edit['edit_end']})", "",
                          f"**Source** {row['evidence']['source']}", ""]
            (output / f"{dataset}-{start // 50 + 1:02d}.md").write_text("\n".join(lines), encoding="utf-8")
    return dataset_counts


def freeze(queue, decisions, protocol, reviewer, output, *, draft_keys=None,
           allow_reserves=False):
    by_key = {key(row): row for row in queue}
    decisions_by_key = {}
    for decision in decisions:
        name = decision["key"]
        if name not in by_key or name in decisions_by_key:
            raise ValueError(f"Unknown or duplicate decision {name}")
        if decision["sha256"] != fingerprint(by_key[name]):
            raise ValueError(f"{name}: candidate changed after review")
        if decision["decision"] not in {"approve", "reject", "pending"}:
            raise ValueError(f"{name}: invalid decision")
        if decision.get("reviewer") not in (None, reviewer.strip()):
            raise ValueError(f"{name}: decision belongs to a different reviewer")
        decisions_by_key[name] = decision["decision"]
    if not reviewer.strip():
        raise ValueError("A reviewer identity is required")
    chosen = []
    n = protocol["questions_per_dataset"]
    stamp = datetime.now(timezone.utc).isoformat()
    for dataset in protocol["datasets"]:
        rows = [r for r in queue if r["dataset"] == dataset
                and decisions_by_key.get(key(r)) == "approve"]
        if len(rows) < n:
            raise ValueError(f"{dataset}: {len(rows)} approvals, {n} required")
        for row in rows[:n]:
            reason = check_candidate(row, protocol)
            if reason:
                raise ValueError(f"{key(row)}: {reason}")
            edit = dict(row["counterfactual"], review_status="approved",
                        reviewed_by=reviewer.strip(), reviewed_at=stamp)
            chosen.append(dict(row, counterfactual=edit))
    require_valid(chosen, production=True, expected_per_dataset=n)
    chosen_keys = {key(row) for row in chosen}
    replacements = sorted(chosen_keys - draft_keys) if draft_keys is not None else []
    if replacements:
        print("Draft rows omitted: " + ", ".join(sorted(draft_keys - chosen_keys)))
        print("Approved reserve rows selected: " + ", ".join(replacements))
        if not allow_reserves:
            raise ValueError("Re-run with --use-approved-reserves to authorize the listed substitutions")
    if output.exists():
        raise ValueError(f"{output} already exists")
    write_jsonl(output, chosen)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=Path("configs/protocol.toml"))
    parser.add_argument("--screen-dir", type=Path, default=Path("data/interim/full_screen"))
    parser.add_argument("--review-dir", type=Path, default=Path("artifacts/dataset_review"))
    parser.add_argument("--exclusions", type=Path, default=Path("configs/full_review_exclusions.toml"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/full_review"))
    parser.add_argument("--decisions", type=Path)
    parser.add_argument("--reviewer", default="")
    parser.add_argument("--use-approved-reserves", action="store_true")
    parser.add_argument("--evaluation", type=Path, default=Path("data/processed/evaluation.jsonl"))
    args = parser.parse_args()
    protocol = tomllib.loads(args.protocol.read_text())
    if args.decisions:
        freeze(read_jsonl(args.output_dir / "candidate_pool.jsonl"), read_jsonl(args.decisions),
               protocol, args.reviewer, args.evaluation,
               draft_keys={key(row) for row in read_jsonl(args.output_dir / "draft_500.jsonl")},
               allow_reserves=args.use_approved_reserves)
    else:
        nominees = tomllib.loads(Path("configs/pilot_nominees.toml").read_text())["pilot"]
        exclusions = tomllib.loads(args.exclusions.read_text())["excluded"]
        print(json.dumps(compile_queue(args.screen_dir, args.review_dir, protocol, nominees,
                                      args.output_dir, exclusions), indent=2))


if __name__ == "__main__":
    main()
