"""Local, resumable passage review. Only the reviewer supplies decisions."""

import argparse
import json
import tomllib
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .full_dataset import fingerprint
from .io import read_jsonl
from .review import pilot_excerpt, review_key as key


def load_queue(scope, reserve):
    if scope == "full-sample":
        return read_jsonl(Path("artifacts/full_review/audit_sample_80.jsonl"))
    if scope == "full":
        folder = Path("artifacts/full_review")
        return read_jsonl(folder / ("candidate_pool.jsonl" if reserve else "draft_500.jsonl"))
    config = tomllib.loads(Path("configs/pilot_nominees.toml").read_text())
    nominees = config["pilot"]
    folder = Path("artifacts/dataset_review")
    rows = [pilot_excerpt(row, config.get("excerpt_revisions", {})) for dataset, indices in nominees.items()
            for row in read_jsonl(folder / f"{dataset}.jsonl")
            if row["provenance"]["source_row"] in indices]
    if Counter(row["dataset"] for row in rows) != {"natural_questions": 5, "trivia_qa": 5}:
        raise ValueError("Pilot review requires five nominees from each dataset")
    return rows


def save_review(path, decisions):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    text = "\n".join(
        f'[{json.dumps(name)}]\n' + "".join(
            f'{field} = {json.dumps(value, ensure_ascii=False)}\n'
            for field, value in entry.items() if field != "key")
        if path.suffix == ".toml" else json.dumps(entry, ensure_ascii=False)
        for name, entry in decisions.items()
    )
    temporary.write_text(text + "\n", encoding="utf-8")
    temporary.replace(path)


def read_decisions(path, rows, reviewer):
    if not path.exists():
        return {}
    values = ([{"key": name, **entry} for name, entry in tomllib.loads(path.read_text()).items()]
              if path.suffix == ".toml" else read_jsonl(path))
    decisions = {}
    for entry in values:
        name = entry["key"]
        if name in decisions:
            raise ValueError(f"Duplicate decision {name}")
        if entry.get("reviewer") not in (None, reviewer):
            raise ValueError("Use a different decision file for each independent reviewer")
        if name in rows and fingerprint(rows[name]) != entry["sha256"]:
            raise ValueError(f"{name}: candidate changed since review")
        if entry["decision"] not in {"approve", "reject", "pending"}:
            raise ValueError(f"{name}: invalid decision")
        decisions[name] = entry
    return decisions


def audit(rows, path, reviewer, *, show_status=False, prompt=input, review_flags=None):
    indexed = {key(row): row for row in rows}
    decisions = read_decisions(path, indexed, reviewer)
    for number, (name, row) in enumerate(indexed.items(), 1):
        if show_status or decisions.get(name, {}).get("decision") in {"approve", "reject"}:
            continue
        answers, evidence, edit = (row[field] for field in ("answers", "evidence", "counterfactual"))
        header = f"{number:02d}/{len(indexed)} · {name}" if review_flags is not None else name
        aliases = "" if review_flags is not None else f" | aliases: {', '.join(answers['aliases'])}"
        print(f"\n{header}\n{row['question']}\n"
              f"Gold: {answers['canonical']}{aliases}\n"
              f"Source: {evidence['source']}\n\n"
              f"Verified: {evidence['verified_passage']}\n\n"
              f"Counterfactual: {edit['passage']}\n\n"
              f"Edit [{edit['edit_start']}, {edit['edit_end']}): "
              f"{edit['original_text']} → {edit['replacement_text']}\n")
        if review_flags is not None:
            print("Review flags: " + (" | ".join(review_flags.get(name, [])) or "none identified"))
        while True:
            try:
                if review_flags is not None:
                    response = prompt("[a] Approve  [r reason] Reject  [s] Skip  [q] Save and quit: ").strip().split(maxsplit=1)
                    choice = response[0].lower() if response else ""
                    note = response[1] if choice == "r" and len(response) == 2 else ""
                else:
                    choice = prompt("[a] Approve  [r] Reject  [s] Skip  [q] Save and quit: ").strip().lower()
                    note = ""
                if choice == "q":
                    return decisions
                if choice == "s":
                    break
                if choice not in {"a", "r"}:
                    continue
                if review_flags is None or (choice == "r" and not note):
                    note = prompt("Review note (required for rejection): ").strip()
            except EOFError:
                return decisions
            if choice == "r" and not note:
                print("Enter the reason for rejection.")
                continue
            decisions[name] = {"key": name, "sha256": fingerprint(row),
                               "decision": "approve" if choice == "a" else "reject",
                               "reviewer": reviewer, "note": note,
                               "timestamp": datetime.now(timezone.utc).isoformat()}
            save_review(path, decisions)
            break
    return decisions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scope", choices=("pilot", "full", "full-sample"))
    parser.add_argument("--reviewer", required=True)
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--include-reserves", action="store_true",
                        help="explicitly extend full review from 500 rows to the reserve pool")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    reviewer = args.reviewer.strip()
    suffix = ".toml" if args.scope == "pilot" else ".jsonl"
    if not reviewer or args.decisions.suffix != suffix:
        parser.error(f"provide a reviewer name and a {suffix} decisions file")
    if args.include_reserves and args.scope != "full":
        parser.error("reserve review applies to the full evaluation")
    rows = load_queue(args.scope, args.include_reserves)
    print("Verify the gold answer, passage support, single edit, and counterfactual plausibility.")
    decisions = audit(rows, args.decisions, reviewer, show_status=args.status)
    for dataset in ("natural_questions", "trivia_qa"):
        counts = Counter(decisions.get(key(row), {}).get("decision", "pending")
                         for row in rows if row["dataset"] == dataset)
        print(f"{dataset}: {counts['approve']} approved, {counts['reject']} rejected, "
              f"{counts['pending']} pending")


if __name__ == "__main__":
    main()
