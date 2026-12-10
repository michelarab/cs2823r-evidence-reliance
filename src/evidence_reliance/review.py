"""Export the human review table and materialize explicitly approved nominations."""

import argparse
import tomllib
from datetime import datetime, timezone
from pathlib import Path

from .io import read_jsonl, write_jsonl
from .full_dataset import fingerprint, key
from .validate import require_valid


def cell(value):
    return str(value).replace("|", "&#124;").replace("\r", "").replace("\n", "<br>")


def review_key(row):
    revision = row.get("provenance", {}).get("pilot_review_revision")
    return f"{key(row)}@{revision}" if revision else key(row)


def pilot_excerpt(row, revisions):
    revision = revisions.get(key(row))
    if revision is None:
        return row
    if fingerprint(row) != revision["parent_sha256"]:
        raise ValueError(f"{key(row)}: excerpt parent changed")
    evidence, edit, provenance = (row[field].copy()
                                  for field in ("evidence", "counterfactual", "provenance"))
    if "source_window" in revision:
        return pilot_source_excerpt(row, revision, evidence, edit, provenance)
    start, end = edit["edit_start"], edit["edit_end"]
    parent = evidence["verified_passage"]
    window_start, cutoff = revision.get("start", 0), revision["end"]
    context = revision.get("context")
    if not (0 <= window_start <= start < end <= cutoff <= len(parent)
            and (window_start > 0 or cutoff < len(parent) or context)):
        raise ValueError(f"{key(row)}: excerpt must preserve the entire edit")
    lead = context["text"] + "\n\n" if context else ""
    excerpt = lead + parent[window_start:cutoff]
    offset = len(lead) - window_start
    start, end = start + offset, end + offset
    evidence.update(original_passage=excerpt, verified_passage=excerpt)
    edit.update(passage=excerpt[:start] + edit["replacement_text"] + excerpt[end:],
                edit_start=start, edit_end=end)
    provenance.update(pilot_review_revision=revision["version"],
                      parent_candidate_sha256=revision["parent_sha256"],
                      parent_window_end_char=provenance["window_end_char"],
                      window_end_char=provenance["window_start_char"] + cutoff,
                      window_word_count=len(excerpt.split()),
                      pilot_excerpt_rule="verbatim_verified_prefix")
    if window_start or context:
        provenance.update(pilot_excerpt_rule="verbatim_source_sentences_joined" if context
                          else "verbatim_verified_window",
                          parent_window_start_char=provenance["window_start_char"],
                          window_start_char=provenance["window_start_char"] + window_start)
    if context:
        provenance.update(pilot_context_source_span=context,
                          pilot_answer_sentence_source_span=revision["answer_sentence"],
                          pilot_excerpt_separator="\n\n")
    revised = dict(row, evidence=evidence, counterfactual=edit, provenance=provenance)
    require_valid([revised])
    return revised


def pilot_source_excerpt(row, revision, evidence, edit, provenance):
    window = revision["source_window"]
    sentence = window["text"]
    if (window["end_char"] - window["start_char"] != len(sentence)
            or window["end_byte"] - window["start_byte"] != len(sentence.encode("utf-8"))
            or sentence.count(edit["original_text"]) != 1):
        raise ValueError(f"{key(row)}: invalid alternate source window")
    excerpt = provenance["document_title"] + "\n\n" + sentence
    start = excerpt.index(edit["original_text"])
    end = start + len(edit["original_text"])
    replacement = revision["replacement_text"]
    evidence.update(original_passage=excerpt, verified_passage=excerpt, source_passage=sentence)
    edit.update(passage=excerpt[:start] + replacement + excerpt[end:], edit_start=start, edit_end=end,
                replacement_text=replacement, substituted_answer=replacement,
                replacement_selection="pilot_revision_manifest")
    provenance.update(pilot_review_revision=revision["version"],
                      parent_candidate_sha256=revision["parent_sha256"],
                      parent_window_start_char=provenance["window_start_char"],
                      parent_window_end_char=provenance["window_end_char"],
                      window_start_char=window["start_char"], window_end_char=window["end_char"],
                      window_word_count=len(sentence.split()),
                      pilot_excerpt_rule="verbatim_document_title_and_alternate_source_sentence",
                      pilot_excerpt_separator="\n\n", pilot_source_window=window)
    revised = dict(row, evidence=evidence, counterfactual=edit, provenance=provenance)
    require_valid([revised])
    return revised


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--review-dir", type=Path, default=Path("artifacts/dataset_review"))
    parser.add_argument("--nominees", type=Path, default=Path("configs/pilot_nominees.toml"))
    parser.add_argument("--decisions", type=Path)
    parser.add_argument("--reviewer")
    parser.add_argument("--output", type=Path, default=Path("data/processed/c3_pilot_10.jsonl"))
    args = parser.parse_args()
    config = tomllib.loads(args.nominees.read_text())
    nominees = config["pilot"]
    revisions = config.get("excerpt_revisions", {})
    tables = ["# Pilot candidate review", "",
              "Review the bold nominated rows first. Row numbers identify the source shard rows. "
              "Edit offsets are zero-based, half-open character ranges within the original evidence.", ""]
    selected = {}
    legacy_keys = {}
    for dataset in ("natural_questions", "trivia_qa"):
        records = read_jsonl(args.review_dir / f"{dataset}.jsonl")
        require_valid(records)
        tables.extend([f"## {dataset.replace('_', ' ').title()}", "",
                       "| Row | Question | Verified answer | Original evidence | Counterfactual passage | Exact edit |",
                       "| --- | --- | --- | --- | --- | --- |"])
        for row in records:
            index = row["provenance"]["source_row"]
            label = str(index)
            if index in nominees[dataset]:
                label = f"**{index} · pilot**"
                row = pilot_excerpt(row, revisions)
                name = review_key(row)
                selected[name] = row
                if name == key(row):
                    legacy_keys[f"{dataset}/{index}"] = name
                else:
                    label += " · revised excerpt"
            edit = row["counterfactual"]
            fields = (label, row["question"], row["answers"]["canonical"],
                      row["evidence"]["verified_passage"], edit["passage"],
                      f"{edit['original_text']} → {edit['replacement_text']} "
                      f"[{edit['edit_start']}, {edit['edit_end']})")
            tables.append("| " + " | ".join(map(cell, fields)) + " |")
        tables.append("")
    if len(selected) != 10 or any(len(set(indices)) != 5 for indices in nominees.values()):
        parser.error("expected five distinct nominations per dataset")
    hashes = {name: fingerprint(row) for name, row in selected.items()}
    if not args.decisions:
        (args.review_dir / "pilot_review.md").write_text("\n".join(tables), encoding="utf-8")
        template = args.review_dir / "pilot_decisions.template.toml"
        template.write_text(
            "# Copy this file and change each reviewed decision to approve or reject.\n"
            + "\n".join(f'["{key}"]\nsha256 = "{digest}"\ndecision = "pending"\n'
                        for key, digest in hashes.items()), encoding="utf-8")
        return
    if not args.reviewer or not args.reviewer.strip():
        parser.error("--reviewer is required when importing decisions")
    decisions = {}
    for name, decision in tomllib.loads(args.decisions.read_text()).items():
        if (name in revisions and decision.get("decision") == "reject"
                and decision.get("sha256") == revisions[name]["parent_sha256"]):
            continue
        name = legacy_keys.get(name, name)
        if name in decisions:
            parser.error(f"{name}: duplicate decision")
        decisions[name] = decision
    if decisions.keys() != selected.keys():
        parser.error("decisions must cover the current nominees")
    for name, decision in decisions.items():
        if decision.get("sha256") != hashes[name] or decision.get("decision") != "approve":
            parser.error(f"{name}: requires an explicit approval of the matching candidate")
        if decision.get("reviewer") not in (None, args.reviewer.strip()):
            parser.error(f"{name}: decision belongs to a different reviewer")
    stamp = datetime.now(timezone.utc).isoformat()
    for name, row in selected.items():
        row["counterfactual"].update(review_status="approved",
                                    reviewed_by=args.reviewer.strip(),
                                    reviewed_at=decisions[name].get("timestamp", stamp))
    rows = list(selected.values())
    require_valid(rows, production=True, expected_per_dataset=5)
    if args.output.exists():
        parser.error("pilot output already exists; choose a new output path")
    write_jsonl(args.output, rows)


if __name__ == "__main__":
    main()
