"""Verify disjoint, explicitly reviewed question pools for the QLoRA proposal."""

import argparse
import json
import tomllib
from collections import Counter, defaultdict
from pathlib import Path

from .candidates import mentions
from .io import read_jsonl
from .normalize import normalize_answer
from .validate import require_valid


def document_keys(row):
    provenance = row["provenance"]
    keys = set()
    for field in ("document_title", "document_url", "document_filename"):
        if value := provenance.get(field):
            keys.add((field, normalize_answer(value)))
    if not keys:
        raise ValueError(f"{row['source_id']}: missing article provenance")
    return keys


def check_overlap(partitions, threshold):
    ids, documents = {}, {}
    word_index = defaultdict(set)
    questions = []
    for partition, rows in partitions.items():
        for row in rows:
            identity = (row["dataset"], row["source_id"])
            words = set(normalize_answer(row["question"]).split())
            if not words:
                raise ValueError(f"{identity}: empty question")
            if identity in ids:
                raise ValueError(f"{identity}: repeated source ID in {ids[identity]} and {partition}")
            ids[identity] = partition
            for document in document_keys(row):
                previous = documents.setdefault(document, partition)
                if previous != partition and {previous, partition} != {"pilot", "evaluation"}:
                    raise ValueError(f"{identity}: shared source article in {previous} and {partition}")
            possible = set().union(*(word_index[word] for word in words))
            for index in sorted(possible):
                previous, other_id, other_words = questions[index]
                overlaps = len(words & other_words) / len(words | other_words) >= threshold
                if overlaps and {previous, partition} != {"pilot", "evaluation"} and (
                        previous != partition or words == other_words):
                    raise ValueError(f"{identity}: question overlaps {other_id} ({previous})")
            for word in words:
                word_index[word].add(len(questions))
            questions.append((partition, identity, words))


def validate_training_pool(rows, config, expected):
    require_valid(rows, expected_split="train")
    for row in rows:
        source, edit = row["provenance"], row["counterfactual"]
        spec = config[row["dataset"]]
        if (row["schema_version"] != "1.1" or row["split"] != "train" or source.get("dataset_id") != spec["id"]
                or source.get("configuration") != spec["configuration"]
                or source.get("source_revision") != spec["revision"]
                or row["dataset_version"] != spec["revision"]):
            raise ValueError(f"{row['source_id']}: expected pinned official training-split provenance")
        if not (edit.get("review_status") == "approved" and edit.get("reviewed_by")
                and edit.get("reviewed_at")):
            raise ValueError(f"{row['source_id']}: training item needs human review")
        original = row["evidence"]["verified_passage"]
        start, end = edit.get("edit_start"), edit.get("edit_end")
        if not (type(start) is int and type(end) is int and 0 <= start < end <= len(original)
                and original[start:end] == edit["original_text"]
                and edit["passage"] == original[:start] + edit["replacement_text"] + original[end:]):
            raise ValueError(f"{row['source_id']}: invalid training edit offsets")
        gold = [row["answers"]["canonical"], *row["answers"]["aliases"]]
        if (mentions(edit["passage"], gold) or mentions(row["question"], gold)
                or mentions(row["question"], [edit["substituted_answer"]])):
            raise ValueError(f"{row['source_id']}: answer leakage in training item")
    counts = Counter(row["dataset"] for row in rows)
    if counts != {"natural_questions": expected, "trivia_qa": expected}:
        raise ValueError(f"Expected {expected} per dataset, found {dict(counts)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/qlora_experiment.toml"))
    for split in ("train", "dev", "pilot", "evaluation"):
        parser.add_argument(f"--{split}", type=Path, required=True)
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text())["data"]
    held_out = {"pilot": read_jsonl(args.pilot), "evaluation": read_jsonl(args.evaluation)}
    require_valid(held_out["pilot"], production=True, expected_per_dataset=5)
    require_valid(held_out["evaluation"], production=True, expected_per_dataset=250)
    training = {name: read_jsonl(getattr(args, name)) for name in ("train", "dev")}
    for name, rows in training.items():
        validate_training_pool(rows, config, config[f"{name}_questions_per_dataset"])
    check_overlap({**held_out, **training}, config["question_token_jaccard_exclusion"])
    print(json.dumps({"status": "review_and_overlap_checks_passed",
                      "question_counts": {k: len(v) for k, v in (held_out | training).items()}}))


if __name__ == "__main__":
    main()
