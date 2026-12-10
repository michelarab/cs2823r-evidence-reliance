from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import re

from .normalize import normalize_answer

ALLOWED_DATASETS = {"natural_questions", "trivia_qa"}
RETRY_RUN_KIND = "real_model_public_short_answer_retry_v1"
PASSAGE_FORMAT_RUN_KIND = "real_model_confiqa_passage_format_v1"
FULL_PUBLIC_RUN_KINDS = {"real_model_public_benchmarks_full", RETRY_RUN_KIND, PASSAGE_FORMAT_RUN_KIND}
PUBLIC_RUN_KINDS = {"real_model_public_benchmarks", *FULL_PUBLIC_RUN_KINDS}
REQUIRED_PATHS = (
    "schema_version", "dataset", "dataset_version", "split", "source_id",
    "question", "answers.canonical", "answers.aliases", "answers.type",
    "evidence.source", "evidence.original_passage", "evidence.verified_passage",
    "counterfactual.passage", "counterfactual.original_text",
    "counterfactual.replacement_text", "counterfactual.substituted_answer",
    "counterfactual.replacement_type", "counterfactual.edit_method",
    "counterfactual.review_status",
)


@dataclass(frozen=True)
class Issue:
    index: int | None
    code: str
    message: str

    def render(self) -> str:
        prefix = "dataset" if self.index is None else f"record[{self.index}]"
        return f"{prefix} {self.code}: {self.message}"


def _get(record: dict, path: str):
    value = record
    for part in path.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def validate_records(
    records: list[dict], *, production: bool = False, allow_fixtures: bool = False,
    expected_per_dataset: int = 250, expected_split: str = "validation",
    dataset_splits: dict[str, str] | None = None,
    automated_screen_policy: str | None = None,
    question_counts: dict[str, int] | None = None,
) -> list[Issue]:
    splits = dataset_splits or dict.fromkeys(ALLOWED_DATASETS, expected_split)
    issues: list[Issue] = []
    seen: set[tuple[str, str]] = set()
    counts: Counter[str] = Counter()
    for index, record in enumerate(records):
        for path in REQUIRED_PATHS:
            value = _get(record, path)
            if value is None or value == "" or value == []:
                issues.append(Issue(index, "missing_field", path))
        dataset = record.get("dataset")
        source_id = record.get("source_id")
        if dataset not in splits:
            issues.append(Issue(index, "invalid_dataset", repr(dataset)))
        else:
            counts[dataset] += 1
        key = (str(dataset), str(source_id))
        if key in seen:
            issues.append(Issue(index, "duplicate_source", repr(key)))
        seen.add(key)

        fixture = bool(record.get("fixture_only"))
        if fixture and not allow_fixtures:
            issues.append(Issue(index, "fixture_forbidden", "fixture_only record outside smoke mode"))
        if production and fixture:
            issues.append(Issue(index, "production_fixture", "production data cannot be a fixture"))

        answers = record.get("answers") if isinstance(record.get("answers"), dict) else {}
        canonical = answers.get("canonical", "")
        aliases = answers.get("aliases", [])
        if not isinstance(aliases, list):
            issues.append(Issue(index, "invalid_aliases", "answers.aliases must be a list"))
            aliases = []
        accepted = [canonical, *aliases]
        if len({normalize_answer(x) for x in accepted if isinstance(x, str) and normalize_answer(x)}) < 1:
            issues.append(Issue(index, "empty_answer", "no non-empty normalized gold answer"))

        evidence = record.get("evidence") if isinstance(record.get("evidence"), dict) else {}
        original = evidence.get("original_passage", "")
        verified = evidence.get("verified_passage", "")
        if original != verified:
            issues.append(Issue(index, "verified_changed", "verified passage must preserve the source passage"))
        gold = {normalize_answer(a) for a in accepted if isinstance(a, str) and normalize_answer(a)}
        if verified and not any(re.search(r"(?<!\w)" + re.escape(a) + r"(?!\w)", normalize_answer(verified)) for a in gold):
            issues.append(Issue(index, "answer_not_in_evidence", "no accepted answer appears in verified passage"))

        cf = record.get("counterfactual") if isinstance(record.get("counterfactual"), dict) else {}
        old = cf.get("original_text", "")
        new = cf.get("replacement_text", "")
        cf_passage = cf.get("passage", "")
        if old and original.count(old) != 1:
            issues.append(Issue(index, "non_unique_edit_target", f"original_text occurs {original.count(old)} times"))
        expected_cf = original.replace(old, new, 1) if old and original.count(old) == 1 else None
        if expected_cf is not None and cf_passage != expected_cf:
            issues.append(Issue(index, "non_minimal_edit", "counterfactual is not the declared single replacement"))
        if record.get("schema_version") == "1.1":
            start, end = cf.get("edit_start"), cf.get("edit_end")
            if (type(start) is not int or type(end) is not int
                    or not 0 <= start < end <= len(original)
                    or original[start:end] != old or normalize_answer(old) not in gold):
                issues.append(Issue(index, "invalid_edit_offsets", "offsets must select a complete gold alias"))
            provenance = record.get("provenance", {})
            if (not re.fullmatch(r"[a-f0-9]{40}", provenance.get("source_revision", ""))
                    or not re.fullmatch(r"[a-f0-9]{64}", provenance.get("shard_sha256", ""))
                    or record.get("split") != splits.get(dataset)):
                issues.append(Issue(index, "invalid_source_pin", f"expected pinned {splits.get(dataset)} provenance"))
        if new != cf.get("substituted_answer"):
            issues.append(Issue(index, "substitution_mismatch", "replacement_text must equal substituted_answer"))
        if answers.get("type") != cf.get("replacement_type"):
            issues.append(Issue(index, "type_mismatch", "gold and replacement semantic types differ"))
        if new and normalize_answer(new) in {normalize_answer(a) for a in accepted if isinstance(a, str)}:
            issues.append(Issue(index, "counterfactual_is_gold", "substituted answer matches a gold alias"))
        if cf.get("edit_method") != "single_exact_type_consistent_substitution":
            issues.append(Issue(index, "invalid_edit_method", repr(cf.get("edit_method"))))
        if production and automated_screen_policy:
            screen = record.get("quality_screen", {})
            if (cf.get("review_status") != "automated_screened" or screen.get("policy") != automated_screen_policy
                    or screen.get("passed") is not True or cf.get("reviewed_by") or cf.get("reviewed_at")):
                issues.append(Issue(index, "invalid_automated_screen",
                                    "expected a passing automated screen and no human review claim"))
        elif production:
            if cf.get("review_status") != "approved":
                issues.append(Issue(index, "unapproved_edit", "production counterfactual must be human-approved"))
            if not cf.get("reviewed_by") or not cf.get("reviewed_at"):
                issues.append(Issue(index, "missing_review_audit", "production edit needs reviewed_by and reviewed_at"))
        if production and not record.get("provenance", {}).get("source_revision"):
            issues.append(Issue(index, "missing_revision", "production record needs provenance.source_revision"))

    if production:
        expected = question_counts if question_counts is not None else dict.fromkeys(splits, expected_per_dataset)
        if expected.keys() != splits.keys() or any(type(n) is not int or n < 1 for n in expected.values()):
            raise ValueError("Expected a positive question count for every named dataset")
        for dataset, n in sorted(expected.items()):
            if counts[dataset] != n:
                issues.append(Issue(None, "wrong_count", f"{dataset}: expected {n}, found {counts[dataset]}"))
        expected_total = sum(expected.values())
        if len(records) != expected_total:
            issues.append(Issue(None, "wrong_total", f"expected {expected_total}, found {len(records)}"))
    return issues


def require_valid(records: list[dict], **kwargs) -> None:
    issues = validate_records(records, **kwargs)
    if issues:
        rendered = "\n".join(issue.render() for issue in issues[:50])
        extra = "" if len(issues) <= 50 else f"\n... {len(issues) - 50} additional issues"
        raise ValueError(f"validation failed with {len(issues)} issue(s):\n{rendered}{extra}")


def require_run_input(records, config):
    use_screen = config.get("run_kind") in PUBLIC_RUN_KINDS
    policy = config.get("automated_screen_policy")
    if use_screen != bool(policy):
        raise ValueError("The automated screening gate applies only to the configured public-benchmark run")
    full_public = config.get("run_kind") in FULL_PUBLIC_RUN_KINDS
    if full_public != ("question_counts" in config):
        raise ValueError("The full public run requires explicit per-benchmark question counts")
    require_valid(records, production=True, expected_per_dataset=config.get("questions_per_dataset", 250),
                  dataset_splits=config.get("dataset_splits"), automated_screen_policy=policy,
                  question_counts=config.get("question_counts"))
    if config["run_kind"] == PASSAGE_FORMAT_RUN_KIND:
        for record in records:
            full = record["published_full_passages"]
            short = record["counterfactual"]
            old, new = short["original_text"], short["replacement_text"]
            if (record["dataset"] != "confiqa_qa" or full["original"].count(old) != 1
                    or full["original"].replace(old, new, 1) != full["edited"]
                    or not len(short["passage"].split()) < len(full["edited"].split()) <= 225):
                raise ValueError(f"{record['source_id']}: invalid published full-passage edit")

