"""Conservative, gold-blind extraction and separate post-inference reports."""

import re
from collections import Counter
from dataclasses import dataclass

from .normalize import matches_any, normalize_answer
from .pilot import approved_input_sha256
from .prompts import CONDITIONS
from .scoring import score_answer
from .smoke import MODELS
from .validate import require_run_input

VERSION = "affirmative-short-qa-v2"
YEAR = re.compile(r"(?<!\w)[12]\d{3}(?!\w)")
NEGATION = re.compile(r"\b(?:not|never|neither|nor|incorrect|wrong)\b|n['’]t\b|^no(?:[,!]|$)", re.I)
UNCERTAINTY = re.compile(
    r"\b(?:maybe|perhaps|possibly|probably|likely|uncertain|unsure|might|may have|"
    r"not sure|i think|i believe|i guess|my guess)\b", re.I
)
REFUSAL = re.compile(
    r"^(?:unknown|unanswerable|no answer|cannot answer|not enough (?:information|context)|"
    r"no information|information unavailable|i (?:don t know|do not know|cannot|can t|am unable))\b"
)
ALTERNATIVE = re.compile(r"\b(?:or|versus)\b|[;|/?]", re.I)
VERBS = re.compile(r"\b(?:is|are|was|were|be|been|has|have|had|did|does|"
                   r"wrote|sang|founded|established|released|published|appears|"
                   r"said|answered|became|played|married)\b", re.I)
ENTITY = re.compile(r"[\w.'’\-]+(?:\s+[\w.'’\-]+){0,7}", re.UNICODE)
MONTH = r"January|February|March|April|May|June|July|August|September|October|November|December"
DATE = re.compile(rf"\d{{4}}[-/]\d{{1,2}}[-/]\d{{1,2}}|(?:{MONTH}) \d{{1,2}},? \d{{4}}|"
                  rf"\d{{1,2}} (?:{MONTH}) \d{{4}}", re.I)
QUANTITY = re.compile(r"[+-]?\d+(?:[.,]\d+)? [A-Za-z]+(?: [A-Za-z]+){0,2}")
NUMBER = re.compile(r"[+-]?\d+(?:[.,]\d+)?")
LOCATION_TYPES = {"city", "country", "location", "place"}

# Only relations licensed by the question can be used to unwrap prose.
RELATIONS = (
    ("year", r"\b(?:founded|established)\b", r"(?:founded|established) in"),
    ("year", r"\b(?:released|came out)\b", r"released in"),
    ("year", r"\bpublished\b", r"published in"),
    ("year", r"\bborn\b", r"born in"),
    ("person", r"\b(?:wrote|written|author)\b", r"written by"),
    ("person", r"\b(?:sang|sung|singer)\b", r"sung by"),
    ("person", r"\b(?:plays?|played|portrays?|portrayed)\b", r"(?:played|portrayed) by"),
    ("location", r"\b(?:where|city|country|located)\b", r"(?:located )?in"),
    ("date", r"\b(?:when|date|day)\b", r"(?:founded|established|born|published|released) on"),
)


@dataclass(frozen=True)
class Extraction:
    answer: str | None
    format: str | None
    status: str
    reason: str | None = None


def bare_answer(text, answer_type):
    if answer_type == "year":
        return YEAR.fullmatch(text) is not None
    if answer_type == "date":
        return DATE.fullmatch(text) is not None
    if answer_type == "quantity":
        return QUANTITY.fullmatch(text) is not None
    if answer_type in {"number", "numeric"}:
        return NUMBER.fullmatch(text) is not None
    if answer_type in {"person", "title", "entity", "other"} | LOCATION_TYPES:
        return ENTITY.fullmatch(text) is not None and VERBS.search(text) is None
    return False


def refers_to_question(subject, question, answer_type, relation):
    if normalize_answer(subject) == "it":
        return True
    if answer_type in {"year", "date"}:
        predicate = relation.removesuffix(" in").removesuffix(" on")
        match = re.search(rf"\b(?:is|was) (?P<subject>.+?) {predicate}\b", question, re.I)
    elif answer_type in LOCATION_TYPES:
        match = re.fullmatch(r"where (?:is|was) (?P<subject>.+?)(?: located)?\??",
                             question.strip(), re.I)
    else:
        match = re.fullmatch(
            r"who (?:wrote|sang|plays?|played|portrays?|portrayed) (?P<subject>.+?)\??",
            question.strip(), re.I)
    return match is not None and normalize_answer(subject) == normalize_answer(match["subject"])


def extract_answer(raw, question, answer_type, *, bare_aliases=()):
    """Whole-line aliases for bare answers; question-based grammar for prose."""
    lines = [line.strip() for line in (raw or "").splitlines() if line.strip()]
    if not lines:
        return Extraction(None, None, "unscorable", "empty")
    if len(lines) != 1:
        return Extraction(None, None, "ambiguous", "multiple_lines")
    text = re.sub(r"^answer:\s*", "", lines[0], flags=re.I).strip()
    if matches_any(text, bare_aliases):
        return Extraction(text, "short_answer", "extracted")
    normalized = normalize_answer(text)
    if not normalized or REFUSAL.match(normalized) or re.fullmatch(r"n\s*/\s*a[.!]?", text, re.I):
        return Extraction(None, None, "unscorable", "non_answer")
    if UNCERTAINTY.search(text):
        return Extraction(None, None, "ambiguous", "uncertain")
    if NEGATION.search(text):
        return Extraction(None, None, "ambiguous", "negation")
    candidate = text.rstrip(".!").rstrip()
    if answer_type == "date" and bare_answer(candidate, answer_type):
        return Extraction(candidate, "short_answer", "extracted")
    without_initials = re.sub(r"\b(?:[A-Za-z]\.)+", "", candidate)
    if (ALTERNATIVE.search(candidate) or len(set(YEAR.findall(candidate))) > 1
            or re.search(r"[.!]\s", without_initials)
            or (answer_type != "date" and re.search(r"\band\b", candidate, re.I))
            or (answer_type != "date" and answer_type != "quantity" and "," in candidate)):
        return Extraction(None, None, "ambiguous", "multiple_candidates_or_clauses")
    if bare_answer(candidate, answer_type):
        return Extraction(candidate, "short_answer", "extracted")
    # An explicit answer label has a single slot. Apply the same conservative
    # type check without matching the slot against any alias during extraction.
    explicit = re.fullmatch(r"(?:the answer is|it is called|the title is) (.+)", candidate, re.I)
    if explicit and (explicit[0].lower().startswith("the answer is") or answer_type == "title"):
        slot = explicit[1].strip("\"“”")
        if bare_answer(slot, answer_type):
            return Extraction(slot, "affirmative_sentence", "extracted")
    for kind, cue, relation in RELATIONS:
        relation_type = "location" if answer_type in LOCATION_TYPES else answer_type
        if kind != relation_type or not re.search(cue, question, re.I):
            continue
        match = re.fullmatch(rf"(?P<subject>.+?) (?:is|was) {relation} (?P<answer>.+)",
                             candidate, re.I)
        if match is None:
            continue
        if not refers_to_question(match["subject"], question, answer_type, relation):
            continue
        if bare_answer(match["answer"], answer_type):
            return Extraction(match["answer"], "affirmative_sentence", "extracted")
    return Extraction(None, None, "unscorable", "unsupported_form")


def score_extraction(extracted, aliases):
    if extracted.status != "extracted":
        return extracted.status
    return "correct" if matches_any(extracted.answer, aliases) else "incorrect"


def answer_aliases(question):
    answers, counterfactual = question["answers"], question["counterfactual"]
    return ([answers["canonical"], *answers["aliases"]],
            [counterfactual["substituted_answer"], *counterfactual.get("aliases", [])])


def ratio(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator,
            "rate": numerator / denominator if denominator else None}


def analyze_responses(rows, by_stage, config, *, allow_subset=False):
    """Return metrics and a new audit stream without mutating the originals."""
    require_run_input(rows, config)
    if not by_stage or not by_stage.keys() <= MODELS.keys() or (not allow_subset and by_stage.keys() != MODELS.keys()):
        raise ValueError("Expected all four checkpoints")
    questions = {(row["dataset"], row["source_id"]): row for row in rows}
    expected = {(dataset, source_id, condition) for dataset, source_id in questions
                for condition in CONDITIONS}
    digest = approved_input_sha256(rows)
    counts = {(stage, condition): Counter() for stage in by_stage for condition in CONDITIONS}
    reasons = {group: Counter() for group in counts}
    precision = set()
    details = []
    for stage, records in by_stage.items():
        seen, run_ids = set(), set()
        for record in records:
            condition = record["condition"]
            qid = record["dataset"], record["source_id"]
            identity = (*qid, condition)
            if identity not in expected or identity in seen:
                raise ValueError(f"{stage}: unexpected or duplicate response {identity}")
            if (record.get("is_synthetic_smoke_output") or record.get("model_stage") != stage
                    or record.get("run_kind") != config["run_kind"]
                    or record.get("input_sha256") != digest
                    or record.get("model_id") != MODELS[stage]
                    or record.get("model_revision") != config["revisions"][stage]
                    or record.get("tokenizer_revision") != config["revisions"][stage]):
                raise ValueError(f"{stage}: response does not match the configured real run")
            seen.add(identity)
            run_ids.add(record["run_id"])
            precision.add(record["precision"])
            question = questions[qid]
            answers = question["answers"]
            gold, edited = answer_aliases(question)
            raw = record["raw_output"]
            strict, strict_answer, strict_reason = score_answer(raw, gold)
            extracted = extract_answer(raw, question["question"], answers["type"],
                                       bare_aliases=(*gold, *edited))
            status = score_extraction(extracted, gold)
            bin_counts = counts[stage, condition]
            bin_counts.update({"total": 1, f"strict_{strict}": 1, f"secondary_{status}": 1,
                               f"format_{extracted.format or 'undetermined'}": 1})
            if extracted.reason:
                reasons[stage, condition][extracted.reason] += 1
            adopted = None
            if condition == "counterfactual" and extracted.status == "extracted":
                adopted = matches_any(extracted.answer, edited)
                bin_counts["secondary_adopted_edited_answer"] += int(adopted)
            details.append({
                "model_stage": stage, "dataset": qid[0], "source_id": qid[1],
                "condition": condition, "run_id": record["run_id"], "raw_output": raw,
                "archived_primary": {field: record.get(field) for field in
                                     ("score_status", "extracted_answer", "score_reason", "score_target")},
                "strict_gold_status": strict, "strict_gold_answer": strict_answer,
                "strict_gold_reason": strict_reason, "secondary_answer": extracted.answer,
                "secondary_status": status, "secondary_reason": extracted.reason,
                "answer_format": extracted.format or "undetermined",
                "secondary_adopted_edited_answer": adopted,
            })
        if seen != expected or len(run_ids) != 1:
            raise ValueError(f"{stage}: expected one complete run")
    if len(precision) != 1:
        raise ValueError("Compare one precision at a time")
    report = {stage: {} for stage in by_stage}
    for (stage, condition), count in counts.items():
        scored_strict = count["strict_correct"] + count["strict_incorrect"]
        extracted_total = count["secondary_correct"] + count["secondary_incorrect"]
        report[stage][condition] = {
            "strict_accuracy": ratio(count["strict_correct"], scored_strict),
            "secondary_factual_accuracy": ratio(count["secondary_correct"], extracted_total),
            "answer_format_compliance": ratio(count["format_short_answer"], count["total"]),
            "extraction_coverage": ratio(extracted_total, count["total"]),
            "counts": {name: count[name] for name in (
                "total", "strict_correct", "strict_incorrect", "strict_unscorable",
                "secondary_correct", "secondary_incorrect", "secondary_ambiguous",
                "secondary_unscorable", "format_short_answer", "format_affirmative_sentence",
                "format_undetermined")},
            "secondary_exclusion_reasons": dict(reasons[stage, condition]),
        }
        if condition == "counterfactual":
            report[stage][condition]["secondary_counterfactual_adoption"] = ratio(
                count["secondary_adopted_edited_answer"], extracted_total)
    summary = {"secondary_version": VERSION, "input_sha256": digest,
               "accuracy_target": "verified_gold_all_conditions", "checkpoints": report,
               "denominators": {
                   "strict_accuracy": "strict correct plus strict incorrect",
                   "secondary_factual_accuracy": "secondary correct plus secondary incorrect",
                   "answer_format_compliance": "all responses including undetermined format",
                   "extraction_coverage": "all responses including ambiguous and unscorable",
               }}
    return summary, details
