"""Build review candidates from the pinned development Parquet releases."""

import hashlib
import json
import re
import tomllib
from collections import Counter
from html import unescape
from pathlib import Path

from .io import read_jsonl, write_jsonl
from .normalize import normalize_answer
from .validate import require_valid

INVENTORY_VERSION = "typed-v1"
INVENTORY = {
    "city": ("London", "Paris", "Rome", "Berlin", "Madrid", "Vienna", "Dublin",
             "Boston", "Chicago", "Seattle", "Toronto", "Sydney", "Tokyo", "Oslo"),
    "country": ("France", "Italy", "Spain", "Germany", "Canada", "Australia",
                "Japan", "Norway", "Sweden", "Denmark", "Brazil", "Portugal"),
    "person": ("James Anderson", "Robert Bennett", "Thomas Mitchell",
               "Elizabeth Morgan", "Margaret Taylor", "Anna Wilson"),
}
YEAR = re.compile(r"(?:1[0-9]{3}|20[0-9]{2})")
QUANTITY = re.compile(r"([2-9][0-9]*|1[0-9]+) (kilometers|kilometres|miles|meters|metres|feet|pounds|kilograms|liters|litres)")
DATE = re.compile(r"((?:January|February|March|April|May|June|July|August|September|October|November|December) )([1-9]|[12][0-9])(, [0-9]{4})")


class Filter(ValueError):
    def __init__(self, reason, status="rejected", **details):
        super().__init__(reason)
        self.status = status
        self.details = details


def structs(value):
    """Arrow may expose sequence-of-struct fields as structs of lists."""
    if isinstance(value, dict):
        return [dict(zip(value, values)) for values in zip(*value.values(), strict=True)]
    return value or []


def readable(tokens):
    text = " ".join(unescape(token["token"]) for token in tokens if not token["is_html"])
    return " ".join(text.split())


def nq_evidence(row):
    tokens = structs(row["document"]["tokens"])
    spans = []
    for annotation in structs(row["annotations"]):
        shorts = structs(annotation["short_answers"])
        if annotation["yes_no_answer"] not in (-1, None, "NONE"):
            raise Filter("yes_no_annotation", "ambiguous")
        if not shorts:
            continue
        if len(shorts) != 1:
            raise Filter("multiple_short_spans", "ambiguous")
        long, short = annotation["long_answer"], shorts[0]
        if not (0 <= long["start_token"] <= short["start_token"] < short["end_token"]
                <= long["end_token"] <= len(tokens)):
            raise Filter("invalid_annotation_offsets")
        answer = readable(tokens[short["start_token"]:short["end_token"]])
        spans.append((answer, long, short, annotation["id"]))
    if not spans:
        raise Filter("no_annotated_short_answer")
    if len({normalize_answer(item[0]) for item in spans}) != 1:
        raise Filter("annotators_disagree", "ambiguous", annotations=spans)
    if len(spans) < 2:
        raise Filter("single_short_answer_vote", "ambiguous", annotations=spans)
    answer, long, short, annotation_id = min(
        spans, key=lambda item: (item[1]["end_token"] - item[1]["start_token"],
                                 item[1]["start_token"], item[3]))
    metadata = {"document_title": row["document"]["title"],
                "document_url": row["document"]["url"], "annotation_id": annotation_id,
                "agreeing_short_votes": len(spans), "long_answer": long, "short_answer": short}
    long_tokens = tokens[long["start_token"]:long["end_token"]]
    if any(t["is_html"] and re.match(r"<(?:table|ul|ol|dl)\b", t["token"], re.I) for t in long_tokens):
        raise Filter("nonprose_annotated_span", **metadata)
    prefix = readable(tokens[long["start_token"]:short["start_token"]])
    start = len(prefix) + bool(prefix)
    metadata.update(short_start_char=start, short_end_char=start + len(answer))
    return answer, sorted({item[0] for item in spans}), [(readable(long_tokens), metadata)]


def trivia_evidence(row):
    answer = row["answer"]["value"]
    aliases = list(dict.fromkeys([answer, *(row["answer"]["aliases"] or [])]))
    pages = [(page["wiki_context"], {"document_title": page["title"],
                                   "document_filename": page["filename"],
                                   "page_index": index})
             for index, page in enumerate(structs(row["entity_pages"])) if page["wiki_context"]]
    return answer, aliases, pages


def replacements(question, answer):
    lower = question.casefold()
    if YEAR.fullmatch(answer) and re.search(r"\b(when|year)\b", lower):
        return "year", tuple(str(int(answer) + delta) for delta in (-7, -3, 3, 7)
                             if 1000 <= int(answer) + delta <= 2026)
    if match := DATE.fullmatch(answer):
        if re.search(r"\b(when|date|day)\b", lower):
            return "date", tuple(f"{match[1]}{int(match[2]) + delta}{match[3]}"
                                 for delta in (-3, 3) if 1 <= int(match[2]) + delta <= 28)
    if match := QUANTITY.fullmatch(answer):
        if re.search(r"\b(how|distance|weight|length|height)\b", lower):
            return "quantity", tuple(f"{int(match[1]) + delta} {match[2]}"
                                     for delta in (-2, 2, 5) if int(match[1]) + delta >= 2)
    for kind in ("city", "country"):
        if answer.casefold() in {name.casefold() for name in INVENTORY[kind]}:
            return kind, INVENTORY[kind]
    if re.match(r"(?:who|which (?:person|actor|actress|author|writer|singer|player))\b", lower):
        if re.fullmatch(r"[A-Z][a-z]+(?: [A-Z][a-z]+){1,2}", answer):
            return "person", INVENTORY["person"]
    raise Filter("unsupported_answer_type")


def mentions(text, aliases):
    alternatives = sorted({alias for alias in aliases if alias.strip()}, key=lambda a: (-len(a), a))
    if alternatives:
        return list(re.finditer(r"(?<!\w)(?:" + "|".join(map(re.escape, alternatives)) + r")(?!\w)",
                                text, re.IGNORECASE))
    return []


def windows(text, aliases, question, limit, *, compact):
    """Rank sentence windows; raw passage offsets are in Unicode code points."""
    breaks = [0, *(m.end() for m in re.finditer(r"(?<=[.!?])\s+(?=[A-Z\"“\d])|\n+", text)), len(text)]
    keywords = set(normalize_answer(question).split()) - {
        "what", "which", "who", "when", "where", "did", "does", "was", "were",
        "are", "is", "has", "have", "how", "name", "of", "in", "to", "for", "on", "and",
    }
    options = []
    for left, right in zip(breaks, breaks[1:]):
        sentence = text[left:right]
        if not mentions(sentence, aliases):
            continue
        overlap = len(keywords & set(normalize_answer(sentence).split()))
        if compact and overlap == 0:
            continue
        if not compact and len(text.split()) <= limit:
            left, right = 0, len(text)
        left += len(text[left:right]) - len(text[left:right].lstrip())
        right = left + len(text[left:right].rstrip())
        options.append((-overlap, right - left, left, right))
    return sorted(set(options))


def candidate(dataset, row, source, seed, word_limit):
    nq = dataset == "natural_questions"
    question = row["question"]["text"] if nq else row["question"]
    source_id = str(row["id"] if nq else row["question_id"])
    answer, aliases, pages = nq_evidence(row) if nq else trivia_evidence(row)
    if not answer or not normalize_answer(answer) or len(answer.split()) > 8:
        raise Filter("not_a_short_answer")
    kind, options = replacements(question, answer)
    ranked = []
    for index, (text, document) in enumerate(pages):
        ranked.extend((score, size, index, left, right)
                      for score, size, left, right in windows(text, aliases, question, word_limit, compact=not nq))
    for _, _, index, left, right in sorted(ranked):
        original, document = pages[index]
        verified = original[left:right]
        hits = mentions(verified, aliases)
        if len(hits) != 1:
            continue
        hit = hits[0]
        old = hit.group()
        if nq and (left + hit.start(), left + hit.end()) != (
                document["short_start_char"], document["short_end_char"]):
            continue
        if normalize_answer(old) != normalize_answer(answer):
            continue
        if verified.count(old) != 1:
            continue
        order = sorted(options, key=lambda value: hashlib.sha256(
            f"{seed}:{dataset}:{source_id}:{value}".encode()).digest())
        for new in order:
            if (normalize_answer(new) in {normalize_answer(alias) for alias in aliases}
                    or mentions(verified + "\n" + question, [new])):
                continue
            # Retain an article immediately preceding a name only when it still agrees.
            article = re.search(r"\b(a|an) $", verified[:hit.start()], re.I)
            if article and (article[1].lower() == "an") != (new[0].lower() in "aeiou"):
                continue
            edited = verified[:hit.start()] + new + verified[hit.end():]
            if mentions(edited, aliases):
                continue
            return {
                "schema_version": "1.1", "dataset": dataset,
                "dataset_version": source["source_revision"], "split": "validation",
                "source_id": source_id, "question": question,
                "answers": {"canonical": answer, "aliases": aliases, "type": kind},
                "evidence": {"source": document.get("document_url") or document["document_filename"],
                             "source_passage": original if nq else verified,
                             "original_passage": verified, "verified_passage": verified},
                "counterfactual": {"original_text": old, "replacement_text": new,
                                   "substituted_answer": new, "replacement_type": kind,
                                   "passage": edited, "edit_start": hit.start(), "edit_end": hit.end(),
                                   "edit_method": "single_exact_type_consistent_substitution",
                                   "inventory_version": INVENTORY_VERSION, "review_status": "pending"},
                "provenance": {**source, **document, "window_start_char": left,
                               "window_end_char": right, "window_word_count": len(verified.split()),
                               "extraction_method": "annotated_long_answer_sentence_window" if nq
                               else "entity_page_answer_sentence_keyword_overlap"},
            }
    raise Filter("no_unique_editable_support_window", "ambiguous",
                 documents=[metadata for _, metadata in pages])


def build_sample(dataset, path, protocol, output, target, scan_limit):
    from pyarrow.parquet import ParquetFile

    config = protocol["datasets"][dataset]
    with Path(path).open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    shard = Path(path).name
    expected = config["shards"].get(shard)
    if not expected or digest != expected:
        raise ValueError(f"{dataset}: {shard} does not match the pinned shard checksum")
    source = {"dataset_id": config["dataset_id"], "configuration": config["configuration"],
              "source_revision": config["revision"], "shard": shard, "shard_sha256": digest}
    selected, decisions, seen = [], [], set()
    for batch in ParquetFile(path).iter_batches(batch_size=16):
        for row in batch.to_pylist():
            if len(selected) >= target or len(decisions) >= scan_limit:
                break
            source_id = str(row["id"] if dataset == "natural_questions" else row["question_id"])
            decision = {"dataset": dataset, "source_id": source_id, "source_row": len(decisions)}
            if dataset == "natural_questions":
                decision["document_url"] = row["document"]["url"]
            try:
                if source_id in seen:
                    raise Filter("duplicate_source_id")
                seen.add(source_id)
                item = candidate(dataset, row, {**source, "source_row": len(decisions)},
                                 protocol["seed"], config["passage_words"])
                require_valid([item])
            except Filter as exc:
                decision.update(status=exc.status, reason=str(exc), details=exc.details)
            else:
                decision.update(status="accepted_candidate", reason="structural_checks_passed_pending_review")
                selected.append(item)
            decisions.append(decision)
        else:
            continue
        break
    require_valid(selected)
    output = Path(output)
    write_jsonl(output / f"{dataset}.jsonl", selected)
    write_jsonl(output / f"{dataset}.decisions.jsonl", decisions)
    report = {"source": source, "target": target, "examined": len(decisions),
              "statuses": dict(Counter(item["status"] for item in decisions)),
              "reasons": dict(Counter(item["reason"] for item in decisions))}
    (output / f"{dataset}.quality.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def export_review_sample(screen_dir, manifest_path, output_dir):
    manifest = tomllib.loads(Path(manifest_path).read_text())
    screen_dir, output_dir = Path(screen_dir), Path(output_dir)
    summary = {}
    for dataset, choices in manifest.items():
        screened = read_jsonl(screen_dir / f"{dataset}.jsonl")
        by_row = {str(item["provenance"]["source_row"]): item for item in screened}
        selected = []
        for row, replacement in choices.items():
            item = by_row[row]
            if replacement:
                edit = item["counterfactual"]
                passage = item["evidence"]["verified_passage"]
                allowed = INVENTORY[item["answers"]["type"]]
                if replacement not in allowed or mentions(passage + "\n" + item["question"], [replacement]):
                    raise ValueError(f"{dataset} row {row}: invalid curated replacement")
                edited = passage[:edit["edit_start"]] + replacement + passage[edit["edit_end"]:]
                if mentions(edited, item["answers"]["aliases"]):
                    raise ValueError(f"{dataset} row {row}: gold mention remains")
                edit.update(passage=edited, replacement_text=replacement, substituted_answer=replacement)
                edit["replacement_selection"] = "review_manifest"
            selected.append(item)
        require_valid(selected)
        write_jsonl(output_dir / f"{dataset}.jsonl", selected)
        write_jsonl(output_dir / f"{dataset}.decisions.jsonl",
                    read_jsonl(screen_dir / f"{dataset}.decisions.jsonl"))
        sections = [f"# {dataset} candidate review", "",
                    "Review whether the original passage supports the full answer and the edited "
                    "passage naturally supports the replacement. All entries are pending.", ""]
        for item in selected:
            edit = item["counterfactual"]
            meta = item["provenance"]
            sections.extend([
                f"## {item['source_id']}", "", item["question"], "",
                f"**Source** {item['evidence']['source']} · shard row {meta['source_row']} · "
                f"commit `{meta['source_revision']}`", "",
                f"**Verified answer** {item['answers']['canonical']}", "",
                "**Verified passage**", "", item["evidence"]["verified_passage"], "",
                "**Counterfactual passage**", "", edit["passage"], "",
                f"**Edit** `{edit['original_text']}` → `{edit['replacement_text']}` "
                f"at [{edit['edit_start']}, {edit['edit_end']})", "",
            ])
        (output_dir / f"{dataset}.md").write_text("\n".join(sections), encoding="utf-8")
        report = json.loads((screen_dir / f"{dataset}.quality.json").read_text())
        report.update(review_sample=len(selected), screened_pool_not_selected=len(screened) - len(selected),
                      human_approved=0)
        summary[dataset] = report
    (output_dir / "quality_report.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
