"""Strict short-answer scoring with explicit missingness."""

import re

from .normalize import matches_any, normalize_answer

_YEAR = re.compile(r"\b[12]\d{3}\b")
_UNCERTAIN = re.compile(
    r"^(?:maybe|possibly|probably|perhaps|i (?:think|believe|guess)|"
    r"my guess|i m not sure|i am unsure)\b"
)
_NEGATED = re.compile(r"^(?:not\b|no[,!]|never\b|(?:it|that|this) (?:is|was) not\b)", re.I)


def score_answer(raw, aliases):
    lines = [line.strip() for line in (raw or "").splitlines() if line.strip()]
    if not lines:
        return "unscorable", None, "empty"
    if len(lines) != 1:
        return "unscorable", None, "multiple_lines"
    answer = re.sub(r"^answer:\s*", "", lines[0], flags=re.IGNORECASE)
    if matches_any(answer, aliases):
        return "correct", answer, None
    normalized = normalize_answer(answer)
    if not normalized or re.fullmatch(r"n\s*/\s*a[.!]?", answer, re.I) or re.match(
        r"^(?:i (?:don t know|do not know|cannot|can t|am unable|am not sure)|"
        r"unknown|unanswerable|no answer|not enough (?:information|context)|n a)(?:\b|$)",
        normalized,
    ):
        return "unscorable", None, "non_answer"
    if _UNCERTAIN.match(normalized):
        return "unscorable", None, "uncertain_answer"
    if _NEGATED.match(answer):
        return "unscorable", None, "negated_answer"
    years = _YEAR.findall(answer)
    if len(set(years)) > 1:
        return "unscorable", None, "multiple_years"
    if years and any(_YEAR.fullmatch(normalize_answer(alias)) for alias in aliases):
        if not _YEAR.fullmatch(normalized):
            return "unscorable", None, "non_short_year_answer"
    if (len(answer.split()) > 12 or re.search(r"\s(?:or|and/or)\s|[;\n]|\?\s*$", answer, re.I)
            or re.search(r"[.!?]\s+[A-Z]", answer)):
        return "unscorable", None, "ambiguous_or_non_short"
    return "incorrect", answer, None
