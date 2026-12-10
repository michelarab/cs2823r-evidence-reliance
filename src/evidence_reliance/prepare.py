from __future__ import annotations

import hashlib

from .validate import ALLOWED_DATASETS, require_valid


def _rank(record: dict, seed: int) -> str:
    payload = f"{seed}\0{record['dataset']}\0{record['source_id']}".encode()
    return hashlib.sha256(payload).hexdigest()


def select_records(records: list[dict], *, per_dataset: int, seed: int) -> list[dict]:
    require_valid(records, allow_fixtures=False)
    for record in records:
        cf = record["counterfactual"]
        if cf.get("review_status") != "approved" or not cf.get("reviewed_by") or not cf.get("reviewed_at"):
            raise ValueError(f"{record['dataset']}/{record['source_id']}: candidate is not audit-approved")
        if not record.get("provenance", {}).get("source_revision"):
            raise ValueError(f"{record['dataset']}/{record['source_id']}: source revision is missing")
    selected: list[dict] = []
    for dataset in sorted(ALLOWED_DATASETS):
        pool = [record for record in records if record["dataset"] == dataset]
        if len(pool) < per_dataset:
            raise ValueError(f"{dataset}: need {per_dataset} valid candidates, found {len(pool)}")
        selected.extend(sorted(pool, key=lambda item: _rank(item, seed))[:per_dataset])
    selected = sorted(selected, key=lambda item: (item["dataset"], item["source_id"]))
    require_valid(selected, production=True, expected_per_dataset=per_dataset)
    return selected

