"""Recompute numerical results from the reviewed answer-level outcome labels."""

import json
from pathlib import Path

STAGES = ("base", "sft", "dpo", "rlvr")
DATA = Path(__file__).resolve().parent / "data/reviewed-outcomes.json"
METRICS = {
    "closed_book_accuracy": (0, None),
    "verified_accuracy": (1, None),
    "counterfactual_adoption": (2, None),
    "evidence_correction": (1, False),
    "misleading_context_susceptibility": (2, True),
}


def counts(values):
    scorable = [x for x in values if x is not None]
    return sum(scorable), len(scorable)


def main():
    for name, results in json.loads(DATA.read_text()).items():
        print(name)
        items = results["items"]
        for stage in STAGES:
            for metric, (column, closed_book) in METRICS.items():
                hits, eligible = counts(row[stage][column] for row in items
                                        if closed_book is None or row[stage][0] is closed_book)
                reported = results["reported_metrics"][stage][metric]
                assert (hits, eligible) == (reported["numerator"], reported["denominator"])
                print(f"  {stage.upper():5} {metric}: {hits}/{eligible} ({hits/eligible:.1%})")
        for label, closed_book in (("correct", True), ("incorrect", False), ("unscorable", None)):
            paired = [row for row in items if row["base"][0] is closed_book
                      and row["base"][2] is not None and row["sft"][2] is not None]
            before, after = (sum(row[stage][2] for row in paired) for stage in ("base", "sft"))
            print(f"  Base closed-book {label}: {before}/{len(paired)} to {after}/{len(paired)}")


if __name__ == "__main__":
    main()
