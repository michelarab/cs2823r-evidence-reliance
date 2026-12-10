from __future__ import annotations

import argparse
import json
import tomllib
from pathlib import Path

from .candidates import build_sample, export_review_sample
from .io import read_jsonl, write_jsonl
from .prepare import select_records
from .smoke import run_smoke
from .statistics import report_generations
from .validate import require_valid


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evidence-reliance")
    sub = parser.add_subparsers(dest="command", required=True)
    validate = sub.add_parser("validate")
    validate.add_argument("--input", required=True)
    validate.add_argument("--production", action="store_true")
    validate.add_argument("--allow-fixtures", action="store_true")
    validate.add_argument("--expected-per-dataset", type=int, default=250)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--input", required=True)
    prepare.add_argument("--output", required=True)
    prepare.add_argument("--per-dataset", type=int, default=250)
    prepare.add_argument("--seed", type=int, default=2823)
    smoke = sub.add_parser("smoke")
    smoke.add_argument("--input", required=True)
    smoke.add_argument("--output", required=True)
    candidates = sub.add_parser("candidates")
    candidates.add_argument("--dataset", required=True, choices=["natural_questions", "trivia_qa"])
    candidates.add_argument("--shard", required=True)
    candidates.add_argument("--protocol", default="configs/protocol.toml")
    candidates.add_argument("--output", required=True)
    candidates.add_argument("--target", type=int, default=20)
    candidates.add_argument("--scan-limit", type=int, default=2000)
    review = sub.add_parser("review-sample")
    review.add_argument("--screen-dir", required=True)
    review.add_argument("--manifest", default="configs/review_sample.toml")
    review.add_argument("--output", required=True)
    for name in ("analyze-pilot", "analyze-full"):
        analysis = sub.add_parser(name)
        analysis.add_argument("--input-dir", required=True, help="directory containing stage JSONL files for one precision")
        analysis.add_argument("--protocol", default="configs/protocol.toml")
    verify_stage = sub.add_parser("verify-pilot-stage")
    verify_stage.add_argument("--stage", choices=("base", "sft", "dpo", "rlvr"), required=True)
    verify_stage.add_argument("--input", required=True, help="pulled stage JSONL")
    verify_stage.add_argument("--config", default="configs/c3_pilot.toml")
    secondary = sub.add_parser("analyze-secondary")
    secondary.add_argument("--input-dir", type=Path, required=True)
    secondary.add_argument("--output-dir", type=Path, required=True)
    secondary.add_argument("--config", type=Path, default=Path("configs/c3_pilot.toml"))
    secondary.add_argument("--dataset", type=Path, help="override the approved dataset location")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "validate":
        records = read_jsonl(args.input)
        require_valid(records, production=args.production, allow_fixtures=args.allow_fixtures,
                      expected_per_dataset=args.expected_per_dataset)
        print(f"valid: {len(records)} records")
    elif args.command == "prepare":
        records = read_jsonl(args.input)
        selected = select_records(records, per_dataset=args.per_dataset, seed=args.seed)
        write_jsonl(args.output, selected)
        print(f"wrote {len(selected)} records to {args.output}")
    elif args.command == "candidates":
        if min(args.target, args.scan_limit) < 1:
            raise SystemExit("target and scan limit must be positive")
        protocol = tomllib.loads(Path(args.protocol).read_text())
        report = build_sample(args.dataset, args.shard, protocol, args.output,
                              args.target, args.scan_limit)
        print(json.dumps(report, indent=2))
        return int(report["statuses"].get("accepted_candidate", 0) < args.target)
    elif args.command == "review-sample":
        report = export_review_sample(args.screen_dir, args.manifest, args.output)
        print(json.dumps(report, indent=2))
    elif args.command == "verify-pilot-stage":
        from .pilot import validate_stage_output

        config = tomllib.loads(Path(args.config).read_text())
        count = validate_stage_output(read_jsonl(config["input"]), config, args.stage,
                                      read_jsonl(args.input))
        print(f"{args.stage}: verified {count} generations on the approved pilot input")
    elif args.command == "analyze-secondary":
        from .secondary_scoring import analyze_responses
        from .smoke import MODELS

        config = tomllib.loads(args.config.read_text())
        rows = read_jsonl(args.dataset or config["input"])
        data = {stage: read_jsonl(args.input_dir / f"{stage}.jsonl") for stage in MODELS}
        summary, details = analyze_responses(rows, data, config)
        args.output_dir.mkdir(parents=True, exist_ok=False)
        write_jsonl(args.output_dir / "responses.jsonl", details)
        (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"Wrote secondary metrics and response audit to {args.output_dir}")
    elif args.command in {"analyze-pilot", "analyze-full"}:
        from .smoke import MODELS

        protocol = tomllib.loads(Path(args.protocol).read_text())
        data = {stage: read_jsonl(Path(args.input_dir) / f"{stage}.jsonl") for stage in MODELS}
        pilot = args.command == "analyze-pilot"
        result = report_generations(data, draws=protocol["statistics"]["bootstrap_draws"],
                                    seed=protocol["seed"],
                                    run_kind="real_model_pilot" if pilot else "real_model_full",
                                    expected_per_dataset=5 if pilot else protocol["questions_per_dataset"])
        print(json.dumps(result, indent=2))
    else:
        added, total = run_smoke(args.input, args.output)
        print(f"smoke complete: added {added}, total {total}; synthetic test output only")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

