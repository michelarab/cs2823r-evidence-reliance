"""Resolve Hugging Face access and prepare checkpoint files on a networked host."""

import argparse
import json
import re
import shutil
import tomllib
from pathlib import Path

from .smoke import MODELS

REQUIRED = {"config.json", "tokenizer.json", "tokenizer_config.json"}


def inspect_hub(config, *, stage=None):
    from huggingface_hub import HfApi

    hub = HfApi()
    sources = {}
    requested = (stage,) if stage else MODELS
    for name in requested:
        model = MODELS[name]
        revision = config["revisions"][name]
        if not re.fullmatch(r"[a-f0-9]{40}", revision):
            raise ValueError(f"{name}: use a full commit SHA")
        metadata = hub.model_info(model, revision=revision, files_metadata=True)
        if metadata.gated:
            hub.auth_check(model)
        files = {entry.rfilename: entry.size for entry in metadata.siblings
                 if "/" not in entry.rfilename and entry.rfilename.endswith((".json", ".safetensors", ".jinja"))}
        weights = sum(size or 0 for name, size in files.items() if name.endswith(".safetensors"))
        if metadata.sha != revision or not REQUIRED <= files.keys() or not weights:
            raise RuntimeError(f"{model}: incomplete pinned snapshot")
        sources[name] = {"model_id": model, "model_revision": revision, "tokenizer_revision": revision,
                          "gated": metadata.gated, "license": metadata.card_data.license,
                          "weight_bytes": weights, "files": files}
    return sources


def inspect_mount(config, root, *, stage=None, single_stage_only=False):
    root = Path(root)
    sources = json.loads((root / "manifest.json").read_text())
    if single_stage_only:
        if len(sources) != 1 or not sources.keys() <= MODELS.keys():
            raise ValueError("expected exactly one known stage in the mounted manifest")
        stage = next(iter(sources))
        if any((root / other).exists() for other in MODELS if other != stage):
            raise ValueError("remove the previous checkpoint from the resource before running")
    if stage and stage not in sources:
        raise ValueError(f"{stage}: checkpoint is absent from model mount")
    if not stage and sources.keys() != MODELS.keys():
        raise ValueError("model mount must cover all four stages")
    requested = (stage,) if stage else MODELS
    for name in requested:
        source = sources[name]
        revision = config["revisions"][name]
        model = MODELS[name]
        if (source["model_id"] != model or source["model_revision"] != revision
                or source["tokenizer_revision"] != revision):
            raise ValueError(f"{name}: mounted model revision mismatch")
        files = source["files"]
        if not REQUIRED <= files.keys() or not any(name.endswith(".safetensors") for name in files):
            raise ValueError(f"{name}: missing tokenizer or weights in manifest")
        for filename, size in files.items():
            path = root / name / filename
            if Path(filename).name != filename or not path.is_file() or path.stat().st_size != size:
                raise ValueError(f"{name}: missing or wrong-size file {filename}")
    return {name: sources[name] for name in requested}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/c3_pilot.toml"))
    parser.add_argument("--stage", choices=MODELS, help="check or download only this stage")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--download-to", type=Path)
    modes.add_argument("--mounted-stage", type=Path,
                       help="verify a single-stage mount offline and print its stage name")
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text())
    if args.mounted_stage:
        print(next(iter(inspect_mount(config, args.mounted_stage, single_stage_only=True))))
        return
    sources = inspect_hub(config, stage=args.stage)
    print(json.dumps(sources, indent=2))
    if not args.download_to:
        return
    from huggingface_hub import snapshot_download

    root = args.download_to
    root.mkdir(parents=True, exist_ok=True)
    if args.stage and any(path.name not in {args.stage, "manifest.json", "manifest.json.tmp"}
                          for path in root.iterdir()):
        raise ValueError("use a separate staging directory for each checkpoint")
    missing = 0
    for stage, source in sources.items():
        for name, size in source["files"].items():
            path = root / stage / name
            if not path.is_file() or path.stat().st_size != size:
                missing += size
    if shutil.disk_usage(root).free < missing + 2**30:
        raise RuntimeError("Insufficient free staging storage for the pinned snapshots")
    for stage, source in sources.items():
        snapshot_download(repo_id=source["model_id"], revision=source["model_revision"],
                          allow_patterns=list(source["files"]), local_dir=root / stage,
                          max_workers=2)
    temporary = root / "manifest.json.tmp"
    temporary.write_text(json.dumps(sources, indent=2) + "\n")
    temporary.replace(root / "manifest.json")
    inspect_mount(config, root, stage=args.stage)


if __name__ == "__main__":
    main()
