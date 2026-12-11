"""Combine clean ESC-50 splits with train-only synthetic mixtures."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.quantasound.dataset import load_manifest


def build(source_path: Path, mixtures_path: Path, output_path: Path) -> dict:
    source_rows = load_manifest(source_path)
    mixture_rows = load_manifest(mixtures_path)
    source_split = {row["recording_id"]: row["split"] for row in source_rows}
    for row in mixture_rows:
        if row["split"] != "train":
            continue
        bad = [source_id for source_id in row.get("mixture_sources", [])
               if source_split.get(source_id) != "train"]
        if bad:
            raise ValueError(f"Training mixture uses non-training source(s): {bad}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [row for row in source_rows if row["split"] != "train"]
    rows += [row for row in source_rows if row["split"] == "train"]
    rows += [row for row in mixture_rows if row["split"] == "train"]
    for row in rows:
        if row.get("synthetic"):
            resolved = (mixtures_path.parent / row["audio_uri"]).resolve()
            row["audio_uri"] = Path(os.path.relpath(resolved, output_path.parent.resolve())).as_posix()
            row["mixture_stem_uris"] = [
                Path(os.path.relpath((mixtures_path.parent / uri).resolve(), output_path.parent.resolve())).as_posix()
                for uri in row.get("mixture_stem_uris", [])
            ]
    with output_path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    # Re-load to enforce group-level split integrity for the final training input.
    load_manifest(output_path)
    return {
        "recordings": len(rows),
        "clean_sources": len(source_rows),
        "train_mixtures": sum(bool(row.get("synthetic")) for row in rows),
        "split_counts": {name: sum(row["split"] == name for row in rows)
                         for name in ("train", "validation", "test")},
        "validation_and_test": "clean recordings from source-group holdout splits",
        "output": str(output_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=ROOT / "data/manifests/esc50_source_recordings.jsonl")
    parser.add_argument("--mixtures", type=Path, default=ROOT / "data/generated/esc50_group_stratified/mixtures.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "data/manifests/esc50_experiment.jsonl")
    args = parser.parse_args()
    print(json.dumps(build(args.sources, args.mixtures, args.output), indent=2))


if __name__ == "__main__":
    main()
