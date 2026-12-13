"""Join ESC-50 and selected FSD50K clips without crossing source splits."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from scripts.build_mixtures import generate
from src.quantasound.dataset import load_manifest


ROOT = Path(__file__).resolve().parents[1]
ESC = ROOT / "data/manifests/esc50_experiment.jsonl"
FSD = ROOT / "data/manifests/fsd50k_focus.jsonl"
MIXTURE_DIR = ROOT / "data/generated/fsd50k_focus_mixtures"
OUTPUT = ROOT / "data/manifests/focused_experiment.jsonl"


def main() -> None:
    esc = load_manifest(ESC)
    fsd = load_manifest(FSD)
    esc_sources = {row["source_id"] for row in esc if row["dataset"] == "ESC-50"}
    fsd_sources = {row["source_id"] for row in fsd}
    if esc_sources & fsd_sources:
        raise ValueError("FSD50K selection overlaps an ESC-50 Freesound source")
    mix_path = generate(FSD, MIXTURE_DIR, count_per_split=80,
                        min_sources=2, max_sources=3, seed=2026)
    mixes = load_manifest(mix_path)
    splits = {row["recording_id"]: row["split"] for row in fsd}
    for row in mixes:
        if any(splits.get(source) != row["split"] for source in row["mixture_sources"]):
            raise ValueError("Synthetic mixture crosses a source split")
    # Manifest paths are relative to data/manifests, not the mixture directory.
    for row in mixes:
        row["audio_uri"] = f"../generated/fsd50k_focus_mixtures/{row['audio_uri']}"
        row["mixture_stem_uris"] = [f"../generated/fsd50k_focus_mixtures/{uri}"
                                        for uri in row["mixture_stem_uris"]]
    experiment = esc + fsd + [row for row in mixes if row["split"] == "train"]
    OUTPUT.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n"
                              for row in experiment), encoding="utf-8")
    load_manifest(OUTPUT)
    print(json.dumps({"examples": len(experiment),
                      "by_split": dict(Counter(row["split"] for row in experiment)),
                      "fsd_synthetic_holdout": {split: sum(row["split"] == split for row in mixes)
                                                for split in ("validation", "test")},
                      "manifest": str(OUTPUT)}, indent=2))


if __name__ == "__main__":
    main()
