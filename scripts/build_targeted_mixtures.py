"""Build source-disjoint three-sound mixtures for the two requested soundscapes."""
from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from scripts.build_mixtures import read_source
from scripts.prepare_fsd50k_focus import TARGETS
from src.quantasound.data import mix_sources_at_snr
from src.quantasound.dataset import load_manifest


ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "data/manifests/fsd50k_focus.jsonl"
BASE = ROOT / "data/manifests/focused_experiment.jsonl"
OUTPUT_DIR = ROOT / "data/generated/focus_triplets"
MIXTURE_MANIFEST = OUTPUT_DIR / "mixtures.jsonl"
COMBINED = ROOT / "data/manifests/focus_triplet_experiment.jsonl"
SUMMARY = ROOT / "reports/focused_training/targeted_mixture_selection.json"
RECIPES = (("Speech", "Music", "Train"),
           ("Computer keyboard", "Music", "Siren"))
COUNTS = {"train": 150, "validation": 30, "test": 30}


def main() -> None:
    sources = load_manifest(SOURCES)
    baseline = load_manifest(BASE)
    split_by_id = {row["recording_id"]: row["split"] for row in sources}
    source_by_class = {}
    for split in COUNTS:
        for name, class_id in TARGETS.items():
            # Pure selected targets prevent an unnoticed fourth focus label.
            source_by_class[split, name] = [row for row in sources
                                            if row["split"] == split and row["labels"] == [class_id]]
    if any(not source_by_class[split, name] for split in COUNTS for recipe in RECIPES for name in recipe):
        raise ValueError("A target class has no source clip in one of the splits")
    rng = np.random.default_rng(2031)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for split, count in COUNTS.items():
        for recipe_index, recipe in enumerate(RECIPES):
            for number in range(count):
                chosen = [source_by_class[split, name][int(rng.integers(
                    len(source_by_class[split, name])))] for name in recipe]
                order = rng.permutation(3)
                chosen = [chosen[int(index)] for index in order]
                signals_and_starts = [read_source(row, SOURCES.parent, 4.0, rng)
                                      for row in chosen]
                signals = [item[0] for item in signals_and_starts]
                snrs = rng.uniform(-8.0, 12.0, size=2).tolist()
                mixture, stems = mix_sources_at_snr(signals, snrs)
                peak = float(np.max(np.abs(mixture)))
                rms = float(np.sqrt(np.mean(np.square(mixture, dtype=np.float64))))
                target_rms = float(np.exp(rng.uniform(np.log(0.03), np.log(0.25))))
                global_gain = min(target_rms / rms, 0.99 / peak)
                mixture *= global_gain
                stems = [stem * global_gain for stem in stems]
                ids = [row["recording_id"] for row in chosen]
                digest = hashlib.sha256(("|".join(ids) + f":{number}:{split}").encode()).hexdigest()[:12]
                recording_id = f"focus_triplet_{split}_{recipe_index}_{number:03d}_{digest}"
                audio_path = OUTPUT_DIR / f"{recording_id}.wav"
                wavfile.write(audio_path, 16000, mixture.astype(np.float32))
                stem_dir = OUTPUT_DIR / "stems" / recording_id
                stem_dir.mkdir(parents=True, exist_ok=True)
                stem_paths = []
                for stem_index, stem in enumerate(stems):
                    stem_path = stem_dir / f"source_{stem_index:02d}.wav"
                    wavfile.write(stem_path, 16000, stem.astype(np.float32))
                    stem_paths.append(Path(os.path.relpath(stem_path, COMBINED.parent)).as_posix())
                row = {"recording_id": recording_id,
                       "group_id": f"synthetic-focus:{split}:{digest}",
                       "dataset": "QuantaSoundTargetedMixture", "dataset_version": "1",
                       "source_id": digest,
                       "audio_uri": Path(os.path.relpath(audio_path, COMBINED.parent)).as_posix(),
                       "sample_rate": 16000, "channels": 1, "duration_s": 4.0,
                       "labels": sorted({label for source in chosen for label in source["labels"]}),
                       "label_completeness": "weak", "observed_labels": sorted(TARGETS.values()),
                       "license": "Derivative; see source manifest",
                       "attribution": "; ".join(row["attribution"] for row in chosen),
                       "split": split, "synthetic": True,
                       "mixture_sources": ids, "mixture_stem_uris": stem_paths,
                       "mixture_crop_starts_s": [item[1] for item in signals_and_starts],
                       "mixture_snr_db": snrs, "mixture_global_gain": global_gain,
                       "mixture_target_rms": target_rms,
                       "mixture_recipe": list(recipe)}
                if any(split_by_id[source] != split for source in ids):
                    raise ValueError("Targeted mixture crosses a source split")
                rows.append(row)
    # Each manifest resolves audio paths relative to its own directory.
    local_rows = []
    for row in rows:
        local = dict(row)
        local["audio_uri"] = Path(os.path.relpath(COMBINED.parent / row["audio_uri"], OUTPUT_DIR)).as_posix()
        local["mixture_stem_uris"] = [
            Path(os.path.relpath(COMBINED.parent / uri, OUTPUT_DIR)).as_posix()
            for uri in row["mixture_stem_uris"]
        ]
        local_rows.append(local)
    MIXTURE_MANIFEST.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n"
                                       for row in local_rows), encoding="utf-8")
    experiment = baseline + rows
    COMBINED.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n"
                                for row in experiment), encoding="utf-8")
    load_manifest(COMBINED)
    summary = {"seed": 2031, "recipes": RECIPES, "counts_per_recipe_by_split": COUNTS,
               "mixtures": len(rows), "by_split": dict(Counter(row["split"] for row in rows)),
               "source_manifest": str(SOURCES.relative_to(ROOT)),
               "source_rule": "Pure FSD50K focus clips, selected within their official split; user microphone files excluded.",
               "snr_db": [-8, 12], "rms_range": [0.03, 0.25],
               "peak_policy": "Common gain targets a varied RMS while keeping absolute peak at or below 0.99; stems sum to mixture.",
               "raw_audio_in_git": False}
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"mixtures": len(rows), "by_split": summary["by_split"],
                      "combined_examples": len(experiment)}, indent=2))


if __name__ == "__main__":
    main()
