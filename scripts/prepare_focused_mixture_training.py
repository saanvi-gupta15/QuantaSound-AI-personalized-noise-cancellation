"""Audit source-safe synthetic mixtures and combine them with isolated examples.

The output is local/ignored. Weak source tags remain weak mixture tags; this
script verifies their propagation, not their audible presence in the crop.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from src.quantasound.dataset import load_manifest


ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "data/manifests/eleven_class_uploader_grouped_v1.jsonl"
MIXTURES = [ROOT / "data/generated/ml_mixture_v1/two_source/mixtures.jsonl",
            ROOT / "data/generated/ml_mixture_v1/three_source/mixtures.jsonl"]
OUTPUT = ROOT / "data/generated/ml_mixture_v1/combined_manifest.jsonl"


def combine(source_manifest: Path, mixture_manifests: list[Path], output: Path) -> dict:
    originals = load_manifest(source_manifest)
    source_by_id = {row["recording_id"]: row for row in originals}
    if len(source_by_id) != len(originals):
        raise ValueError("Duplicate source recording IDs")
    source_splits = {}
    group_splits = {}
    for row in originals:
        for key, mapping in (("source_id", source_splits), ("group_id", group_splits)):
            prior = mapping.setdefault(row[key], row["split"])
            if prior != row["split"]:
                raise ValueError(f"{key} crosses splits: {row[key]}")
    output.parent.mkdir(parents=True, exist_ok=True)
    combined = []
    counts = Counter()
    for manifest, rows in [(source_manifest, originals)] + [
            (path, load_manifest(path)) for path in mixture_manifests]:
        for row in rows:
            audio = (manifest.parent / row["audio_uri"]).resolve()
            if not audio.is_file():
                raise FileNotFoundError(audio)
            if row.get("synthetic"):
                components = [source_by_id[item] for item in row["mixture_sources"]]
                n = len(components)
                if n not in (2, 3):
                    raise ValueError("This experiment requires two or three sources")
                if len({item["source_id"] for item in components}) != n or len(
                        {item["group_id"] for item in components}) != n:
                    raise ValueError("Mixture repeats a source or uploader/session group")
                if any(item["split"] != row["split"] for item in components):
                    raise ValueError("Mixture component crosses its assigned split")
                positives = set().union(*(set(item["labels"]) for item in components))
                observed = set.intersection(*(set(item.get("observed_labels", item["labels"]))
                                              for item in components)) | positives
                if set(row["labels"]) != positives or set(row["observed_labels"]) != observed:
                    raise ValueError("Mixture positive or observed-label mask is incorrect")
                rate, wave = wavfile.read(audio)
                stems = []
                for uri in row["mixture_stem_uris"]:
                    stem_rate, stem = wavfile.read(manifest.parent / uri)
                    if stem_rate != 16000 or stem.shape != (64000,):
                        raise ValueError("Stem format mismatch")
                    stems.append(stem)
                if rate != 16000 or wave.shape != (64000,) or not np.isfinite(wave).all():
                    raise ValueError("Mixture format or sample values invalid")
                if np.max(np.abs(wave - np.sum(stems, axis=0))) > 1e-5:
                    raise ValueError("Mixture is not the sum of aligned reference stems")
                if np.max(np.abs(wave)) > 1.00001:
                    raise ValueError("Mixture is not peak-safe")
                counts[(row["split"], f"{n}_source")] += 1
            else:
                counts[(row["split"], "isolated")] += 1
            copy = dict(row)
            copy["audio_uri"] = Path(os.path.relpath(audio, output.parent)).as_posix()
            combined.append(copy)
    # The established manifest loader checks IDs and group split assignments.
    output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in combined),
                      encoding="utf-8")
    load_manifest(output)
    report = {"source_manifest_sha256": hashlib.sha256(source_manifest.read_bytes()).hexdigest(),
              "mixture_manifest_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                                          for path in mixture_manifests},
              "combined_manifest_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
              "counts": {f"{split}:{kind}": count for (split, kind), count in sorted(counts.items())},
              "label_limit": "Source tags and synthetic unions are weak crop labels, not verified audible events."}
    (output.parent / "manifest_audit.json").write_text(json.dumps(report, indent=2) + "\n",
                                                         encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=SOURCES)
    parser.add_argument("--mixtures", type=Path, nargs="+", default=MIXTURES)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    arguments = parser.parse_args()
    print(json.dumps(combine(arguments.sources, arguments.mixtures, arguments.output), indent=2))
