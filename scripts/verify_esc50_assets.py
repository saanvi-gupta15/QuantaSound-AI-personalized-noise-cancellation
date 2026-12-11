"""Verify ESC-50 manifest provenance, split isolation, and mixture stems."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]


def resolve(manifest: Path, uri: str) -> Path:
    path = Path(uri)
    return path if path.is_absolute() else (manifest.parent / path).resolve()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(manifest: Path, verify_hashes: bool = True) -> dict:
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    original_rows = [row for row in rows if not row.get("synthetic")]
    source_split = {row["recording_id"]: row["split"] for row in original_rows}
    seen_groups: dict[str, str] = {}
    source_positive = defaultdict(Counter)
    source_observed = defaultdict(set)
    source_files_missing = []
    hash_mismatches = []
    for row in original_rows:
        previous = seen_groups.setdefault(row["group_id"], row["split"])
        if previous != row["split"]:
            raise ValueError(f"Original source group crosses splits: {row['group_id']}")
        path = resolve(manifest, row["audio_uri"])
        if not path.is_file():
            source_files_missing.append(row["recording_id"])
            continue
        if verify_hashes and row.get("sha256") and sha256(path) != row["sha256"]:
            hash_mismatches.append(row["recording_id"])
        source_positive[row["split"]].update(row["labels"])
        source_observed[row["split"]].update(row.get("observed_labels", row["labels"]))
    if source_files_missing or hash_mismatches:
        raise ValueError(f"Missing source audio={len(source_files_missing)}; SHA-256 mismatches={len(hash_mismatches)}")

    mixture_counts = Counter()
    maximum_reconstruction_error = 0.0
    maximum_snr_error_db = 0.0
    missing_stems = []
    cross_split_mixtures = []
    class_union_errors = []
    for row in (item for item in rows if item.get("synthetic")):
        mixture_counts[row["split"]] += 1
        source_ids = row.get("mixture_sources", [])
        stem_uris = row.get("mixture_stem_uris", [])
        if not source_ids or len(stem_uris) != len(source_ids):
            raise ValueError(f"Mixture source/stem cardinality mismatch: {row['recording_id']}")
        source_rows = [next((source for source in original_rows if source["recording_id"] == source_id), None)
                       for source_id in source_ids]
        if any(source is None or source["split"] != row["split"] for source in source_rows):
            cross_split_mixtures.append(row["recording_id"])
            continue
        if set(row["labels"]) != set().union(*(set(source["labels"]) for source in source_rows)):
            class_union_errors.append(row["recording_id"])
        stem_arrays = []
        stem_missing = False
        for uri in stem_uris:
            path = resolve(manifest, uri)
            if not path.is_file():
                missing_stems.append(str(path))
                stem_missing = True
                break
            rate, data = wavfile.read(path)
            if rate != row["sample_rate"]:
                raise ValueError(f"Unexpected stem sample rate in {path}")
            stem_arrays.append(np.asarray(data, dtype=np.float32))
        if stem_missing:
            continue
        mixture_path = resolve(manifest, row["audio_uri"])
        rate, mixture = wavfile.read(mixture_path)
        if rate != row["sample_rate"]:
            raise ValueError(f"Unexpected mixture sample rate: {row['recording_id']}")
        reconstructed = np.sum(np.stack(stem_arrays), axis=0, dtype=np.float32)
        if reconstructed.shape != mixture.shape:
            raise ValueError(f"Stem length mismatch: {row['recording_id']}")
        maximum_reconstruction_error = max(maximum_reconstruction_error,
                                           float(np.max(np.abs(reconstructed - mixture))))
        reference = int(row.get("mixture_reference_index", 0))
        reference_rms = float(np.sqrt(np.mean(np.square(stem_arrays[reference], dtype=np.float64))))
        measured = []
        for index, stem in enumerate(stem_arrays):
            if index == reference:
                continue
            stem_rms = float(np.sqrt(np.mean(np.square(stem, dtype=np.float64))))
            measured.append(20 * np.log10(reference_rms / stem_rms))
        if measured and len(measured) == len(row.get("mixture_snr_db", [])):
            maximum_snr_error_db = max(maximum_snr_error_db,
                                       max(abs(a - b) for a, b in zip(measured, row["mixture_snr_db"])))
    if cross_split_mixtures or missing_stems or class_union_errors:
        raise ValueError(f"Cross-split mixtures={len(cross_split_mixtures)}; missing stems={len(missing_stems)}; label-union errors={len(class_union_errors)}")
    if maximum_reconstruction_error > 1e-6 or maximum_snr_error_db > 0.1:
        raise ValueError(f"Stem reconstruction/SNR check failed: error={maximum_reconstruction_error}, SNR delta={maximum_snr_error_db} dB")

    positives_by_split = {
        split: {class_id: count for class_id, count in sorted(counts.items())}
        for split, counts in source_positive.items()
    }
    observed_classes = sorted(set().union(*source_observed.values())) if source_observed else []
    coverage = {
        class_id: {split: source_positive[split][class_id] for split in ("train", "validation", "test")}
        for class_id in observed_classes
    }
    missing_positive_support = {class_id: [split for split in ("train", "validation", "test")
                                           if coverage[class_id][split] == 0]
                               for class_id in observed_classes
                               if any(coverage[class_id][split] == 0 for split in ("train", "validation", "test"))}
    if missing_positive_support:
        raise ValueError(f"Mapped classes lack positive examples in one or more splits: {missing_positive_support}")
    return {
        "manifest": str(manifest),
        "source_recordings": len(original_rows),
        "synthetic_mixtures": dict(sorted(mixture_counts.items())),
        "source_groups_by_split": {split: len({row["group_id"] for row in original_rows if row["split"] == split})
                                   for split in ("train", "validation", "test")},
        "mapped_class_count": len(observed_classes),
        "positive_examples_by_class_and_split": coverage,
        "source_hashes_verified": verify_hashes,
        "missing_source_files": len(source_files_missing),
        "missing_stem_files": len(missing_stems),
        "cross_split_mixtures": len(cross_split_mixtures),
        "label_union_errors": len(class_union_errors),
        "max_stem_sum_reconstruction_error": maximum_reconstruction_error,
        "max_snr_record_error_db": maximum_snr_error_db,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/manifests/esc50_experiment.jsonl")
    parser.add_argument("--skip-hash-check", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/esc50_asset_verification.json")
    args = parser.parse_args()
    report = verify(args.manifest, not args.skip_hash_check)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "positive_examples_by_class_and_split"}, indent=2))


if __name__ == "__main__":
    main()
