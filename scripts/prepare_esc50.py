"""Create a provenance-rich, fold-safe QuantaSound manifest from ESC-50."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]


def assign_group_splits(source_rows: list[dict], mapped: dict[str, str]) -> tuple[dict[str, str], int, dict]:
    usable = [row for row in source_rows if row["category"] in mapped]
    groups = np.asarray([row["src_file"] for row in usable])
    categories = np.asarray([row["category"] for row in usable])
    class_names = sorted(mapped)
    class_totals = {category: int(np.sum(categories == category)) for category in class_names}
    best = None
    for seed in range(1000):
        train_validation, test = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
                                      .split(np.arange(len(usable)), groups=groups))
        train_relative, validation_relative = next(
            GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed + 10000)
            .split(train_validation, groups=groups[train_validation]))
        train = train_validation[train_relative]
        validation = train_validation[validation_relative]
        indices = {"train": train, "validation": validation, "test": test}
        counts = {split: {category: int(np.sum(categories[idx] == category))
                          for category in class_names} for split, idx in indices.items()}
        if min(counts["train"].values()) < 10 or min(counts["validation"].values()) < 3 or min(counts["test"].values()) < 3:
            continue
        score = 0.0
        for split, fraction in (("train", 0.6), ("validation", 0.2), ("test", 0.2)):
            score += sum(abs(counts[split][category] - class_totals[category] * fraction) /
                         max(class_totals[category] * fraction, 1.0) for category in class_names)
            score += abs(len(indices[split]) / len(usable) - fraction) / fraction
        if best is None or score < best[0]:
            split_by_group = {}
            for split, idx in indices.items():
                for row_index in idx:
                    split_by_group[usable[int(row_index)]["src_file"]] = split
            best = (score, seed, split_by_group, counts, indices)
    if best is None:
        raise ValueError("Could not find a source-group split with >=10 train and >=3 validation/test positives per mapped class")
    score, seed, split_by_group, counts, indices = best
    profile = {
        "split_seed": seed,
        "split_score": round(float(score), 4),
        "recordings_by_split": {split: len(idx) for split, idx in indices.items()},
        "source_groups_by_split": {split: len({usable[int(i)]["src_file"] for i in idx})
                                   for split, idx in indices.items()},
        "per_category_positive_range_by_split": {
            split: {"min": min(values.values()), "max": max(values.values())}
            for split, values in counts.items()
        },
    }
    return split_by_group, seed, profile


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare(dataset_root: Path, output: Path, taxonomy_path: Path, mapping_path: Path) -> dict:
    archive = dataset_root.parent / "esc50-master.zip"
    version = "unversioned local ESC-50 copy"
    if archive.is_file():
        with zipfile.ZipFile(archive) as source_zip:
            version = source_zip.comment.decode("utf-8") or version
    meta_path = dataset_root / "meta" / "esc50.csv"
    audio_dir = dataset_root / "audio"
    if not meta_path.is_file() or not audio_dir.is_dir():
        raise FileNotFoundError(f"Expected meta/esc50.csv and audio/ under {dataset_root}")

    with taxonomy_path.open(encoding="utf-8-sig", newline="") as stream:
        taxonomy = {row["display_name"]: row["class_id"] for row in csv.DictReader(stream)}
    with mapping_path.open(encoding="utf-8-sig", newline="") as stream:
        mappings = {row["esc50_category"]: row for row in csv.DictReader(stream)}
    mapped = {}
    for category, row in mappings.items():
        display_name = row["audioset_display_name"].strip()
        if display_name:
            if display_name not in taxonomy:
                raise ValueError(f"Mapping target is absent from taxonomy: {display_name!r}")
            mapped[category] = taxonomy[display_name]

    with meta_path.open(encoding="utf-8-sig", newline="") as stream:
        source_rows = list(csv.DictReader(stream))
    unknown_categories = sorted({row["category"] for row in source_rows} - set(mappings))
    if unknown_categories:
        raise ValueError(f"ESC-50 categories need explicit mapping decisions: {unknown_categories}")

    split_by_group, split_seed, split_profile = assign_group_splits(source_rows, mapped)
    observed = sorted(set(mapped.values()))
    records = []
    skipped = Counter()
    for source in source_rows:
        category = source["category"]
        if category not in mapped:
            skipped[category] += 1
            continue
        source_group = f"ESC-50:{source['src_file']}"
        split = split_by_group[source["src_file"]]
        audio_path = audio_dir / source["filename"]
        sample_rate, audio = wavfile.read(audio_path, mmap=True)
        channels = 1 if audio.ndim == 1 else int(audio.shape[1])
        duration = float(audio.shape[0] / sample_rate)
        records.append({
            "recording_id": f"ESC-50:{source['filename']}",
            "group_id": source_group,
            "dataset": "ESC-50",
            "dataset_version": version,
            "source_id": f"Freesound:{source['src_file']}",
            "audio_uri": Path(__import__("os").path.relpath(audio_path, output.parent)).as_posix(),
            "sha256": sha256(audio_path),
            "sample_rate": int(sample_rate),
            "channels": channels,
            "duration_s": duration,
            "labels": [mapped[category]],
            "label_completeness": "weak",
            "observed_labels": observed,
            "label_source": (f"ESC-50 meta/esc50.csv category={category}; benchmark_fold={source['fold']}; "
                             "source-group split; see esc50_audioset_mapping.csv"),
            "license": "CC BY-NC 3.0 (ESC-50 dataset); underlying Freesound terms apply",
            "attribution": f"ESC-50 / Freesound source {source['src_file']}",
            "split": split,
        })

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    return {
        "dataset": "ESC-50",
        "recordings_written": len(records),
        "skipped_unmapped_recordings": sum(skipped.values()),
        "skipped_by_category": dict(sorted(skipped.items())),
        "mapped_categories": sorted(mapped),
        "mapped_unique_audioset_classes": len(observed),
        "observed_class_ids": observed,
        "recordings_by_split": dict(sorted(Counter(row["split"] for row in records).items())),
        "groups_by_split": {
            split: len({row["group_id"] for row in records if row["split"] == split})
            for split in ("train", "validation", "test")
        },
        "label_semantics": "Weak labels; negative evidence is limited to the explicitly observed mapped ESC-50 subset.",
        "split_strategy": "Deterministic source-group stratification; all excerpts from one src_file stay together, with >=3 positives per mapped class in validation and test.",
        "benchmark_folds_used_as_split": False,
        "split_profile": split_profile,
        "output": str(output),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "data/raw/ESC-50-master")
    parser.add_argument("--output", type=Path, default=ROOT / "data/manifests/esc50_source_recordings.jsonl")
    parser.add_argument("--taxonomy", type=Path, default=ROOT / "data/taxonomy/quantasound_taxonomy.csv")
    parser.add_argument("--mapping", type=Path, default=ROOT / "data/taxonomy/esc50_audioset_mapping.csv")
    args = parser.parse_args()
    print(json.dumps(prepare(args.dataset_root, args.output, args.taxonomy, args.mapping), indent=2))


if __name__ == "__main__":
    main()
