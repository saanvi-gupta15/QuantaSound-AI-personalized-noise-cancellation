"""Read-only error, label-mask and time-frequency audit of focused mixtures.

Acoustic energy and spectral dominance are proxies, never proof that a human
can perceive a weakly tagged event. No checkpoint or threshold is changed.
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import stft

from src.quantasound.dataset import load_manifest, load_taxonomy


ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "data/manifests/eleven_class_uploader_grouped_v1.jsonl"
MANIFEST = ROOT / "data/generated/ml_mixture_v1/combined_manifest.jsonl"
TAXONOMY = ROOT / "data/taxonomy/eleven_class_taxonomy_v1.csv"
RESULTS = ROOT / "reports/ml_temporal_source_aware_v2"
OUTPUT = ROOT / "reports/ml_overlap_root_cause_v1"
PROFILES = {"active_cnn": "frozen_active",
            "clip_source_aware": "isolated_validation_tuned",
            "temporal_isolated": "isolated_validation_tuned",
            "temporal_source_aware": "isolated_validation_tuned"}


def _load_prediction_details(split: str, profile: str = "active_cnn") -> dict:
    path = RESULTS / f"{split}_predictions.jsonl"
    return {row["recording_id"]: row for line in path.open(encoding="utf-8")
            if (row := json.loads(line))["profile"] == profile and
            row["mode"] == PROFILES[profile]}


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze() -> dict:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    originals = {row["recording_id"]: row for row in load_manifest(SOURCES)}
    rows = [row for row in load_manifest(MANIFEST) if row.get("synthetic")]
    taxonomy = load_taxonomy(TAXONOMY)
    class_names = {row["class_id"]: row["display_name"] for row in taxonomy}

    # Class-wise missed tags and false alarms, using the frozen comparison.
    per_class = list(csv.DictReader((RESULTS / "per_class_results.csv").open(encoding="utf-8")))
    classwise = []
    for row in per_class:
        if row["category"] not in {"two_source", "three_source"} or (
                PROFILES.get(row["profile"]) != row["threshold_mode"]):
            continue
        classwise.append({key: row[key] for key in (
            "split", "profile", "category", "class_id", "class_name", "support",
            "known_negatives", "tp", "fp", "fn", "tn", "precision", "recall", "f1")})
    _write_csv(OUTPUT / "classwise_mixture_errors.csv", classwise)

    label_counts = Counter()
    mask_counts = defaultdict(list)
    tf_rows = []
    by_split = {split: _load_prediction_details(split) for split in ("validation", "test")}
    for row in rows:
        split = row["split"]
        components = [originals[rec] for rec in row["mixture_sources"]]
        n = len(components)
        if any(source["split"] != split for source in components):
            raise ValueError("Component/source split mismatch")
        if len({source["source_id"] for source in components}) != n or len(
                {source["group_id"] for source in components}) != n:
            raise ValueError("Repeated source or uploader/session in a mixture")
        positive = set().union(*(set(source["labels"]) for source in components))
        observed = set.intersection(*(set(source.get("observed_labels", source["labels"]))
                                      for source in components)) | positive
        if set(row["labels"]) != positive or set(row["observed_labels"]) != observed:
            raise ValueError("Weak positive/unknown propagation mismatch")
        label_counts[(split, n, "mixtures")] += 1
        label_counts[(split, n, "fully_observed")] += len(observed) == len(taxonomy)
        label_counts[(split, n, "source_rows_with_weak_labels")] += sum(
            source["label_completeness"] == "weak" for source in components)
        mask_counts[(split, n)].append({"positive": len(positive), "observed": len(observed),
                                         "known_negative": len(observed - positive),
                                         "unknown": len(taxonomy) - len(observed)})
        if split != "validation":
            continue  # Spectral/audibility diagnostics do not guide from test recordings.
        mixture_path = (MANIFEST.parent / row["audio_uri"]).resolve()
        rate, mixture = wavfile.read(mixture_path)
        if rate != 16000 or mixture.shape != (64000,):
            raise ValueError("Unexpected analysis WAV format")
        stems = [wavfile.read(mixture_path.parent / uri)[1].astype(np.float32)
                 for uri in row["mixture_stem_uris"]]
        magnitudes = np.stack([np.abs(stft(stem, fs=16000, nperseg=1024,
                                             noverlap=768, boundary="zeros")[2])
                               for stem in stems])
        total = magnitudes.sum(axis=0)
        salient = total >= np.quantile(total, .75)
        dominance = np.argmax(magnitudes, axis=0)
        mix_rms = float(np.sqrt(np.mean(np.square(mixture, dtype=np.float64))))
        for source_index, (source, stem) in enumerate(zip(components, stems)):
            rms = float(np.sqrt(np.mean(np.square(stem, dtype=np.float64))))
            if rms <= 1e-8 or mix_rms <= 1e-8:
                raise ValueError("Silent source contribution")
            ratio = 20 * np.log10(rms / mix_rms)
            quarter_second_rms = np.sqrt(np.mean(np.square(stem.reshape(16, 4000),
                                                        dtype=np.float64), axis=1))
            active_quarters = int(np.sum(quarter_second_rms >=
                                         max(1e-8, float(quarter_second_rms.max()) * .1)))
            tf_rows.append({"recording_id": row["recording_id"], "split": split,
                            "source_count": n, "source_recording_id": source["recording_id"],
                            "source_labels": ",".join(sorted(class_names[c] for c in source["labels"])),
                            "stem_rms_relative_to_mixture_db": float(ratio),
                            "active_duration_proxy_s": .25 * active_quarters,
                            "dominant_salient_tf_bin_fraction": float(np.mean(dominance[salient] == source_index)),
                            "stem_spectral_energy_fraction": float(
                                np.sum(magnitudes[source_index] ** 2) /
                                max(1e-12, np.sum(magnitudes ** 2))),
                            "any_tagged_class_missed_by_active": bool(
                                set(source["labels"]) & set(by_split[split][row["recording_id"]][
                                    "missed_tagged_class_ids"]))})
    _write_csv(OUTPUT / "validation_stem_time_frequency_audit.csv", tf_rows)

    label_summary = {}
    for (split, n), examples in sorted(mask_counts.items()):
        label_summary[f"{split}:{n}_source"] = {
            "mixtures": len(examples),
            "source_rows_with_weak_labels": label_counts[(split, n, "source_rows_with_weak_labels")],
            "fully_observed_rows": label_counts[(split, n, "fully_observed")],
            "mean_positive_classes": float(np.mean([item["positive"] for item in examples])),
            "mean_known_negative_classes": float(np.mean([item["known_negative"] for item in examples])),
            "mean_unknown_classes": float(np.mean([item["unknown"] for item in examples])),
            "rows_without_known_negative": sum(item["known_negative"] == 0 for item in examples)}

    # Weak-tag co-occurrence error counts are descriptive; combinations repeat sources.
    combinations = Counter()
    for row in rows:
        if row["split"] == "train":
            continue
        detail = by_split[row["split"]][row["recording_id"]]
        combination = "+".join(sorted(class_names[class_id] for class_id in row["labels"]))
        combinations[(row["split"], len(row["mixture_sources"]), combination,
                      bool(detail["missed_tagged_class_ids"]))] += 1
    combo_rows = []
    grouped = defaultdict(lambda: [0, 0])
    for (split, n, combination, missed), count in combinations.items():
        grouped[(split, n, combination)][int(missed)] += count
    for (split, n, combination), (all_found, some_missed) in sorted(grouped.items()):
        combo_rows.append({"split": split, "source_count": n, "weak_tag_combination": combination,
                           "all_tagged_detected": all_found, "one_or_more_missed": some_missed})
    _write_csv(OUTPUT / "weak_tag_combination_errors.csv", combo_rows)

    # A detection on an unobserved class is neither a verified TP nor FP.
    unverified = {}
    for split in ("validation", "test"):
        comparison = json.loads((RESULTS / f"{split}_comparison.json").read_text(encoding="utf-8"))
        manifest_rows = {row["recording_id"]: row for row in rows if row["split"] == split}
        for profile, mode in PROFILES.items():
            thresholds = comparison["profiles"][profile]["modes"][mode]["thresholds_by_class_id"]
            predictions = _load_prediction_details(split, profile)
            for n in (2, 3):
                hits = []
                for row in manifest_rows.values():
                    if len(row["mixture_sources"]) != n:
                        continue
                    known = set(row["observed_labels"])
                    hits.append(sum(score >= thresholds[class_id] and class_id not in known
                                    for class_id, score in predictions[row["recording_id"]][
                                        "scores_by_class_id"].items()))
                unverified[f"{split}:{profile}:{n}_source"] = {
                    "recordings": len(hits), "detections_on_unknown_class_decisions": sum(hits),
                    "recordings_with_unknown_class_detection": sum(value > 0 for value in hits)}
    (OUTPUT / "unverified_detections.json").write_text(json.dumps(unverified, indent=2) + "\n",
                                                       encoding="utf-8")

    audit = {"label_masks": label_summary,
             "exact_crop_human_verified_positives": 0,
             "exact_crop_human_verified_negatives": 0,
             "label_limit": "Source tags and benchmark absences are weak; propagation correctness is not audibility or ground-truth verification.",
             "audibility_limit": "Stem RMS and time-frequency dominance are acoustic proxies, not blinded human audibility judgements.",
             "time_frequency_validation_sources": len(tf_rows)}
    (OUTPUT / "audit_summary.json").write_text(json.dumps(audit, indent=2) + "\n",
                                                encoding="utf-8")
    return audit


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=2))
