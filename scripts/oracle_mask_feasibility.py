"""Validation-only diagnostic: does an oracle spectral mask help the CNN?

The masks use exact known stems and are not a deployable separator. They are
used only to test whether downstream recognition could benefit from a masking
front end on synthetic mixtures. No model is trained or altered.
"""
from __future__ import annotations

import json
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile

from src.quantasound.dataset import load_manifest
from src.quantasound.features import log_mel_spectrogram
from src.quantasound.inference import load_model


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/generated/ml_mixture_v1/combined_manifest.jsonl"
MODEL = ROOT / "models/experimental/eleven_class_cnn_validation_retuned.pt"
TAXONOMY = ROOT / "data/taxonomy/eleven_class_taxonomy_v1.csv"
OUTPUT = ROOT / "reports/ml_overlap_root_cause_v1"


def _metrics(rows: list[dict], scores: list[np.ndarray], class_ids: list[str],
             thresholds: np.ndarray) -> dict:
    counts = Counter()
    by_class = {class_id: Counter() for class_id in class_ids}
    for row, p in zip(rows, scores):
        truth = set(row["labels"])
        known = set(row["observed_labels"])
        detected = {class_id for class_id, score, threshold in zip(class_ids, p, thresholds)
                    if score >= threshold}
        counts["recordings"] += 1
        counts["all_tagged_detected"] += truth <= detected
        counts["recordings_with_known_negative_fp"] += bool((detected & known) - truth)
        for class_id in known:
            if class_id in truth and class_id in detected:
                counts["tp"] += 1; by_class[class_id]["tp"] += 1
            elif class_id in truth:
                counts["fn"] += 1; by_class[class_id]["fn"] += 1
            elif class_id in detected:
                counts["fp"] += 1; by_class[class_id]["fp"] += 1
            else:
                counts["tn"] += 1; by_class[class_id]["tn"] += 1
    counts["micro_f1"] = 2 * counts["tp"] / max(1, 2 * counts["tp"] + counts["fp"] + counts["fn"])
    counts["precision"] = counts["tp"] / max(1, counts["tp"] + counts["fp"])
    counts["recall"] = counts["tp"] / max(1, counts["tp"] + counts["fn"])
    counts["per_class"] = {class_id: dict(value) for class_id, value in by_class.items()}
    return dict(counts)


def run() -> dict:
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model, checkpoint, _, _ = load_model(MODEL, TAXONOMY, "cpu")
    ids = checkpoint["class_ids"]
    thresholds = np.asarray(checkpoint["thresholds"])
    validation = [row for row in load_manifest(MANIFEST)
                  if row["split"] == "validation" and row.get("synthetic")]
    chosen = []
    for count in (2, 3):
        chosen += sorted((row for row in validation if len(row["mixture_sources"]) == count),
                         key=lambda row: row["recording_id"])[:20]
    window = torch.hann_window(1024)

    def model_scores(audio: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            feature = log_mel_spectrogram(audio.astype(np.float32), 16000)
            return torch.sigmoid(model(feature[None])).numpy()[0]

    scores = {"raw_mixture": [], "oracle_masked_sources_max": [],
              "exact_clean_stems_max": []}
    detail = []
    for row in chosen:
        mix_path = (MANIFEST.parent / row["audio_uri"]).resolve()
        rate, mixture = wavfile.read(mix_path)
        stems = [wavfile.read(mix_path.parent / uri)[1].astype(np.float32)
                 for uri in row["mixture_stem_uris"]]
        if rate != 16000 or mixture.shape != (64000,) or any(
                stem.shape != mixture.shape for stem in stems):
            raise ValueError("Oracle fixture alignment/format mismatch")
        with torch.inference_mode():
            mixture_spectrum = torch.stft(torch.from_numpy(mixture.astype(np.float32)),
                                          n_fft=1024, hop_length=256, window=window,
                                          return_complex=True)
            source_spectra = [torch.stft(torch.from_numpy(stem), n_fft=1024,
                                         hop_length=256, window=window,
                                         return_complex=True) for stem in stems]
            power = [spectrum.abs().square() for spectrum in source_spectra]
            total_power = torch.stack(power).sum(dim=0).clamp_min(1e-12)
            estimated = [torch.istft(mixture_spectrum * source_power / total_power,
                                     n_fft=1024, hop_length=256, window=window,
                                     length=64000).numpy() for source_power in power]
        variants = {"raw_mixture": model_scores(mixture.astype(np.float32)),
                    "oracle_masked_sources_max": np.max([model_scores(audio) for audio in estimated], axis=0),
                    "exact_clean_stems_max": np.max([model_scores(audio) for audio in stems], axis=0)}
        for name, p in variants.items():
            scores[name].append(p)
        detail.append({"recording_id": row["recording_id"],
                       "source_count": len(stems),
                       "tagged_positive_class_ids": row["labels"],
                       "observed_class_ids": row["observed_labels"],
                       "scores_by_method": {name: dict(zip(ids, p.astype(float).tolist()))
                                            for name, p in variants.items()}})
    result = {"split": "validation", "synthetic_mixtures": len(chosen),
              "selection": "First 20 recording IDs for each of two- and three-source validation recipes; fixed before scoring.",
              "oracle_limit": "Masks use exact known stems. This is a privileged feasibility diagnostic, not a deployable source separator, real-audio validation, or ANC.",
              "label_limit": "Weak clip/source tags, not verified audibility or exact-crop ground truth.",
              "checkpoint_sha256": hashlib.sha256(MODEL.read_bytes()).hexdigest(),
              "thresholds_by_class_id": dict(zip(ids, thresholds.tolist())),
              "methods": {name: _metrics(chosen, values, ids, thresholds)
                          for name, values in scores.items()},
              "by_source_count": {str(count): {name: _metrics(
                  [row for row in chosen if len(row["mixture_sources"]) == count],
                  [value for row, value in zip(chosen, values)
                   if len(row["mixture_sources"]) == count], ids, thresholds)
                  for name, values in scores.items()} for count in (2, 3)}}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "oracle_mask_summary.json").write_text(json.dumps(result, indent=2) + "\n",
                                                    encoding="utf-8")
    (OUTPUT / "oracle_mask_details.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in detail), encoding="utf-8")
    return {name: {key: item[key] for key in ("micro_f1", "precision", "recall",
                                            "all_tagged_detected", "recordings_with_known_negative_fp")}
            for name, item in result["methods"].items()}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
