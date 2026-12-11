"""Compare zero-retraining inference options on ESC-50's grouped split.

Select by validation micro F1. Inspect the test split only for the selected
configuration. This is exploratory because the existing checkpoint and test
results have already been examined during model development.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile
from sklearn.metrics import f1_score

from src.quantasound.dataset import load_manifest
from src.quantasound.features import log_mel_spectrogram
from src.quantasound.inference import load_model


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/manifests/esc50_experiment.jsonl"
TAXONOMY = ROOT / "data/taxonomy/quantasound_taxonomy.csv"
CHECKPOINT = ROOT / "models/esc50_custom_cnn.pt"
REPORT = ROOT / "reports/esc50/postprocessing_experiment.json"


def read_audio(row: dict) -> tuple[int, np.ndarray]:
    path = (MANIFEST.parent / row["audio_uri"]).resolve()
    rate, audio = wavfile.read(path)
    if np.issubdtype(audio.dtype, np.integer):
        scale = max(abs(np.iinfo(audio.dtype).min), np.iinfo(audio.dtype).max)
        audio = audio.astype(np.float32) / scale
    else:
        audio = audio.astype(np.float32)
    return int(rate), audio


def get_window_scores(rows: list[dict], model: torch.nn.Module) -> tuple[np.ndarray, np.ndarray]:
    first_scores = []
    last_scores = []
    pending = []
    torch.set_num_threads(min(4, torch.get_num_threads()))
    with torch.inference_mode():
        for row in rows:
            rate, audio = read_audio(row)
            # The saved model always sees four seconds. ESC-50 clips are five
            # seconds, so these two windows cover the whole original clip.
            pending.append(log_mel_spectrogram(audio, rate))
            pending.append(log_mel_spectrogram(audio[rate:], rate))
            if len(pending) >= 32:
                scores = torch.sigmoid(model(torch.stack(pending))).numpy()
                first_scores.extend(scores[0::2]); last_scores.extend(scores[1::2])
                pending.clear()
        if pending:
            scores = torch.sigmoid(model(torch.stack(pending))).numpy()
            first_scores.extend(scores[0::2]); last_scores.extend(scores[1::2])
    return np.asarray(first_scores), np.asarray(last_scores)


def adjust_probabilities(probabilities: np.ndarray, prior: np.ndarray, alpha: float) -> np.ndarray:
    if alpha == 0:
        return probabilities
    eps = 1e-6
    p = np.clip(probabilities, eps, 1 - eps)
    q = np.clip(prior, eps, 1 - eps)
    logits = np.log(p / (1 - p)) - alpha * np.log(q / (1 - q))
    return 1 / (1 + np.exp(-logits))


def choose_thresholds(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    grid = np.arange(0.1, 0.91, 0.05)
    chosen = []
    for j in range(y.shape[1]):
        scores = [f1_score(y[:, j], p[:, j] >= threshold, zero_division=0) for threshold in grid]
        chosen.append(float(grid[int(np.argmax(scores))]))
    return np.asarray(chosen)


def summarize(y: np.ndarray, p: np.ndarray, thresholds: np.ndarray) -> dict:
    predicted = p >= thresholds
    rank = np.argsort(p, axis=1)[:, ::-1]
    true = np.argmax(y, axis=1)
    return {
        "micro_f1": float(f1_score(y.ravel(), predicted.ravel(), zero_division=0)),
        "top1_accuracy": float(np.mean(rank[:, 0] == true)),
        "top1_correct": int(np.sum(rank[:, 0] == true)),
        "top3_accuracy": float(np.mean(np.any(rank[:, :3] == true[:, None], axis=1))),
        "examples": len(y),
    }


def main() -> None:
    records = load_manifest(MANIFEST)
    model, checkpoint, taxonomy, _ = load_model(CHECKPOINT, TAXONOMY, "cpu")
    all_ids = [row["class_id"] for row in taxonomy]
    trained_ids = checkpoint["trained_class_ids"]
    indices = np.asarray([all_ids.index(class_id) for class_id in trained_ids])
    train = [row for row in records if row["split"] == "train"]
    validation = [row for row in records if row["split"] == "validation"]
    test = [row for row in records if row["split"] == "test"]
    prior = np.asarray([sum(class_id in row["labels"] for row in train) / len(train)
                        for class_id in trained_ids])
    y_val = np.asarray([[float(class_id in row["labels"]) for class_id in trained_ids]
                        for row in validation])
    val_first, val_last = get_window_scores(validation, model)
    val_first = val_first[:, indices]; val_last = val_last[:, indices]
    pools = {"first4": val_first, "mean2": (val_first + val_last) / 2,
             "max2": np.maximum(val_first, val_last)}
    candidates = []
    for pool_name, pooled in pools.items():
        for alpha in (0.0, 0.5, 1.0):
            p = adjust_probabilities(pooled, prior, alpha)
            thresholds = choose_thresholds(y_val, p)
            metrics = summarize(y_val, p, thresholds)
            candidates.append({"pool": pool_name, "prior_alpha": alpha,
                               "validation": metrics, "thresholds": thresholds.tolist()})
    # Primary selection metric is multi-label micro F1, with first4/no
    # adjustment winning exact ties to avoid gratuitous deployment changes.
    candidates.sort(key=lambda c: (-c["validation"]["micro_f1"],
                                   c["pool"] != "first4", c["prior_alpha"]))
    winner = candidates[0]
    test_first, test_last = get_window_scores(test, model)
    test_first = test_first[:, indices]; test_last = test_last[:, indices]
    test_pool = {"first4": test_first, "mean2": (test_first + test_last) / 2,
                 "max2": np.maximum(test_first, test_last)}[winner["pool"]]
    test_p = adjust_probabilities(test_pool, prior, winner["prior_alpha"])
    y_test = np.asarray([[float(class_id in row["labels"]) for class_id in trained_ids]
                         for row in test])
    winner["test"] = summarize(y_test, test_p, np.asarray(winner["thresholds"]))
    report = {
        "protocol": "Select zero-retraining pooling/prior adjustment using validation micro F1; evaluate selected candidate on test once.",
        "exploratory_warning": "The held-out test set was already inspected in earlier development; these are exploratory results, not a fresh blind test.",
        "source_group_split": True,
        "train_prior_min": float(prior.min()), "train_prior_max": float(prior.max()),
        "input_sample_rate": 16000, "window_duration_s": 4.0,
        "windows_start_s": [0.0, 1.0],
        "mapping_unique_classes": len(set(trained_ids)),
        "candidates": candidates,
        "selected": {k: v for k, v in winner.items() if k != "thresholds"},
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"validation_candidates": [{"pool": c["pool"],
                  "prior_alpha": c["prior_alpha"], **c["validation"]} for c in candidates],
                  "selected": report["selected"], "report": str(REPORT)}, indent=2))


if __name__ == "__main__":
    main()
