"""Continue only the horn output of the existing focused QuantaSound CNN.

Uses the original uploader-grouped train/validation feature caches. Never reads
the test split or QS50 recordings. The original checkpoint stays unchanged.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader

try:
    import psutil
except ImportError:  # Memory reporting is optional; training requires no new package.
    psutil = None

from src.quantasound.dataset import ManifestAudioDataset, load_manifest, load_taxonomy
from src.quantasound.model import QuantaSoundCNN
from src.quantasound.train import FeatureCacheDataset

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/manifests/eleven_class_uploader_grouped_v1.jsonl"
TAXONOMY = ROOT / "data/taxonomy/eleven_class_taxonomy_v1.csv"
BASE = ROOT / "models/experimental/eleven_class_cnn.pt"
CACHE = ROOT / "artifacts/eleven_class_uploader_grouped_v1/feature_cache"
DEFAULT_OUTPUT = ROOT / "artifacts/horn_head_v1"
HORN = "/m/0912c9"
BASE_SHA256 = "cf42243a90357ede89787ee8ecae0e522185657cf7eaa7e53046177dbb052c38"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def masked_metrics(y: np.ndarray, mask: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    known = mask.astype(bool)
    truth = y[known].astype(bool)
    score = scores[known]
    pred = score >= threshold
    tp = int(np.sum(truth & pred))
    fn = int(np.sum(truth & ~pred))
    fp = int(np.sum(~truth & pred))
    tn = int(np.sum(~truth & ~pred))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "positive_support": tp + fn, "negative_support": fp + tn,
            "precision": precision, "recall": recall, "f1": f1,
            "false_positive_rate": fp / (fp + tn) if fp + tn else None,
            "average_precision": float(average_precision_score(truth, score)) if truth.any() and (~truth).any() else None}


def read_cache(split: str, manifest_sha: str, taxonomy_sha: str,
               records: list[dict], taxonomy: list[dict]) -> tuple[FeatureCacheDataset, np.ndarray, np.ndarray]:
    metadata = json.loads((CACHE / f"{split}.json").read_text(encoding="utf-8"))
    if metadata["manifest_sha256"] != manifest_sha or metadata["taxonomy_sha256"] != taxonomy_sha:
        raise ValueError(f"{split} cache differs from the frozen training manifest or taxonomy")
    source = ManifestAudioDataset(records, taxonomy, split, MANIFEST.parent)
    if len(source) != metadata["examples"] or tuple(metadata["feature_shape"][1:]) != (1, 128, 251):
        raise ValueError(f"{split} cache shape differs from the manifest")
    # Existing cache reader; verified identity above prevents an accidental rebuild.
    dataset = FeatureCacheDataset(source, CACHE, split, manifest_sha, taxonomy_sha)
    return dataset, np.asarray(dataset.y[:, 7], dtype=np.float32), np.asarray(dataset.mask[:, 7], dtype=np.float32)


def extract_features(model: QuantaSoundCNN, dataset: FeatureCacheDataset) -> np.ndarray:
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
    arrays = []
    model.eval()
    with torch.inference_mode():
        for x, _, _ in loader:
            arrays.append(model.features(x).flatten(1).cpu().numpy())
    return np.concatenate(arrays).astype(np.float32, copy=False)


def run(output: Path, epochs: int = 100, seed: int = 2026,
        lr: float = 1e-3, pos_weight: float = 32.0) -> dict:
    output = output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite an existing candidate directory: {output}")
    if epochs < 1 or lr <= 0 or pos_weight < 1:
        raise ValueError("Epochs, learning rate and positive weight must be positive")
    output.mkdir(parents=True, exist_ok=True)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    started = time.perf_counter()
    process = psutil.Process() if psutil else None
    peak_rss = process.memory_info().rss if process else 0
    base_sha = digest(BASE)
    if base_sha != BASE_SHA256:
        raise ValueError("Focused base checkpoint hash changed")
    checkpoint = torch.load(BASE, map_location="cpu", weights_only=True)
    manifest_sha, taxonomy_sha = digest(MANIFEST), digest(TAXONOMY)
    if checkpoint["training_manifest_sha256"] != manifest_sha or checkpoint["taxonomy_sha256"] != taxonomy_sha:
        raise ValueError("Base checkpoint was not trained on these frozen data versions")
    taxonomy = load_taxonomy(TAXONOMY)
    if [row["class_id"] for row in taxonomy] != checkpoint["class_ids"]:
        raise ValueError("Checkpoint class order differs from taxonomy")
    horn_index = checkpoint["class_ids"].index(HORN)
    if horn_index != 7:
        raise ValueError("Unexpected horn output position")
    records = load_manifest(MANIFEST)
    if any(row["recording_id"].startswith("QS50-") for row in records):
        raise ValueError("Prospective QS50 data must not enter training or validation")
    train_data, train_y, train_mask = read_cache("train", manifest_sha, taxonomy_sha, records, taxonomy)
    val_data, val_y, val_mask = read_cache("validation", manifest_sha, taxonomy_sha, records, taxonomy)
    model = QuantaSoundCNN(11)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    features = {"train": extract_features(model, train_data),
                "validation": extract_features(model, val_data)}
    if process:
        peak_rss = max(peak_rss, process.memory_info().rss)
    train_rows = [row for row in records if row["split"] == "train"]
    if len(train_rows) != len(train_y):
        raise ValueError("Training cache order does not match manifest")
    positive_groups = Counter(row["group_id"] for i, row in enumerate(train_rows)
                              if train_mask[i] and train_y[i])
    pos_count = int(np.sum(train_mask * train_y))
    if pos_count != 28 or len(positive_groups) != 16:
        raise ValueError("Horn-positive training support changed; review training plan")
    sample_weight = np.ones(len(train_y), dtype=np.float32)
    for i, row in enumerate(train_rows):
        if train_mask[i] and train_y[i]:
            sample_weight[i] = (pos_count / len(positive_groups)) / positive_groups[row["group_id"]]
    known = train_mask.astype(bool)
    x_train = torch.from_numpy(features["train"][known])
    y_train = torch.from_numpy(train_y[known]).unsqueeze(1)
    w_train = torch.from_numpy(sample_weight[known]).unsqueeze(1)
    x_val = torch.from_numpy(features["validation"])
    threshold = float(checkpoint["thresholds"][horn_index])
    head = nn.Linear(256, 1)
    with torch.no_grad():
        head.weight.copy_(model.classifier[2].weight[horn_index:horn_index+1])
        head.bias.copy_(model.classifier[2].bias[horn_index:horn_index+1])

    def validate() -> dict:
        head.eval()
        with torch.inference_mode():
            scores = torch.sigmoid(head(x_val)).squeeze(1).numpy()
        return masked_metrics(val_y, val_mask, scores, threshold)

    baseline = validate()
    print(json.dumps({"epoch": 0, "validation": baseline}), flush=True)
    best = {"epoch": 0, "metrics": baseline, "state": copy.deepcopy(head.state_dict())}
    best_trained = None
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    history = []
    for epoch in range(1, epochs+1):
        head.train()
        optimizer.zero_grad(set_to_none=True)
        logits = head(x_train)
        terms = nn.functional.binary_cross_entropy_with_logits(
            logits, y_train, reduction="none", pos_weight=torch.tensor([pos_weight]))
        loss = (terms * w_train).mean()
        loss.backward()
        optimizer.step()
        metrics = validate()
        history.append({"epoch": epoch, "train_weighted_bce": float(loss.detach()),
                        "validation": metrics})
        # Selection uses only the frozen validation split and the saved threshold.
        key = (metrics["f1"], metrics["average_precision"] or 0.0, -metrics["fp"])
        best_key = (best["metrics"]["f1"], best["metrics"]["average_precision"] or 0.0,
                    -best["metrics"]["fp"])
        if key > best_key:
            best = {"epoch": epoch, "metrics": metrics, "state": copy.deepcopy(head.state_dict())}
        if best_trained is None or key > (
                best_trained["metrics"]["f1"], best_trained["metrics"]["average_precision"] or 0.0,
                -best_trained["metrics"]["fp"]):
            best_trained = {"epoch": epoch, "metrics": metrics,
                            "state": copy.deepcopy(head.state_dict())}
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(json.dumps({"epoch": epoch, "train_weighted_bce": float(loss.detach()),
                              "validation_f1": metrics["f1"], "validation_tp": metrics["tp"],
                              "validation_fp": metrics["fp"], "best_epoch": best["epoch"]}), flush=True)
        if process:
            peak_rss = max(peak_rss, process.memory_info().rss)

    # Keep a trained trial even when validation favors the original checkpoint.
    candidate_available = best["epoch"] > 0 and best["metrics"]["f1"] > baseline["f1"] and (
        best["metrics"]["false_positive_rate"] is not None and
        best["metrics"]["false_positive_rate"] <= 0.10)
    chosen = best if candidate_available else best_trained
    candidate_path = None
    candidate_sha = None
    if chosen is not None:
        candidate = copy.deepcopy(checkpoint)
        candidate.pop("optimizer_state_dict", None)  # Base optimizer is not valid for this head-only continuation.
        state = {key: value.detach().cpu().clone() for key, value in checkpoint["model_state_dict"].items()}
        state["classifier.2.weight"][horn_index] = chosen["state"]["weight"][0]
        state["classifier.2.bias"][horn_index] = chosen["state"]["bias"][0]
        candidate["model_state_dict"] = state
        candidate["initialization"] = "continued_from_team_trained_focused_checkpoint"
        candidate["horn_head_fine_tune"] = {
            "base_checkpoint_sha256": base_sha, "class_id": HORN, "output_index": horn_index,
            "manifest_sha256": manifest_sha, "taxonomy_sha256": taxonomy_sha,
            "train_positive_rows": pos_count, "train_positive_uploader_groups": len(positive_groups),
            "validation_positive_rows": int(np.sum(val_y * val_mask)),
            "seed": seed, "epochs_run": epochs, "selected_epoch": chosen["epoch"],
            "learning_rate": lr, "positive_weight": pos_weight,
            "selection": "maximum horn F1 at unchanged saved threshold, then AP, then fewer FP, on existing validation split only",
            "qs50_used_for_training_or_selection": False,
            "passed_validation_gate": candidate_available}
        if candidate["thresholds"] != checkpoint["thresholds"]:
            raise AssertionError("Saved thresholds must remain unchanged")
        for key in state:
            if key == "classifier.2.weight":
                assert torch.equal(state[key][:horn_index], checkpoint["model_state_dict"][key][:horn_index])
                assert torch.equal(state[key][horn_index+1:], checkpoint["model_state_dict"][key][horn_index+1:])
            elif key == "classifier.2.bias":
                assert torch.equal(state[key][:horn_index], checkpoint["model_state_dict"][key][:horn_index])
                assert torch.equal(state[key][horn_index+1:], checkpoint["model_state_dict"][key][horn_index+1:])
            else:
                assert torch.equal(state[key], checkpoint["model_state_dict"][key])
        candidate_path = output / ("eleven_class_horn_head_candidate.pt" if candidate_available
                                   else "eleven_class_horn_head_rejected_trial.pt")
        torch.save(candidate, candidate_path)
        candidate_sha = digest(candidate_path)

    report = {"status": ("experimental_candidate" if candidate_available else
                         "trained_trial_rejected_on_validation"),
              "candidate_meets_validation_gate": candidate_available,
              "candidate_deployed": False, "base_checkpoint": str(BASE.relative_to(ROOT)),
              "base_checkpoint_sha256": base_sha,
              "candidate_checkpoint": str(candidate_path.relative_to(ROOT)) if candidate_path else None,
              "candidate_sha256": candidate_sha,
              "manifest_sha256": manifest_sha, "taxonomy_sha256": taxonomy_sha,
              "architecture": "unchanged QuantaSoundCNN 11 outputs; only Vehicle horn classifier row updated",
              "checkpoint_thresholds_unchanged": True, "pretrained_external_weights": False,
              "test_rows_parsed_for_manifest_integrity": True,
              "test_audio_or_feature_cache_read": False,
              "test_labels_used_for_training_or_selection": False,
              "qs50_used_for_training_or_selection": False,
              "training_horn_positive_rows": pos_count,
              "training_horn_positive_uploader_groups": len(positive_groups),
              "training_horn_known_negative_rows": int(np.sum(train_mask) - pos_count),
              "validation_horn_positive_rows": int(np.sum(val_y * val_mask)),
              "validation_horn_known_negative_rows": int(np.sum(val_mask) - np.sum(val_y * val_mask)),
              "baseline_validation": baseline, "selected_epoch": chosen["epoch"] if chosen else None,
              "selected_validation": chosen["metrics"] if chosen else None, "epochs_run": epochs,
              "learning_rate": lr, "positive_weight": pos_weight,
              "validation_gate": "F1 above base at unchanged threshold and false-positive rate <= 0.10",
              "selection_basis": "horn validation F1, then AP, then fewer FP; all at saved threshold",
              "cpu_seconds": round(time.perf_counter()-started, 3),
              "peak_process_rss_mb": round(peak_rss / 2**20, 1) if process else None,
              "limitation": "Only 28 weakly tagged horn-positive train rows from 16 uploaders and 8 validation positives; candidate is research-only and QS50 diagnostics are previously exposed."}
    (output / "training_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (output / "epoch_history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("status", "candidate_meets_validation_gate", "selected_epoch",
                                             "baseline_validation", "selected_validation", "candidate_sha256",
                                             "cpu_seconds", "peak_process_rss_mb")}, indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--positive-weight", type=float, default=32.0)
    args = parser.parse_args()
    run(args.output, args.epochs, args.seed, args.learning_rate, args.positive_weight)


if __name__ == "__main__":
    main()
