"""Frozen-encoder ablation: clip/temporal heads with or without source supervision.

No frame-level class labels are invented. Temporal frame scores learn only from
masked clip labels. Stem energy is an audibility proxy, not a listening review.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

from src.quantasound.dataset import ManifestAudioDataset, load_manifest, load_taxonomy
from src.quantasound.features import log_mel_spectrogram
from src.quantasound.temporal_experiment import (
    ClipResidualHead, FrozenFocusedEncoder, TemporalResidualHead,
)
from src.quantasound.train import FeatureCacheDataset, evaluate, seed_everything
from scripts.retune_eleven_class_thresholds import GRID


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/generated/ml_mixture_v1/combined_manifest.jsonl"
SOURCES = ROOT / "data/manifests/eleven_class_uploader_grouped_v1.jsonl"
TAXONOMY = ROOT / "data/taxonomy/eleven_class_taxonomy_v1.csv"
ACTIVE = ROOT / "models/experimental/eleven_class_cnn_validation_retuned.pt"
FEATURE_CACHE = ROOT / "artifacts/ml_mixture_v1/feature_cache"
OUTPUT = ROOT / "artifacts/ml_temporal_source_aware_v1"
REPORTS = ROOT / "reports/ml_temporal_source_aware_v1"
VARIANTS = {"clip_source_aware": ("clip", True),
            "temporal_isolated": ("temporal", False),
            "temporal_source_aware": ("temporal", True)}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkpoint() -> dict:
    return torch.load(ACTIVE, map_location="cpu", weights_only=True)


def _split_source(split: str):
    taxonomy = load_taxonomy(TAXONOMY)
    source = ManifestAudioDataset(load_manifest(MANIFEST), taxonomy, split, MANIFEST.parent)
    cache = FeatureCacheDataset(source, FEATURE_CACHE, split, sha(MANIFEST), sha(TAXONOMY))
    return source, cache, taxonomy


def prepare(split: str, output: Path = OUTPUT) -> dict:
    """Cache active encoder sequences; test is prepared only on explicit request."""
    if split not in {"train", "validation", "test"}:
        raise ValueError("Invalid split")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    seed_everything(2026)
    source, cache, taxonomy = _split_source(split)
    base = checkpoint()
    identity = {"split": split, "manifest_sha256": sha(MANIFEST),
                "taxonomy_sha256": sha(TAXONOMY), "encoder_checkpoint_sha256": sha(ACTIVE),
                "rows": len(source)}
    directory = output / "encoder_cache" / split
    metadata_path = directory / "metadata.json"
    required = [directory / name for name in ("sequences.npy", "targets.npy",
                "masks.npy", "source_counts.npy", "recording_ids.json", "mixture_indices.npy")]
    if split == "train":
        required += [directory / name for name in ("stem_sequences.npy", "stem_targets.npy",
                     "stem_masks.npy")]
    if metadata_path.is_file() and all(
            json.loads(metadata_path.read_text(encoding="utf-8")).get(k) == v
            for k, v in identity.items()) and all(path.is_file() for path in required):
        return json.loads(metadata_path.read_text(encoding="utf-8"))
    directory.mkdir(parents=True, exist_ok=True)
    encoder = FrozenFocusedEncoder(base).eval()
    sequences = np.lib.format.open_memmap(directory / "sequences.npy", mode="w+",
                                          dtype=np.float16, shape=(len(source), 15, 256))
    loader = DataLoader(cache, batch_size=32, shuffle=False)
    offset = 0
    with torch.inference_mode():
        for features, _, _ in loader:
            result = encoder(features).numpy().astype(np.float16)
            sequences[offset:offset + len(result)] = result
            offset += len(result)
    sequences.flush()
    np.save(directory / "targets.npy", np.asarray(cache.y, dtype=np.uint8))
    np.save(directory / "masks.npy", np.asarray(cache.mask, dtype=np.uint8))
    kinds = np.array([0 if not row.get("synthetic") else len(row["mixture_sources"])
                      for row in source.records], dtype=np.uint8)
    np.save(directory / "source_counts.npy", kinds)
    (directory / "recording_ids.json").write_text(
        json.dumps([row["recording_id"] for row in source.records]), encoding="utf-8")

    # The source-aware variants use exact aligned stems, not fabricated frame labels.
    mixture_indices = np.flatnonzero(kinds > 0)
    np.save(directory / "mixture_indices.npy", mixture_indices.astype(np.int32))
    if split == "train":
        source_by_id = {row["recording_id"]: row for row in load_manifest(SOURCES)}
        label_dataset = ManifestAudioDataset([], taxonomy, split, SOURCES.parent)
        stem_sequences = np.lib.format.open_memmap(
            directory / "stem_sequences.npy", mode="w+", dtype=np.float16,
            shape=(len(mixture_indices), 3, 15, 256))
        stem_targets = np.zeros((len(mixture_indices), 3, 11), dtype=np.uint8)
        stem_masks = np.zeros_like(stem_targets)
        proxy_db = []
        with torch.inference_mode():
            for mix_index, row_index in enumerate(mixture_indices):
                row = source.records[int(row_index)]
                mixture_path = (MANIFEST.parent / row["audio_uri"]).resolve()
                _, mix_audio = wavfile.read(mixture_path)
                mix_rms = float(np.sqrt(np.mean(np.square(mix_audio, dtype=np.float64))))
                for stem_index, (source_id, stem_uri) in enumerate(zip(
                        row["mixture_sources"], row["mixture_stem_uris"])):
                    stem_path = mixture_path.parent / stem_uri
                    rate, stem = wavfile.read(stem_path)
                    if rate != 16000 or stem.shape != (64000,):
                        raise ValueError(f"Invalid aligned stem: {stem_path}")
                    stem_rms = float(np.sqrt(np.mean(np.square(stem, dtype=np.float64))))
                    if stem_rms <= 1e-8 or mix_rms <= 1e-8:
                        raise ValueError("Silent source stem or mixture")
                    proxy_db.append(20 * math.log10(stem_rms / mix_rms))
                    feature = log_mel_spectrogram(stem.astype(np.float32), rate)
                    stem_sequences[mix_index, stem_index] = encoder(feature[None]).numpy()[0]
                    target, observed = label_dataset._labels(source_by_id[source_id])
                    stem_targets[mix_index, stem_index] = target.numpy().astype(np.uint8)
                    stem_masks[mix_index, stem_index] = observed.numpy().astype(np.uint8)
                if (mix_index + 1) % 40 == 0:
                    print(f"Encoded train stems: {mix_index + 1}/{len(mixture_indices)}", flush=True)
        stem_sequences.flush()
        np.save(directory / "stem_targets.npy", stem_targets)
        np.save(directory / "stem_masks.npy", stem_masks)
        identity["stem_count"] = int(np.sum(stem_masks.any(axis=2)))
        identity["stem_rms_relative_to_mixture_db"] = {
            "minimum": float(np.min(proxy_db)), "median": float(np.median(proxy_db)),
            "maximum": float(np.max(proxy_db))}
        identity["audibility_limit"] = "RMS ratio is an acoustic proxy; no perceptual listening verification."
    metadata_path.write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")
    return identity


class SequenceDataset(Dataset):
    def __init__(self, split: str, output: Path = OUTPUT):
        directory = output / "encoder_cache" / split
        self.x = np.load(directory / "sequences.npy", mmap_mode="r")
        self.y = np.load(directory / "targets.npy", mmap_mode="r")
        self.mask = np.load(directory / "masks.npy", mmap_mode="r")
        self.counts = np.load(directory / "source_counts.npy", mmap_mode="r")
        self.recording_ids = json.loads((directory / "recording_ids.json").read_text(encoding="utf-8"))

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        return (torch.from_numpy(np.asarray(self.x[index], dtype=np.float32)),
                torch.from_numpy(np.asarray(self.y[index], dtype=np.float32)),
                torch.from_numpy(np.asarray(self.mask[index], dtype=np.float32)))


def masked_bce(logits: torch.Tensor, truth: torch.Tensor, mask: torch.Tensor,
               pos_weight: torch.Tensor) -> torch.Tensor:
    terms = nn.functional.binary_cross_entropy_with_logits(
        logits, truth, reduction="none", pos_weight=pos_weight)
    rows = mask.sum(dim=1) > 0
    if not rows.any():
        return logits.sum() * 0
    return ((terms * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1))[rows].mean()


def train(output: Path = OUTPUT, epochs: int = 4, seed: int = 2026,
          cache_root: Path | None = None, anchor_weight: float = 1.0) -> dict:
    """Train B/C/D with a shared frozen encoder and identical source splits."""
    torch.set_num_threads(min(4, torch.get_num_threads()))
    seed_everything(seed)
    if anchor_weight < 0:
        raise ValueError("anchor_weight must be nonnegative")
    cache_root = cache_root or output
    prepare("train", cache_root)
    prepare("validation", cache_root)
    base = checkpoint()
    data = SequenceDataset("train", cache_root)
    x = data.x
    y = data.y
    mask = data.mask
    isolated_indices = np.flatnonzero(data.counts == 0)
    mixture_indices = np.load(cache_root / "encoder_cache/train/mixture_indices.npy")
    stems = np.load(cache_root / "encoder_cache/train/stem_sequences.npy", mmap_mode="r")
    stem_y = np.load(cache_root / "encoder_cache/train/stem_targets.npy", mmap_mode="r")
    stem_mask = np.load(cache_root / "encoder_cache/train/stem_masks.npy", mmap_mode="r")
    if len(mixture_indices) != len(stems):
        raise ValueError("Mixture-to-stem cache alignment failed")
    # Training-only class balance, capped to avoid large rare-class gradients.
    positives = np.sum(y[isolated_indices] * mask[isolated_indices], axis=0)
    negatives = np.sum(mask[isolated_indices], axis=0) - positives
    pos_weight = torch.tensor(np.clip(negatives / np.maximum(positives, 1), 1, 4),
                              dtype=torch.float32)
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, (kind, source_aware) in VARIANTS.items():
        seed_everything(seed)
        head = ClipResidualHead(base) if kind == "clip" else TemporalResidualHead(base)
        optimizer = torch.optim.Adam((p for p in head.parameters() if p.requires_grad),
                                     lr=3e-4, weight_decay=1e-4)
        history = []
        for epoch in range(1, epochs + 1):
            head.train()
            rng = np.random.default_rng(seed + epoch)
            order = rng.permutation(isolated_indices)
            losses = []
            for start in range(0, len(order), 64):
                chosen = order[start:start + 64]
                iso_x = torch.from_numpy(np.asarray(x[chosen], dtype=np.float32))
                iso_y = torch.from_numpy(np.asarray(y[chosen], dtype=np.float32))
                iso_mask = torch.from_numpy(np.asarray(mask[chosen], dtype=np.float32))
                iso_logits = head(iso_x)
                with torch.no_grad():
                    anchor_logits = head.baseline_logits(iso_x)
                loss = masked_bce(iso_logits, iso_y, iso_mask, pos_weight)
                loss = loss + anchor_weight * nn.functional.smooth_l1_loss(iso_logits, anchor_logits)
                if source_aware:
                    pair = rng.choice(len(mixture_indices), size=16, replace=True)
                    mix_rows = mixture_indices[pair]
                    mix_x = torch.from_numpy(np.asarray(x[mix_rows], dtype=np.float32))
                    mix_y = torch.from_numpy(np.asarray(y[mix_rows], dtype=np.float32))
                    mix_mask = torch.from_numpy(np.asarray(mask[mix_rows], dtype=np.float32))
                    mix_loss = masked_bce(head(mix_x), mix_y, mix_mask, pos_weight)
                    source_x = torch.from_numpy(np.asarray(stems[pair], dtype=np.float32)).reshape(-1, 15, 256)
                    source_y = torch.from_numpy(np.asarray(stem_y[pair], dtype=np.float32)).reshape(-1, 11)
                    source_mask = torch.from_numpy(np.asarray(stem_mask[pair], dtype=np.float32)).reshape(-1, 11)
                    clean_loss = masked_bce(head(source_x), source_y, source_mask, pos_weight)
                    loss = loss + 0.5 * mix_loss + 0.25 * clean_loss
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach()))
            history.append({"epoch": epoch, "training_objective": float(np.mean(losses))})
            print(json.dumps({"variant": name, **history[-1]}), flush=True)
        path = output / f"{name}.pt"
        torch.save({"head_state_dict": head.state_dict(), "head_type": kind,
                    "source_aware": source_aware, "class_ids": base["class_ids"],
                    "thresholds": base["thresholds"], "encoder_checkpoint_sha256": sha(ACTIVE),
                    "training_manifest_sha256": sha(MANIFEST), "seed": seed,
                    "epochs": epochs, "initialization": "active_project_CNN_encoder_and_head",
                    "pretrained_external_weights": False, "frame_labels_used": False,
                    "training_config": {"batch_isolated": 64, "batch_mixture": 16,
                                        "learning_rate": 3e-4, "max_pos_weight": 4,
                                        "isolated_anchor_weight": anchor_weight,
                                        "mixture_loss_weight": 0.5,
                                        "clean_source_loss_weight": 0.25}}, path)
        results[name] = {"checkpoint_sha256": sha(path), "history": history}
    (output / "training_summary.json").write_text(json.dumps(results, indent=2) + "\n",
                                                   encoding="utf-8")
    return results


def _head(name: str, base: dict, output: Path) -> nn.Module:
    if name == "active_cnn":
        return ClipResidualHead(base).eval()
    item = torch.load(output / f"{name}.pt", map_location="cpu", weights_only=True)
    if item["encoder_checkpoint_sha256"] != sha(ACTIVE) or item["class_ids"] != base["class_ids"]:
        raise ValueError("Experimental head provenance or class order changed")
    head = ClipResidualHead(base) if item["head_type"] == "clip" else TemporalResidualHead(base)
    head.load_state_dict(item["head_state_dict"])
    return head.eval()


def _probabilities(head: nn.Module, dataset: SequenceDataset) -> np.ndarray:
    result = []
    with torch.inference_mode():
        for features, _, _ in DataLoader(dataset, batch_size=64, shuffle=False):
            result.append(torch.sigmoid(head(features)).numpy())
    return np.concatenate(result)


def _thresholds_from_isolated_validation(y: np.ndarray, p: np.ndarray,
                                         mask: np.ndarray, isolated: np.ndarray,
                                         active: list[float]) -> list[float]:
    values = []
    for index in range(y.shape[1]):
        known = isolated & mask[:, index]
        if not known.any() or y[known, index].sum() == 0:
            values.append(float(active[index]))
            continue
        f1 = [f1_score(y[known, index], p[known, index] >= threshold, zero_division=0)
              for threshold in GRID]
        values.append(float(GRID[np.flatnonzero(np.asarray(f1) == max(f1))[-1]]))
    return values


def evaluate_variants(split: str, output: Path = OUTPUT, reports: Path = REPORTS,
                      cache_root: Path | None = None) -> dict:
    """A/B/C/D on identical cached examples; test thresholds come from validation."""
    torch.set_num_threads(min(4, torch.get_num_threads()))
    cache_root = cache_root or output
    prepare(split, cache_root)
    base = checkpoint()
    data = SequenceDataset(split, cache_root)
    y = np.asarray(data.y, dtype=np.uint8)
    mask = np.asarray(data.mask, dtype=bool)
    isolated = np.asarray(data.counts == 0)
    groups = {"isolated": np.flatnonzero(data.counts == 0),
              "two_source": np.flatnonzero(data.counts == 2),
              "three_source": np.flatnonzero(data.counts == 3)}
    reports.mkdir(parents=True, exist_ok=True)
    active_thresholds = [float(value) for value in base["thresholds"]]
    threshold_file = output / "validation_thresholds_by_variant.json"
    if split == "test" and not threshold_file.is_file():
        raise ValueError("Run validation-only threshold selection before test evaluation")
    saved_thresholds = (json.loads(threshold_file.read_text(encoding="utf-8"))
                        if split == "test" else {})
    result = {"split": split, "manifest_sha256": sha(MANIFEST),
              "encoder_checkpoint_sha256": sha(ACTIVE),
              "label_limit": "Weak source tags and synthetic mixtures, not independent real-world sound presence or frame timing.",
              "profiles": {}}
    details = []
    for name in ("active_cnn", *VARIANTS):
        head = _head(name, base, output)
        p = _probabilities(head, data)
        if split == "validation":
            saved_thresholds[name] = (active_thresholds if name == "active_cnn" else
                                      _thresholds_from_isolated_validation(
                                          y, p, mask, isolated, active_thresholds))
        modes = {"frozen_active": active_thresholds}
        if name != "active_cnn":
            modes["isolated_validation_tuned"] = saved_thresholds[name]
        profile = {"checkpoint_sha256": (sha(ACTIVE) if name == "active_cnn"
                                        else sha(output / f"{name}.pt")), "modes": {}}
        for mode, values in modes.items():
            thresholds = np.asarray(values)
            decision = p >= thresholds
            mode_result = {"thresholds_by_class_id": dict(zip(base["class_ids"], values)),
                           "subsets": {}}
            for kind, selected in groups.items():
                metrics = evaluate(head, DataLoader(Subset(data, selected.tolist()), batch_size=64),
                                   torch.tensor(values), torch.device("cpu"))
                metrics["fully_observed_rows"] = int(mask[selected].all(axis=1).sum())
                metrics["all_tagged_classes_detected_count"] = int(np.all(
                    (y[selected] == 0) | decision[selected], axis=1).sum())
                metrics["recordings_with_observed_negative_false_positive"] = int(np.any(
                    (y[selected] == 0) & decision[selected] & mask[selected], axis=1).sum())
                mode_result["subsets"][kind] = metrics
            profile["modes"][mode] = mode_result
            for index, recording_id in enumerate(data.recording_ids):
                known = mask[index]
                tagged = y[index].astype(bool)
                predicted = decision[index]
                details.append({"profile": name, "mode": mode, "split": split,
                                "recording_id": recording_id,
                                "source_count": int(data.counts[index]),
                                "tagged_positive_class_ids": [base["class_ids"][j] for j in np.flatnonzero(tagged)],
                                "missed_tagged_class_ids": [base["class_ids"][j] for j in np.flatnonzero(tagged & ~predicted)],
                                "observed_negative_false_positive_class_ids": [base["class_ids"][j]
                                    for j in np.flatnonzero(~tagged & known & predicted)],
                                "scores_by_class_id": dict(zip(base["class_ids"], p[index].astype(float).tolist()))})
        result["profiles"][name] = profile
    if split == "validation":
        threshold_file.write_text(json.dumps(saved_thresholds, indent=2) + "\n", encoding="utf-8")
    (reports / f"{split}_comparison.json").write_text(json.dumps(result, indent=2) + "\n",
                                                      encoding="utf-8")
    (reports / f"{split}_predictions.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in details), encoding="utf-8")
    return {"split": split,
            "micro_f1": {name: {mode: {kind: item["micro_f1"] for kind, item in data["subsets"].items()}
                                for mode, data in profile["modes"].items()}
                         for name, profile in result["profiles"].items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    prep = command.add_parser("prepare")
    prep.add_argument("--split", choices=("train", "validation", "test"), required=True)
    prep.add_argument("--output", type=Path, default=OUTPUT)
    fit = command.add_parser("train")
    fit.add_argument("--output", type=Path, default=OUTPUT)
    fit.add_argument("--epochs", type=int, default=4)
    fit.add_argument("--seed", type=int, default=2026)
    fit.add_argument("--cache-root", type=Path)
    fit.add_argument("--anchor-weight", type=float, default=1.0)
    assessment = command.add_parser("evaluate")
    assessment.add_argument("--split", choices=("validation", "test"), required=True)
    assessment.add_argument("--output", type=Path, default=OUTPUT)
    assessment.add_argument("--reports", type=Path, default=REPORTS)
    assessment.add_argument("--cache-root", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        print(json.dumps(prepare(args.split, args.output), indent=2))
    elif args.command == "train":
        print(json.dumps(train(args.output, args.epochs, args.seed,
                               args.cache_root, args.anchor_weight), indent=2))
    else:
        print(json.dumps(evaluate_variants(args.split, args.output, args.reports,
                                           args.cache_root), indent=2))


if __name__ == "__main__":
    main()
