"""Evaluate candidate on held-out FSD50K synthetic overlap, separate from isolated clips."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from src.quantasound.dataset import ManifestAudioDataset, load_manifest, load_taxonomy
from src.quantasound.inference import load_model
from src.quantasound.train import evaluate


ROOT = Path(__file__).resolve().parents[1]
MIXTURES = ROOT / "data/generated/fsd50k_focus_mixtures/mixtures.jsonl"
TAXONOMY = ROOT / "data/taxonomy/quantasound_taxonomy.csv"
ORIGINAL = ROOT / "models/esc50_custom_cnn.pt"
CANDIDATE = ROOT / "artifacts/focused_candidate/quantasound_cnn.pt"
OUTPUT = ROOT / "reports/focused_training/heldout_mixture_comparison.json"
FOCUS = {"Music", "Speech", "Computer keyboard", "Siren", "Train", "Cat"}
SHARED = FOCUS - {"Music", "Speech"}


class ClassMask(Dataset):
    def __init__(self, source: Dataset, keep: set[int]) -> None:
        self.source = source
        self.keep = keep

    def __len__(self) -> int:
        return len(self.source)

    def __getitem__(self, index: int):
        feature, target, mask = self.source[index]
        allowed = torch.zeros_like(mask)
        allowed[list(self.keep)] = 1
        return feature, target, mask * allowed


def summarize(metrics: dict, taxonomy: list[dict], names: set[str]) -> dict:
    return {"micro_f1": metrics["micro_f1"], "macro_f1": metrics["macro_f1"],
            "mean_average_precision": metrics["mean_average_precision"],
            "per_class": {row["display_name"]: metrics["per_class"][index]
                          for index, row in enumerate(taxonomy)
                          if row["display_name"] in names}}


def main() -> None:
    rows = load_manifest(MIXTURES)
    taxonomy = load_taxonomy(TAXONOMY)
    original_model, original_ck, _, _ = load_model(ORIGINAL, TAXONOMY, "cpu")
    candidate_model, candidate_ck, _, _ = load_model(CANDIDATE, TAXONOMY, "cpu")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    shared_indices = {index for index, row in enumerate(taxonomy)
                      if row["display_name"] in SHARED}
    results = {}
    for split in ("validation", "test"):
        source = ManifestAudioDataset(rows, taxonomy, split, MIXTURES.parent)
        if len(source) != 80:
            raise AssertionError(f"Expected 80 held-out {split} mixtures")
        shared = DataLoader(ClassMask(source, shared_indices), batch_size=16)
        all_focus = DataLoader(source, batch_size=16)
        old = evaluate(original_model, shared,
                       torch.tensor(original_ck["thresholds"]), torch.device("cpu"))
        new_shared = evaluate(candidate_model, shared,
                              torch.tensor(candidate_ck["thresholds"]), torch.device("cpu"))
        new_focus = evaluate(candidate_model, all_focus,
                             torch.tensor(candidate_ck["thresholds"]), torch.device("cpu"))
        results[split] = {"examples": len(source),
                          "original_shared_four": summarize(old, taxonomy, SHARED),
                          "candidate_shared_four": summarize(new_shared, taxonomy, SHARED),
                          "candidate_all_six": summarize(new_focus, taxonomy, FOCUS)}
    report = {"protocol": "FSD50K source-disjoint synthetic mixtures; training used only train-source mixtures.",
              "mixture_manifest_sha256": hashlib.sha256(MIXTURES.read_bytes()).hexdigest(),
              "original_checkpoint_sha256": hashlib.sha256(ORIGINAL.read_bytes()).hexdigest(),
              "candidate_checkpoint_sha256": hashlib.sha256(CANDIDATE.read_bytes()).hexdigest(),
              "results": results,
              "limitations": "Synthetic overlaps with exact component labels are not natural microphone mixtures, source separation, denoising or ANC evidence."}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({split: {name: {key: result[name][key] for key in
                                         ("micro_f1", "mean_average_precision")}
                             for name in ("original_shared_four", "candidate_shared_four", "candidate_all_six")}
                      for split, result in results.items()}, indent=2))


if __name__ == "__main__":
    main()
