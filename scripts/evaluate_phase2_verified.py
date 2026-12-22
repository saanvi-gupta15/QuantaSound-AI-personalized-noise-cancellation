"""Evaluate a separate Phase 2 checkpoint without retuning on test data."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from quantasound.research.model import ModelSpec, build_model
from quantasound.research.records import audit_records, read_jsonl
from quantasound.research.training import VerifiedCropDataset, evaluate_loader


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--open-independent-test", action="store_true",
                        help="Required to evaluate test; record this as a one-time test access")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.split == "test" and not args.open_independent_test:
        raise ValueError("Test evaluation requires --open-independent-test")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if state["checkpoint_type"] != "phase2_verified_crop_research_only":
        raise ValueError("Wrong checkpoint type")
    manifest_digest = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    if manifest_digest != state["manifest_sha256"]:
        raise ValueError("Manifest differs from training checkpoint; refuse incomparable evaluation")
    records = list(read_jsonl(args.manifest))
    split_audit = audit_records(records)
    class_ids = state["class_ids"]
    spec = ModelSpec(state["architecture"], tuple(class_ids),
                     state["sample_rate"], state["n_mels"], state["hop_length"])
    model = build_model(spec)
    model.load_state_dict(state["state_dict"])
    dataset = VerifiedCropDataset(records, class_ids, args.repo, args.split)
    metrics, _, _, _ = evaluate_loader(model, DataLoader(dataset, batch_size=4, num_workers=0),
                                       class_ids, torch.device("cpu"),
                                       np.asarray(state["thresholds"]))
    report = {"schema_version": "phase2_evaluation_v1", "split": args.split,
              "checkpoint": str(args.checkpoint), "manifest_sha256": manifest_digest,
              "class_ids": class_ids, "threshold_source": "training checkpoint validation",
              "split_audit": split_audit, "metrics": metrics}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"split": args.split, "records": len(dataset),
                      "micro_f1": metrics["micro_f1"]}, indent=2))


if __name__ == "__main__":
    main()
