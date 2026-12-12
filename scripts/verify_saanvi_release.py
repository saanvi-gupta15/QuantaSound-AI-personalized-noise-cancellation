"""Verify the tracked, independent Saanvi handoff before team integration."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import jsonschema
import torch


ROOT = Path(__file__).resolve().parents[1]


def read_json(path: str) -> dict:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def main() -> None:
    checkpoint_path = ROOT / "models/esc50_custom_cnn.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    digest = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    mixture = read_json("reports/esc50/heldout_mixture_metrics.json")
    if digest != mixture["checkpoint_sha256"]:
        raise AssertionError("Deployed checkpoint changed after mixture evaluation")
    with (ROOT / "data/taxonomy/quantasound_taxonomy.csv").open(encoding="utf-8", newline="") as stream:
        taxonomy = list(csv.DictReader(stream))
    if len(taxonomy) != 527 or [row["class_id"] for row in taxonomy] != checkpoint["class_ids"]:
        raise AssertionError("Taxonomy and checkpoint class order differ")
    if len(checkpoint["trained_class_ids"]) != 47 or any(
            row["recognition_validated"] != "false" for row in taxonomy):
        raise AssertionError("Unexpected training coverage or validation claim")
    if checkpoint.get("pretrained_weights") is not False:
        raise AssertionError("Checkpoint is not confirmed as team-trained")

    cnn = read_json("reports/esc50/cnn_metrics.json")["test_metrics"]
    forest = read_json("reports/esc50/random_forest_metrics.json")
    if not (cnn["micro_f1"] > forest["test_micro_f1"] and
            cnn["mean_average_precision"] > forest["test_mean_average_precision"]):
        raise AssertionError("Declared isolated-clip baseline gate failed")
    if mixture["results"]["test"]["examples"] != 150:
        raise AssertionError("Held-out mixture report is incomplete")
    repeat = read_json("reports/esc50/repeated_seed_metrics.json")
    if {row["seed"] for row in repeat["seeds"]} != {42, 43, 44}:
        raise AssertionError("Repeated-seed report is incomplete")

    sound_context = read_json("reports/esc50/rayna_demo_prediction.json")
    sound_schema = read_json("data/schemas/sound_context.schema.json")
    jsonschema.validate(sound_context, sound_schema)
    if sound_context["model_version"] != f"esc50-cnn-{digest[:12]}":
        raise AssertionError("Demo prediction does not match deployed checkpoint revision")
    taxonomy_digest = hashlib.sha256(
        (ROOT / "data/taxonomy/quantasound_taxonomy.csv").read_bytes()).hexdigest()
    if sound_context["taxonomy_version"] != f"audioset-527-{taxonomy_digest[:12]}":
        raise AssertionError("Demo prediction does not match taxonomy revision")
    if sound_context["automatic_control_allowed"] or len(sound_context["probabilities"]) != 47:
        raise AssertionError("Rayna handoff asserts unsupported control or score coverage")
    with (ROOT / "reports/esc50/per_class_results.csv").open(encoding="utf-8", newline="") as stream:
        per_class = list(csv.DictReader(stream))
    if len(per_class) != 47 or any(row["recognition_validated"] != "False" for row in per_class):
        raise AssertionError("Paper table coverage or validation status differs")
    for relative in ("requirements-lock-win-py312.txt", "docs/ENVIRONMENT.md",
                     "docs/SAANVI_ARCHITECTURE.md", "docs/SAANVI_FINAL_HANDOFF.md",
                     "docs/RAYNA_CLASSIFIER_HANDOFF.md", "tests/fixtures/manifest.json"):
        if not (ROOT / relative).is_file():
            raise AssertionError(f"Missing handoff artifact: {relative}")
    print(json.dumps({"checkpoint_sha256": digest, "registry_classes": len(taxonomy),
                      "trained_classes": len(checkpoint["trained_class_ids"]),
                      "validated_classes": 0, "repeat_seeds": [42, 43, 44],
                      "team_integration_artifacts_ready": True,
                      "real_microphone_validated": False}, indent=2))


if __name__ == "__main__":
    main()
