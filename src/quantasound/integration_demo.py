"""Connect the existing ML, recorded QAOA, and ANC components on one fixture."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
from jsonschema import validate

from .contracts import AudioPacket
from .processing import process_audio
from .service import predict_sound_context


ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests/fixtures/integration_audio_v1"


def _fixture_packet(entry: dict, audio_id: str) -> AudioPacket:
    path = FIXTURES / entry["path"]
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != entry["sha256"]:
        raise ValueError(f"Fixture hash mismatch: {entry['path']}")
    packet = AudioPacket.from_wav_bytes(content, "controlled_fixture", audio_id)
    if packet.sample_rate != entry["sample_rate"] or packet.sample_count != entry["sample_count"]:
        raise ValueError(f"Fixture format mismatch: {entry['path']}")
    if packet.channels != 1:
        raise ValueError(f"Fixture must be mono: {entry['path']}")
    return packet


def _selected_configuration(mixture_id: str) -> tuple[dict, dict]:
    summary = json.loads((ROOT / "experiments/anc_qaoa_evaluation_summary.json").read_text(encoding="utf-8"))
    with (ROOT / "experiments/anc_qaoa_evaluation.csv").open(encoding="utf-8", newline="") as stream:
        candidates = list(csv.DictReader(stream))
    index = int(summary["qaoa"]["selected_candidate"])
    if index < 0 or index >= len(candidates):
        raise ValueError("Recorded QAOA candidate index is out of range")
    row = candidates[index]
    if row["qaoa_selected"] != "True" or not math.isclose(
        float(row["objective_cost"]), float(summary["qaoa"]["objective_cost"]), rel_tol=1e-9
    ):
        raise ValueError("Recorded QAOA selection does not match its candidate table")
    config = {"algorithm": row["algorithm"], "filter_length": int(row["filter_length"])}
    for key in ("step_size", "forgetting_factor", "delta"):
        if row.get(key):
            config[key] = float(row[key])

    with (ROOT / "reports/anc_parameter_sweep.csv").open(encoding="utf-8", newline="") as stream:
        sweep = list(csv.DictReader(stream))
    matches = [item for item in sweep
               if item["mixture_id"] == mixture_id
               and item["algorithm"] == config["algorithm"]
               and int(item["filter_length"]) == config["filter_length"]
               and all(math.isclose(float(item[key]), config[key], rel_tol=1e-9)
                       for key in ("step_size", "forgetting_factor", "delta") if key in config)]
    if len(matches) != 1:
        raise ValueError("Selected configuration is not uniquely recorded for this fixture")
    return config, summary


def run_controlled_fixture_demo(profile: str = "focused", mixture_id: str = "controlled_3_source_v1") -> dict:
    """Replay a recorded QAOA choice and apply Rayna's ANC to its fixture.

    This uses the classifier as context only. It does not run a new QAOA
    optimization or establish environmental recognition or real-world ANC.
    """
    manifest = json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))
    if manifest["purpose"] != "controlled_signal_handoff_only" or manifest["semantic_sound_labels_verified"]:
        raise ValueError("Unexpected fixture evidence status")
    mixture = next((row for row in manifest["mixtures"] if row["mixture_id"] == mixture_id), None)
    if mixture is None:
        raise ValueError(f"Unknown controlled fixture: {mixture_id}")
    mixed = replace(_fixture_packet(mixture["mixture"], mixture_id), mode="controlled_integration")
    reference = _fixture_packet(mixture["unwanted_reference"], mixture_id)
    desired = _fixture_packet(mixture["desired_stem"], mixture_id)
    if not (mixed.sample_count == reference.sample_count == desired.sample_count):
        raise ValueError("Fixture signals are not aligned")

    context = predict_sound_context(mixed, profile)
    schema = json.loads((ROOT / "data/schemas/sound_context.schema.json").read_text(encoding="utf-8"))
    validate(context, schema)
    if context["audio_id"] != mixture_id or context["automatic_control_allowed"]:
        raise ValueError("Classifier context cannot be joined safely")

    config, summary = _selected_configuration(mixture_id)
    processed = process_audio(
        mixed_audio=mixed.samples,
        reference_signals=reference.samples,
        sample_rate=mixed.sample_rate,
        filter_config=config,
        clean_reference=desired.samples,
    )
    report = {
        "schema_version": "1.0",
        "scope": "synthetic_controlled_fixture_only",
        "audio_id": mixture_id,
        "audio": mixed.metadata(),
        "sound_context": context,
        "optimization": {
            "source": "recorded_qaoa_simulation_on_anc_parameter_sweep",
            "selected_candidate": summary["qaoa"]["selected_candidate"],
            "objective_cost": summary["qaoa"]["objective_cost"],
            "optimizer_success": summary["qaoa"]["optimizer_success"],
            "same_configuration_as_classical": summary["same_configuration_selected"],
            "quantum_advantage_claimed": summary["quantum_advantage_claimed"],
            "filter_config": config,
        },
        "processing": {
            "algorithm": processed["algorithm"],
            "metrics": processed["metrics"],
            "reference_type": "offline_oracle_unwanted_stem_sum",
            "reference_file": mixture["unwanted_reference"]["path"],
            "clean_target_file": mixture["desired_stem"]["path"],
        },
        "classifier_selected_filter": False,
    }
    return {"report": report, "original_audio": mixed.samples,
            "processed_audio": np.asarray(processed["processed_audio"], dtype=np.float32),
            "sample_rate": mixed.sample_rate}
