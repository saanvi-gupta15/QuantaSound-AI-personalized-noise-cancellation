"""Phase 2 invariants and numerical checks on tiny local fixtures."""
from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.io import wavfile

from quantasound.research.audioset_metadata import write_audioset_metadata
from quantasound.research.metrics import (calibration_metrics, event_metrics,
                                          multilabel_metrics, separation_metrics,
                                          unknown_detection_metrics)
from quantasound.research.model import ModelSpec, SmallFrameCNN
from quantasound.research.preprocess import iter_logmel_windows, read_wav_mono
from quantasound.research.records import audit_records, label_vectors, read_jsonl
from quantasound.research.training import masked_bce, run_verified_experiment

ROOT = Path(__file__).resolve().parents[1]


def record(rid: str, source: str, group: str, split: str) -> dict:
    return {"schema_version": "research_clip_v1", "recording_id": rid, "source_id": source,
            "identity_group": group, "dataset": "tiny", "split": split,
            "audio_uri": "tests/fixtures/mixture.wav", "license": "test-only",
            "sample_rate": 16000, "duration_s": 4.0, "label_evidence": [],
            "events": [], "mixture_sources": [], "stems": []}


def test_weak_tags_never_become_verified_crop_or_negative():
    row = record("one", "source:1", "uploader:1", "train")
    row["label_evidence"] = [{"class_id": "/m/a", "state": "weak_present",
                              "scope": "source_clip", "provenance": "dataset tag"}]
    assert label_vectors(row, ["/m/a", "/m/b"], scope="exact_crop") == ([0.0, 0.0], [False, False])
    assert label_vectors(row, ["/m/a", "/m/b"], scope="source_clip") == ([0.0, 0.0], [False, False])
    assert label_vectors(row, ["/m/a", "/m/b"], scope="source_clip", include_weak_training=True) == ([1.0, 0.0], [True, False])


def test_leakage_detected_by_uploader_hash_and_mixture():
    a, b = record("a", "source:1", "uploader:x", "train"), record("b", "source:2", "uploader:x", "test")
    with pytest.raises(ValueError, match="Cross-split"):
        audit_records([a, b])
    b["identity_group"] = "uploader:y"
    a["sha256"] = "a" * 64; b["sha256"] = "a" * 64
    with pytest.raises(ValueError, match="Cross-split"):
        audit_records([a, b])
    b["sha256"] = "b" * 64
    mixture = record("mix", "mixture:1", "mixture:1", "train")
    mixture["mixture_sources"] = ["source:2"]
    mixture["mixture_seed"] = 7
    mixture["mixture_recipe_version"] = "test_v1"
    mixture["mixture_shared_gain"] = 0.9
    mixture["stems"] = [{"source_id": "source:2", "audio_uri": "stem.wav",
                         "origin": "controlled_reference", "offset_s": 0.0, "gain": 0.8}]
    with pytest.raises(ValueError, match="Mixture"):
        audit_records([a, b, mixture])


def test_local_manifest_is_metadata_only_and_safe():
    path = ROOT / "data/research/phase2_local_research_manifest_v1.jsonl"
    rows = list(read_jsonl(path))
    report = audit_records(rows)
    assert report["recordings"] == 3197
    assert report["source_count"] == 2743
    assert all(item["state"] == "weak_present" and item["scope"] == "source_clip"
               for row in rows for item in row["label_evidence"])


def test_audioset_metadata_adapter_quarantines_unresolved_uploader(tmp_path):
    csv_path = tmp_path / "balanced_train_segments.csv"
    csv_path.write_text('# comment\nABCdef12_34, 0.000, 10.000, "/m/09x0r,/m/04rlf"\n', encoding="utf-8")
    output = tmp_path / "audioset.jsonl"
    report = write_audioset_metadata(csv_path, ROOT / "data/taxonomy/quantasound_taxonomy.csv", output)
    records = list(read_jsonl(output))
    assert report["recordings"] == 1
    assert report["quarantined_recording_ids"] == [records[0]["recording_id"]]
    assert records[0]["audio_available"] is False
    assert records[0]["source_id"] == "youtube:ABCdef12_34"
    assert len(records[0]["label_evidence"]) == 2


def test_preprocessing_and_dynamic_model_shape():
    audio = read_wav_mono(ROOT / "tests/fixtures/mixture.wav")
    windows = list(iter_logmel_windows(audio, window_s=4.0, hop_s=2.0))
    assert windows and windows[0].features.shape[1] == 128
    assert all(w.end_s > w.start_s for w in windows)
    spec = ModelSpec("small_frame_cnn_v1", ("/m/a", "/m/b", "/m/c"))
    output = SmallFrameCNN(spec)(windows[0].features.unsqueeze(0))
    assert output.clip_logits.shape == (1, 3)
    assert output.frame_logits.shape[-1] == 3
    assert output.frame_logits.shape[1] == windows[0].features.shape[-1]


def test_masked_loss_ignores_unknown_gradient():
    logits = torch.tensor([[0.0, 0.0]], requires_grad=True)
    loss = masked_bce(logits, torch.tensor([[1.0, 0.0]]), torch.tensor([[1.0, 0.0]]))
    loss.backward()
    assert logits.grad[0, 0] != 0
    assert logits.grad[0, 1] == 0


def test_metrics_separate_known_timing_ood_and_stems():
    y = np.array([[1, 0], [0, 1]], dtype=float)
    p = np.array([[0.9, 0.1], [0.1, 0.8]], dtype=float)
    mask = np.array([[1, 1], [1, 0]], dtype=bool)
    report = multilabel_metrics(y, p, mask, ["a", "b"])
    assert report["micro_f1"] == 1
    assert report["per_class"][1]["average_precision"] is None  # no observed positive
    assert report["fully_observed_record_count"] == 1
    assert calibration_metrics(y, p, mask)["observed"] == 3
    assert unknown_detection_metrics(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]))["auroc"] == 1
    gt = [{"recording_id": "r", "class_id": "a", "start_s": 0.0, "end_s": 2.0},
          {"recording_id": "r", "class_id": "b", "start_s": 1.0, "end_s": 3.0}]
    assert event_metrics(gt, copy.deepcopy(gt))["f1"] == 1
    t = np.linspace(0, 1, 800, endpoint=False)
    s1, s2 = np.sin(2 * np.pi * 7 * t), np.sin(2 * np.pi * 13 * t)
    metrics = separation_metrics(s1 + s2, [s1, s2], [s1, s2])
    assert metrics["mixture_reconstruction_rmse"] < 1e-12
    assert all(row["si_sdr_improvement_db"] > 0 for row in metrics["per_source"])


def test_training_refuses_current_weak_only_manifest(tmp_path):
    manifest = ROOT / "data/research/phase2_local_research_manifest_v1.jsonl"
    with pytest.raises(ValueError, match="verified exact-crop"):
        run_verified_experiment(manifest, ["/m/09x0r"], ROOT, tmp_path / "should_not_exist.pt")
    assert not (tmp_path / "should_not_exist.pt").exists()


def test_verified_training_smoke_writes_separate_checkpoint(tmp_path):
    rows = []
    for number, split, state in ((1, "train", "verified_present"),
                                 (2, "train", "verified_absent"),
                                 (3, "validation", "verified_present"),
                                 (4, "validation", "verified_absent")):
        row = record(f"r{number}", f"source:{number}", f"uploader:{number}", split)
        row["audio_uri"] = f"r{number}.wav"
        row["crop_start_s"] = 0.0
        row["crop_duration_s"] = 4.0
        row["label_evidence"] = [{"class_id": "/m/a", "state": state,
                                  "scope": "exact_crop", "provenance": "test listener"}]
        wave = (0.1 * np.sin(2 * np.pi * (100 + 20 * number) * np.arange(64000) / 16000)).astype(np.float32)
        wavfile.write(tmp_path / row["audio_uri"], 16000, wave)
        rows.append(row)
    manifest = tmp_path / "reviewed.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    checkpoint = tmp_path / "experiment.pt"
    result = run_verified_experiment(manifest, ["/m/a"], tmp_path, checkpoint, epochs=1, batch_size=2)
    assert checkpoint.is_file()
    assert result["test_evaluated"] is False
    assert result["train_examples"] == result["validation_examples"] == 2
    state = torch.load(checkpoint, weights_only=True)
    assert state["class_ids"] == ["/m/a"]
    assert state["completed_epochs"] == 1
    resumed = run_verified_experiment(manifest, ["/m/a"], tmp_path, checkpoint,
                                      epochs=2, batch_size=2, resume=checkpoint)
    assert len(resumed["curves"]) == 2
    assert torch.load(checkpoint, weights_only=True)["completed_epochs"] == 2
    evaluation = tmp_path / "validation.json"
    subprocess.run([sys.executable, str(ROOT / "scripts/evaluate_phase2_verified.py"),
                    "--checkpoint", str(checkpoint), "--manifest", str(manifest),
                    "--repo", str(tmp_path), "--output", str(evaluation)],
                   check=True, capture_output=True, text=True)
    assert json.loads(evaluation.read_text(encoding="utf-8"))["split"] == "validation"
