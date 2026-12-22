"""Inference adapter for QuantaSound's own saved model checkpoints."""
from __future__ import annotations

import csv
import hashlib
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .features import log_mel_spectrogram, resample_mono
from .model import QuantaSoundCNN


def load_model(checkpoint_path: Path, taxonomy_path: Path, device: str | None = None):
    with taxonomy_path.open(encoding="utf-8", newline="") as stream:
        taxonomy = list(csv.DictReader(stream))
    target_device=torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    checkpoint=torch.load(checkpoint_path,map_location=target_device,weights_only=True)
    checkpoint=dict(checkpoint)
    checkpoint_digest=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    model_prefix="esc50-cnn" if checkpoint.get("num_classes")==527 else f"candidate-{checkpoint.get('num_classes')}-cnn"
    checkpoint["model_version"]=f"{model_prefix}-{checkpoint_digest[:12]}"
    taxonomy_digest=hashlib.sha256(taxonomy_path.read_bytes()).hexdigest()
    checkpoint["taxonomy_version"]=f"audioset-{len(taxonomy)}-{taxonomy_digest[:12]}"
    ids=[row["class_id"] for row in taxonomy]
    if ids != checkpoint["class_ids"]:
        raise ValueError("Checkpoint class order does not match the current taxonomy")
    if checkpoint.get("pretrained_weights") is not False:
        raise ValueError("Checkpoint metadata does not confirm team-trained weights")
    model=QuantaSoundCNN(len(ids))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(target_device).eval()
    return model,checkpoint,taxonomy,target_device


def predict_audio(audio: np.ndarray, sample_rate: int, model, checkpoint: dict,
                  taxonomy: list[dict[str,str]], device: torch.device) -> dict:
    started=time.perf_counter()
    samples=np.asarray(audio)
    if np.issubdtype(samples.dtype,np.integer):
        scale=max(abs(np.iinfo(samples.dtype).min),np.iinfo(samples.dtype).max)
        samples=samples.astype(np.float32)/scale
    else:
        samples=samples.astype(np.float32)
    mono=resample_mono(samples,sample_rate,16000)
    model_window=mono[:64000]
    rms=float(np.sqrt(np.mean(np.square(model_window,dtype=np.float64))))
    silence=rms < 1e-4
    if silence:
        probabilities=np.zeros(len(taxonomy),dtype=np.float32)
    else:
        features=log_mel_spectrogram(model_window,16000)
        with torch.inference_mode():
            probabilities=torch.sigmoid(model(features.unsqueeze(0).to(device))).cpu().numpy()[0]
    thresholds=checkpoint["thresholds"]
    predictions=[]; uncertain=[]
    trained_ids=set(checkpoint.get("trained_class_ids", checkpoint.get("class_ids", [row["class_id"] for row in taxonomy])))
    for index,(row,probability,threshold) in enumerate(zip(taxonomy,probabilities,thresholds)):
        if row["class_id"] not in trained_ids:
            continue
        if probability >= threshold and row["recognition_validated"] == "true":
            predictions.append({"class_id":row["class_id"],"display_name":row["display_name"],
                                "probability":float(probability),"threshold":float(threshold),
                                "recognition_status":"validated",
                                "separation_available":row["separation_available"]=="true",
                                "cancellation_available":row["cancellation_available"]=="true"})
        elif probability >= threshold or abs(float(probability)-float(threshold)) <= 0.08:
            uncertain.append({"class_id":row["class_id"],"display_name":row["display_name"],
                              "probability":float(probability),"threshold":float(threshold),
                              "recognition_status":row["recognition_status"]})
    return {"schema_version":"1.0","sample_rate":16000,
            "taxonomy_version":checkpoint.get("taxonomy_version","audioset-527"),
            "trained_class_ids":sorted(trained_ids),
            "model_version":checkpoint.get("model_version","team-trained-cnn"),"predictions":predictions,
            "uncertain_candidates":uncertain,"uncertain":bool(uncertain),
            "input_status":"silence" if silence else "ok",
            "input_rms":rms,
            "probabilities":{row["class_id"]:float(value) for row,value in zip(taxonomy,probabilities)
                             if row["class_id"] in trained_ids},
            "inference_ms":(time.perf_counter()-started)*1000}


@lru_cache(maxsize=2)
def _cached_bundle(checkpoint_path: str, checkpoint_mtime: int,
                   taxonomy_path: str, taxonomy_mtime: int):
    """Cache model loading while refreshing when either artifact changes."""
    return load_model(Path(checkpoint_path), Path(taxonomy_path), "cpu")


def predict_for_processing(audio: np.ndarray, sample_rate: int, audio_id: str | None = None,
                           *, model_bundle=None) -> dict:
    """Return a JSON-ready sound context for Rayna's processing module.

    Scores are independent, uncalibrated multi-label sigmoid outputs. A class
    crossing its threshold can be reported as a research candidate even when
    the registry has not approved it for automatic control.
    """
    if model_bundle is None:
        root = Path(__file__).resolve().parents[2]
        checkpoint_path = root / "models/esc50_custom_cnn.pt"
        taxonomy_path = root / "data/taxonomy/quantasound_taxonomy.csv"
        model_bundle = _cached_bundle(str(checkpoint_path), checkpoint_path.stat().st_mtime_ns,
                                      str(taxonomy_path), taxonomy_path.stat().st_mtime_ns)
    model, checkpoint, taxonomy, device = model_bundle
    result = predict_audio(audio, sample_rate, model, checkpoint, taxonomy, device)
    trained_ids = set(result["trained_class_ids"])
    trained_rows = [(index, row) for index, row in enumerate(taxonomy)
                    if row["class_id"] in trained_ids]
    names = [row["display_name"] for _, row in trained_rows]
    if len(names) != len(set(names)):
        raise ValueError("Trained display names must be unique for the friendly probabilities map")

    probabilities = {row["display_name"]: result["probabilities"][row["class_id"]]
                     for _, row in trained_rows}
    candidates = []
    for index, row in trained_rows:
        class_id = row["class_id"]
        score = result["probabilities"][class_id]
        threshold = float(checkpoint["thresholds"][index])
        if score < threshold:
            continue
        validated = row["recognition_validated"] == "true"
        candidates.append({
            "class_id": class_id,
            "noise_type": row["display_name"],
            "confidence": score,
            "threshold": threshold,
            "recognition_status": "validated" if validated else "research_candidate",
            "separation_available": row["separation_available"] == "true",
            "cancellation_available": row["cancellation_available"] == "true",
        })
    candidates.sort(key=lambda item: item["confidence"], reverse=True)
    primary = candidates[0] if candidates else None
    samples = np.asarray(audio)
    if audio_id is None:
        digest = hashlib.sha256(samples.tobytes() + str(sample_rate).encode("ascii")).hexdigest()[:16]
        audio_id = f"audio:{digest}"
    duration = samples.shape[0] / sample_rate
    return {
        "schema_version": "1.0",
        "audio_id": audio_id,
        "sample_rate": sample_rate,
        "classifier_sample_rate": result["sample_rate"],
        "analysis_window_start_s": 0.0,
        "analysis_window_end_s": min(4.0, duration),
        "noise_type": primary["noise_type"] if primary else None,
        "confidence": primary["confidence"] if primary else None,
        "confidence_kind": "uncalibrated_sigmoid_score",
        "probabilities": probabilities,
        "probabilities_by_class_id": result["probabilities"],
        "detected_sounds": [item["noise_type"] for item in candidates],
        "detections": candidates,
        "status": ("silence" if result["input_status"] == "silence" else
                   primary["recognition_status"] if primary else "no_detection"),
        "input_rms": result["input_rms"],
        # Classifier scores cannot establish a correlated reference or safe
        # processing configuration; Rayna must make that decision downstream.
        "automatic_control_allowed": False,
        "model_version": result["model_version"],
        "taxonomy_version": result["taxonomy_version"],
        "inference_ms": result["inference_ms"],
    }
