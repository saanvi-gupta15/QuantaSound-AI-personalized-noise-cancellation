"""Optional three-sound research detector; leaves the app classifier untouched."""
from __future__ import annotations

import hashlib
from pathlib import Path

import joblib
import numpy as np
import torch

from .baseline import summarize_log_mel
from .features import log_mel_spectrogram, resample_mono
from .model import QuantaSoundCNN


CLASS_IDS = {"Train": "/m/07jdr", "Siren": "/m/03kmc9",
             "Screaming": "/m/03qc9zr"}


def load_experimental_detector(cnn_path: Path, rf_path: Path) -> tuple:
    """Load only project-produced local weights with matching training data."""
    checkpoint = torch.load(cnn_path, map_location="cpu", weights_only=True)
    if checkpoint["display_names"] != list(CLASS_IDS) or checkpoint.get("pretrained_weights") is not False:
        raise ValueError("Unexpected experimental CNN metadata")
    model = QuantaSoundCNN(len(CLASS_IDS))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    forests = joblib.load(rf_path)
    if (forests["class_ids"] != CLASS_IDS or
            forests["manifest_sha256"] != checkpoint["manifest_sha256"]):
        raise ValueError("Experimental models have different training data")
    return model, checkpoint, forests, {
        "cnn_sha256": hashlib.sha256(cnn_path.read_bytes()).hexdigest(),
        "rf_sha256": hashlib.sha256(rf_path.read_bytes()).hexdigest()}


def scan_experimental_sounds(audio: np.ndarray, sample_rate: int,
                             bundle: tuple) -> dict:
    """Return four-second multi-label detections over the whole input clip."""
    model, checkpoint, forests, hashes = bundle
    mono = resample_mono(audio, sample_rate, sample_rate)
    duration = len(mono) / sample_rate
    last = max(0.0, duration - 4.0)
    starts = np.arange(0.0, last + 1e-9, 2.0).tolist()
    if not starts or last - starts[-1] > 0.1:
        starts.append(last)
    thresholds = {"Train": float(forests["thresholds"]["Train"]),
                  "Siren": float(checkpoint["thresholds"][1]),
                  "Screaming": float(forests["thresholds"]["Screaming"])}
    windows = []
    for start in starts:
        first = round(start * sample_rate)
        segment = np.asarray(audio)[first:first + 4 * sample_rate]
        segment_mono = resample_mono(segment, sample_rate, sample_rate)
        rms = float(np.sqrt(np.mean(np.square(segment_mono, dtype=np.float64))))
        if rms < 1e-4:
            scores = {name: 0.0 for name in CLASS_IDS}
        else:
            feature = log_mel_spectrogram(segment, sample_rate)
            with torch.inference_mode():
                siren_score = float(torch.sigmoid(model(feature.unsqueeze(0)))[0, 1])
            summary = summarize_log_mel(feature.numpy()).reshape(1, -1)
            scores = {}
            for name in ("Train", "Screaming"):
                forest = forests["models"][name]
                position = list(forest.classes_).index(1)
                scores[name] = float(forest.predict_proba(summary)[0, position])
            scores["Siren"] = siren_score
        windows.append({"start_s": round(start, 3),
                        "end_s": round(min(start + 4.0, duration), 3),
                        "probabilities": scores,
                        "thresholds": thresholds,
                        "detected_sounds": [name for name in CLASS_IDS
                                            if scores[name] >= thresholds[name]]})
    counts = {name: sum(name in window["detected_sounds"] for window in windows)
              for name in CLASS_IDS}
    peak_scores = {name: max(window["probabilities"][name] for window in windows)
                   for name in CLASS_IDS}
    detected = [name for name in CLASS_IDS if counts[name] > 0]
    top = max(detected, key=lambda name: peak_scores[name]) if detected else None
    return {"class_ids": CLASS_IDS, "models_by_class": {
                "Train": "Random Forest", "Siren": "CNN", "Screaming": "Random Forest"},
            **hashes, "windows": windows, "detected_window_counts": counts,
            "detected_sounds": detected, "noise_type": top,
            "confidence": peak_scores[top] if top else 0.0,
            "probabilities": peak_scores, "deployed": False}
