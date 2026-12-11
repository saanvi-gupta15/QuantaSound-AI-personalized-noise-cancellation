"""Inference adapter for QuantaSound's own saved model checkpoints."""
from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np
import torch

from .features import log_mel_spectrogram
from .model import QuantaSoundCNN


def load_model(checkpoint_path: Path, taxonomy_path: Path, device: str | None = None):
    taxonomy=list(csv.DictReader(taxonomy_path.open(encoding="utf-8",newline="")))
    target_device=torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    checkpoint=torch.load(checkpoint_path,map_location=target_device,weights_only=True)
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
    features=log_mel_spectrogram(audio,sample_rate)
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
    return {"schema_version":"1.0","sample_rate":16000,"taxonomy_version":"audioset-527",
            "trained_class_ids":sorted(trained_ids),
            "model_version":"team-trained-cnn","predictions":predictions,
            "uncertain_candidates":uncertain,"uncertain":bool(uncertain),
            "probabilities":{row["class_id"]:float(value) for row,value in zip(taxonomy,probabilities)
                             if row["class_id"] in trained_ids},
            "inference_ms":(time.perf_counter()-started)*1000}
