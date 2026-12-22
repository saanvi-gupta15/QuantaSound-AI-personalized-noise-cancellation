"""Export existing CNN predictions for a frozen exact-crop split, without training."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from src.quantasound.features import resample_mono
from src.quantasound.ground_truth import HISTORY, PROTOCOL, ROOT, rows
from src.quantasound.inference import load_model, predict_for_processing


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "validation", "test"], default="test")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models/experimental/eleven_class_cnn.pt")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    meta = json.loads(args.ground_truth.with_suffix(".meta.json").read_text(encoding="utf-8"))
    if not meta["frozen"] or meta["ground_truth_sha256"] != digest(args.ground_truth) or meta["evaluation_protocol_sha256"] != digest(PROTOCOL) or meta["annotation_history_sha256"] != digest(HISTORY):
        raise ValueError("Ground truth and protocol must be frozen and hash-matched")
    selected = [r for r in rows(args.ground_truth) if r["experiment_split_for_traceability"] == args.split]
    if not selected or any(r["annotation_status"] != "adjudicated" for r in selected):
        raise ValueError("Selected split has no complete adjudicated ground truth")
    bundle = load_model(args.checkpoint, ROOT / "data/taxonomy/eleven_class_taxonomy_v1.csv", "cpu")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        for index, row in enumerate(selected, 1):
            path = (ROOT / row["audio_path"]).resolve()
            path.relative_to(ROOT)
            if digest(path) != row["audio_sha256"]:
                raise ValueError(f"Audio changed since ground-truth freeze: {row['review_id']}")
            rate, audio = wavfile.read(path)
            if np.issubdtype(audio.dtype, np.integer):
                info = np.iinfo(audio.dtype)
                audio = audio.astype(np.float32) / max(abs(info.min), info.max)
            else:
                audio = audio.astype(np.float32)
            mono = resample_mono(audio, int(rate), 16000)
            start = round(row["crop_start_s"] * 16000)
            count = round((row["crop_end_s"] - row["crop_start_s"]) * 16000)
            crop = mono[start:start + count]
            if len(crop) < count:
                crop = np.pad(crop, (0, count - len(crop)))
            context = predict_for_processing(crop, 16000, row["review_id"], model_bundle=bundle)
            stream.write(json.dumps(context, ensure_ascii=False) + "\n")
            if index % 50 == 0:
                print(f"Scored {index}/{len(selected)}", flush=True)
    print(json.dumps({"rows": len(selected), "split": args.split, "prediction_sha256": digest(args.output),
                      "checkpoint_sha256": digest(args.checkpoint)}, indent=2))


if __name__ == "__main__":
    main()
