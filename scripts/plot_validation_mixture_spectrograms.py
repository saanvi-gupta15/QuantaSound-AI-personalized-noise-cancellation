"""Plot fixed validation mixture/stem spectrograms for error inspection."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
from scipy.signal import stft

from src.quantasound.dataset import load_manifest, load_taxonomy


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/generated/ml_mixture_v1/combined_manifest.jsonl"
SOURCES = ROOT / "data/manifests/eleven_class_uploader_grouped_v1.jsonl"
PREDICTIONS = ROOT / "reports/ml_temporal_source_aware_v2/validation_predictions.jsonl"
TAXONOMY = ROOT / "data/taxonomy/eleven_class_taxonomy_v1.csv"
OUTPUT = ROOT / "reports/ml_overlap_root_cause_v1"
HORN = "/m/0912c9"


def make_plots() -> list[str]:
    names = {row["class_id"]: row["display_name"] for row in load_taxonomy(TAXONOMY)}
    source_by_id = {row["recording_id"]: row for row in load_manifest(SOURCES)}
    rows = sorted((row for row in load_manifest(MANIFEST)
                   if row["split"] == "validation" and row.get("synthetic")),
                  key=lambda row: row["recording_id"])
    details = {item["recording_id"]: item for line in PREDICTIONS.open(encoding="utf-8")
               if (item := json.loads(line))["profile"] == "active_cnn" and
               item["mode"] == "frozen_active"}
    examples = {
        "two_source_missed_horn": next(row for row in rows if len(row["mixture_sources"]) == 2
                                       and HORN in row["labels"] and HORN in details[
                                           row["recording_id"]]["missed_tagged_class_ids"]),
        "two_source_all_tagged_found": next(row for row in rows if len(row["mixture_sources"]) == 2
                                            and not details[row["recording_id"]][
                                                "missed_tagged_class_ids"]),
        "three_source_missed_horn": next(row for row in rows if len(row["mixture_sources"]) == 3
                                         and HORN in row["labels"] and HORN in details[
                                             row["recording_id"]]["missed_tagged_class_ids"]),
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    selected = []
    for label, row in examples.items():
        mixture_path = (MANIFEST.parent / row["audio_uri"]).resolve()
        mixture = wavfile.read(mixture_path)[1].astype(np.float32)
        audio = [("Mixture", mixture)]
        for index, (source_id, uri) in enumerate(zip(row["mixture_sources"],
                                                     row["mixture_stem_uris"])):
            source = source_by_id[source_id]
            tags = ", ".join(names[item] for item in source["labels"]) or "no target tag"
            audio.append((f"Stem {index + 1}: {tags}",
                          wavfile.read(mixture_path.parent / uri)[1].astype(np.float32)))
        fig, axes = plt.subplots(len(audio), 1, figsize=(10, 2.4 * len(audio)), sharex=True)
        for axis, (title, samples) in zip(axes, audio):
            frequencies, times, spectrum = stft(samples, fs=16000, nperseg=1024,
                                                 noverlap=768, boundary="zeros")
            db = 20 * np.log10(np.maximum(np.abs(spectrum), 1e-7))
            axis.pcolormesh(times, frequencies / 1000, db, cmap="magma", vmin=-85,
                            vmax=-15, rasterized=True, shading="auto")
            axis.set_ylim(0, 4)
            axis.set_ylabel("kHz")
            axis.set_title(title, fontsize=10, loc="left")
        axes[-1].set_xlabel("Time in 4-second analysis crop (s)")
        missed = ", ".join(names[item] for item in details[row["recording_id"]][
            "missed_tagged_class_ids"]) or "none"
        fig.suptitle(f"{row['recording_id']} | active CNN missed weak tags: {missed}", fontsize=11)
        fig.text(.5, .01, "Weak source tags; plots show acoustic energy, not verified perceptual audibility.",
                 ha="center", fontsize=8)
        fig.tight_layout(rect=(0, .03, 1, .95))
        target = OUTPUT / f"validation_{label}_spectrogram.png"
        fig.savefig(target, dpi=160)
        plt.close(fig)
        selected.append(str(target.relative_to(ROOT)))
    (OUTPUT / "spectrogram_selection.json").write_text(json.dumps({
        key: {"recording_id": value["recording_id"], "weak_tags": value["labels"]}
        for key, value in examples.items()}, indent=2) + "\n", encoding="utf-8")
    return selected


if __name__ == "__main__":
    print(json.dumps(make_plots(), indent=2))
