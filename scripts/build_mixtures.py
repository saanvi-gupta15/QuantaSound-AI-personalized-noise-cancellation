"""Generate reproducible, split-safe WAV mixtures and their scaled source stems."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from quantasound.data import mix_sources_at_snr
from quantasound.features import resample_mono
from quantasound.dataset import load_manifest


def read_source(row: dict, root: Path, duration_s: float, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    path = Path(row["audio_uri"])
    if not path.is_absolute():
        path = root / path
    rate, audio = wavfile.read(path)
    if np.issubdtype(audio.dtype, np.integer):
        audio = audio.astype(np.float32) / max(abs(np.iinfo(audio.dtype).min), np.iinfo(audio.dtype).max)
    else:
        audio = audio.astype(np.float32)
    audio = resample_mono(audio, int(rate), 16000)
    length = int(16000 * duration_s)
    if len(audio) >= length:
        start = int(rng.integers(0, len(audio) - length + 1)) if len(audio) > length else 0
        result = audio[start:start + length]
        start_s = start / 16000.0
    else:
        result = np.pad(audio, (0, length - len(audio))).astype(np.float32)
        start_s = 0.0
    rms = float(np.sqrt(np.mean(np.square(result, dtype=np.float64))))
    if not np.isfinite(rms) or rms <= 1e-8:
        raise ValueError(f"Source clip is silent in selected crop: {row['recording_id']}")
    return result.astype(np.float32), start_s


def generate(source_manifest: Path, output_dir: Path, count_per_split: int = 100,
             min_sources: int = 2, max_sources: int = 4, duration_s: float = 4.0,
             snr_min_db: float = -5.0, snr_max_db: float = 10.0, seed: int = 42,
             sampling: str = "recording", peak_safe: bool = False) -> Path:
    if count_per_split < 1 or min_sources < 2 or max_sources < min_sources or duration_s <= 0 or snr_min_db > snr_max_db:
        raise ValueError("Invalid mixture-generation settings")
    if sampling not in {"recording", "balanced_class"}:
        raise ValueError("Unknown source sampling method")
    rows = load_manifest(source_manifest)
    by_split = {name: [row for row in rows if row.get("split") == name]
                for name in ("train", "validation", "test")}
    for split, sources in by_split.items():
        if len(sources) < min_sources:
            raise ValueError(f"Need at least {min_sources} source recordings in {split}; found {len(sources)}")
    classes_by_split = {}
    if sampling == "balanced_class":
        for split, sources in by_split.items():
            classes = sorted({label for row in sources for label in row["labels"]})
            if len(classes) < max_sources:
                raise ValueError(f"Not enough labeled classes for {split} mixtures")
            classes_by_split[split] = {label: [row for row in sources if label in row["labels"]]
                                       for label in classes}

    rng = np.random.default_rng(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_manifest = output_dir / "mixtures.jsonl"
    results = []
    for split, sources in by_split.items():
        for index in range(count_per_split):
            mixed = None
            for _attempt in range(200):
                number = int(rng.integers(min_sources, min(max_sources, len(sources)) + 1))
                if sampling == "balanced_class":
                    class_pool = classes_by_split[split]
                    chosen_classes = rng.choice(list(class_pool), size=number, replace=False)
                    selected = [class_pool[label][int(rng.integers(len(class_pool[label])))]
                                for label in chosen_classes]
                else:
                    selected = [sources[i] for i in rng.choice(len(sources), size=number, replace=False)]
                # A mixture must have distinct original recordings and uploader/session groups.
                if sampling == "balanced_class" and (len({row.get("source_id", row["recording_id"])
                        for row in selected}) != number or len({row["group_id"] for row in selected}) != number):
                    continue
                try:
                    signals_and_offsets = [read_source(row, source_manifest.parent, duration_s, rng)
                                           for row in selected]
                    signals = [item[0] for item in signals_and_offsets]
                    crop_starts = [item[1] for item in signals_and_offsets]
                    snrs = rng.uniform(snr_min_db, snr_max_db, size=number - 1).tolist()
                    mixture, scaled = mix_sources_at_snr(signals, snrs)
                    peak_scale = 1.0
                    if peak_safe:
                        peak = float(np.max(np.abs(mixture)))
                        if peak > 0.99:
                            peak_scale = 0.99 / peak
                            mixture *= peak_scale
                            scaled = [stem * peak_scale for stem in scaled]
                    mixed = (selected, signals, crop_starts, snrs, mixture, scaled, peak_scale)
                    break
                except ValueError:
                    continue
            if mixed is None:
                raise RuntimeError(f"Could not draw a non-silent {split} mixture after 200 attempts")

            selected, signals, crop_starts, snrs, mixture, scaled, peak_scale = mixed
            source_ids = [str(row["recording_id"]) for row in selected]
            digest = hashlib.sha256("|".join(sorted(source_ids)).encode("utf-8")).hexdigest()[:16]
            recording_id = f"mix_{split}_{index:04d}_{digest}"
            target = output_dir / f"{recording_id}.wav"
            wavfile.write(target, 16000, mixture.astype(np.float32))
            stem_dir = output_dir / "stems" / recording_id
            stem_dir.mkdir(parents=True, exist_ok=True)
            stem_uris = []
            for stem_index, stem in enumerate(scaled):
                stem_path = stem_dir / f"source_{stem_index:02d}.wav"
                wavfile.write(stem_path, 16000, stem.astype(np.float32))
                stem_uris.append((Path("stems") / recording_id / stem_path.name).as_posix())

            positives = set().union(*(set(row["labels"]) for row in selected))
            complete = all(row["label_completeness"] == "complete" for row in selected)
            if complete:
                completeness = "complete"
                observed = None
            else:
                completeness = "weak"
                known_sets = [set(row.get("observed_labels", row["labels"])) for row in selected]
                observed = sorted(set.intersection(*known_sets) | positives)
            gains = []
            for source, stem in zip(signals, scaled):
                before = float(np.sqrt(np.mean(np.square(source, dtype=np.float64))))
                after = float(np.sqrt(np.mean(np.square(stem, dtype=np.float64))))
                gains.append(after / before if before else 0.0)
            row = {
                "recording_id": recording_id,
                "group_id": f"synthetic:{split}:{digest}",
                "dataset": "QuantaSoundSyntheticMixtures",
                "dataset_version": "2",
                "source_id": digest,
                "audio_uri": target.name,
                "sample_rate": 16000,
                "channels": 1,
                "duration_s": duration_s,
                "labels": sorted(positives),
                "label_completeness": completeness,
                "license": "See source manifest; synthetic derivative",
                "attribution": "; ".join(sorted({str(item.get('attribution') or item['dataset']) for item in selected})),
                "split": split,
                "synthetic": True,
                "mixture_sources": source_ids,
                **({"mixture_source_ids": [row.get("source_id", row["recording_id"])
                                             for row in selected],
                    "mixture_source_group_ids": [row["group_id"] for row in selected]}
                   if sampling == "balanced_class" or peak_safe else {}),
                "mixture_stem_uris": stem_uris,
                "mixture_crop_starts_s": crop_starts,
                "mixture_reference_index": 0,
                "mixture_snr_db": snrs,
                "source_gains_rms": gains,
                **({"peak_safe_scale": peak_scale, "source_sampling": sampling}
                   if sampling == "balanced_class" or peak_safe else {}),
            }
            if observed is not None:
                row["observed_labels"] = observed
            results.append(row)
    output_manifest.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in results),
                               encoding="utf-8")
    return output_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True,
                        help="Source JSONL whose source-group split is already assigned")
    parser.add_argument("--output-dir", type=Path, default=Path("data/generated"))
    parser.add_argument("--count-per-split", type=int, default=100)
    parser.add_argument("--min-sources", type=int, default=2)
    parser.add_argument("--max-sources", type=int, default=4)
    parser.add_argument("--duration", type=float, default=4.0)
    parser.add_argument("--snr-min-db", type=float, default=-5.0)
    parser.add_argument("--snr-max-db", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sampling", choices=("recording", "balanced_class"), default="recording")
    parser.add_argument("--peak-safe", action="store_true")
    args = parser.parse_args()
    path = generate(args.sources, args.output_dir, args.count_per_split, args.min_sources,
                    args.max_sources, args.duration, args.snr_min_db, args.snr_max_db, args.seed,
                    args.sampling, args.peak_safe)
    print(f"Wrote source stems and mixture manifest: {path}")


if __name__ == "__main__":
    main()
