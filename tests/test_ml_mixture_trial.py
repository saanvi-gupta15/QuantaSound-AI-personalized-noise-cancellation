"""Check source-safe, masked synthetic mixtures before any model training."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from scripts.build_mixtures import generate
from scripts.prepare_focused_mixture_training import combine
from src.quantasound.dataset import load_manifest


class MixtureTrialTests(unittest.TestCase):
    def test_balanced_mixtures_keep_sources_stems_and_unknown_masks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "sources.jsonl"
            rows = []
            for split in ("train", "validation", "test"):
                for class_id in ("a", "b"):
                    filename = f"{split}_{class_id}.wav"
                    wave = 0.8 * np.sin(2 * np.pi * 440 * np.arange(64000) / 16000)
                    wavfile.write(root / filename, 16000, wave.astype(np.float32))
                    rows.append({"recording_id": filename, "source_id": filename,
                                 "group_id": f"group:{filename}", "audio_uri": filename,
                                 "dataset": "fixture", "attribution": "fixture", "split": split,
                                 "labels": [class_id], "observed_labels": ["a", "b"],
                                 "label_completeness": "weak"})
            manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            mixture = generate(manifest, root / "mix", count_per_split=1,
                               min_sources=2, max_sources=2, snr_min_db=0,
                               snr_max_db=0, sampling="balanced_class", peak_safe=True)
            combined = root / "combined.jsonl"
            report = combine(manifest, [mixture], combined)
            self.assertEqual(report["counts"]["test:2_source"], 1)
            for row in load_manifest(mixture):
                self.assertEqual(set(row["labels"]), {"a", "b"})
                self.assertEqual(set(row["observed_labels"]), {"a", "b"})
                self.assertEqual(len(set(row["mixture_source_group_ids"])), 2)
                self.assertLessEqual(row["peak_safe_scale"], 1.0)


if __name__ == "__main__":
    unittest.main()
