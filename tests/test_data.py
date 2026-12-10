import unittest

import numpy as np
import json
import tempfile
from pathlib import Path
from scipy.io import wavfile
from quantasound.dataset import ManifestAudioDataset, load_manifest

from quantasound.data import assert_group_disjoint, mix_sources_at_snr, split_by_group


class DataFoundationTests(unittest.TestCase):
    def test_split_keeps_source_groups_together_and_is_repeatable(self):
        rows = [
            {"recording_id": f"{group}-{i}", "group_id": str(group)}
            for group in range(20)
            for i in range(3)
        ]
        first = split_by_group(rows, seed=7)
        second = split_by_group(rows, seed=7)
        self.assertEqual(first, second)
        assert_group_disjoint(first)
        for split_rows in first.values():
            self.assertTrue(len(split_rows) % 3 == 0)

    def test_split_rejects_missing_group_and_bad_fractions(self):
        with self.assertRaises(ValueError):
            split_by_group([{"recording_id": "a"}])
        with self.assertRaises(ValueError):
            split_by_group([], {"train": 0.8, "test": 0.3})

    def test_mix_produces_requested_snr_and_preserves_scaled_stems(self):
        n = 4096
        t = np.arange(n, dtype=np.float32)
        reference = np.sin(2 * np.pi * 220 * t / 16000).astype(np.float32)
        noise = np.sin(2 * np.pi * 500 * t / 16000).astype(np.float32)
        mixture, stems = mix_sources_at_snr([reference, noise], [6.0])
        measured = 20 * np.log10(np.sqrt(np.mean(stems[0] ** 2)) / np.sqrt(np.mean(stems[1] ** 2)))
        self.assertAlmostEqual(float(measured), 6.0, places=4)
        np.testing.assert_allclose(mixture, stems[0] + stems[1], atol=1e-6)

    def test_mix_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            mix_sources_at_snr([np.zeros(10), np.ones(10)], [0])
        with self.assertRaises(ValueError):
            mix_sources_at_snr([np.ones((2, 5)), np.ones((2, 5))], [0])

    def test_weak_manifest_labels_only_mark_reviewed_classes_observed(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            wavfile.write(root/"clip.wav",16000,np.ones(16000,dtype=np.float32)*0.1)
            row={"recording_id":"r1","group_id":"g1","audio_uri":"clip.wav",
                 "labels":["/m/a"],"observed_labels":["/m/a","/m/b"],
                 "label_completeness":"weak","split":"train"}
            manifest=root/"manifest.jsonl"
            manifest.write_text(json.dumps(row)+"\n",encoding="utf-8")
            records=load_manifest(manifest)
            taxonomy=[{"class_id":"/m/a"},{"class_id":"/m/b"},{"class_id":"/m/c"}]
            _,target,observed=ManifestAudioDataset(records,taxonomy,"train",root)[0]
            self.assertEqual(target.tolist(),[1.0,0.0,0.0])
            self.assertEqual(observed.tolist(),[1.0,1.0,0.0])


if __name__ == "__main__":
    unittest.main()
