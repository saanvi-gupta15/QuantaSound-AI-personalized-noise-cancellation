"""Guard focused data selection and crop behavior against leakage."""
import unittest
from pathlib import Path

import numpy as np

from scripts.prepare_fsd50k_focus import TARGETS, eligible, four_second_crop, selection
from src.quantasound.dataset import load_manifest


class FocusedTrainingTests(unittest.TestCase):
    def test_tracked_focus_manifest_has_no_esc_source_overlap(self):
        root = Path(__file__).resolve().parents[1]
        esc = load_manifest(root / "data/manifests/esc50_source_recordings.jsonl")
        focused = load_manifest(root / "data/manifests/fsd50k_focus.jsonl")
        esc_sources = {row["source_id"] for row in esc}
        focused_sources = {row["source_id"] for row in focused}
        self.assertFalse(esc_sources & focused_sources)
        self.assertEqual(len(focused), 781)
        self.assertTrue(all(row["license"].endswith(("/by/3.0/", "/zero/1.0/"))
                            for row in focused))

    def test_source_overlap_and_license_filter(self):
        info = {"100": {"license": "http://creativecommons.org/publicdomain/zero/1.0/"},
                "101": {"license": "http://creativecommons.org/licenses/by/4.0/"},
                "102": {"license": "http://creativecommons.org/licenses/by-nc/4.0/"}}
        row = lambda fname: {"fname": fname, "mids": TARGETS["Siren"]}
        self.assertFalse(eligible(row("100"), "train", info, {"100"}))
        self.assertTrue(eligible(row("101"), "train", info, set()))
        self.assertFalse(eligible(row("102"), "train", info, set()))
        rows = {"train": [row("100"), row("101"), row("102")],
                "validation": [], "test": []}
        chosen = selection(rows, {"dev": info, "eval": {}}, {"100"})
        self.assertEqual([item["fname"] for item in chosen["train"]], ["101"])

    def test_later_loud_event_is_in_selected_crop(self):
        samples = np.zeros(10 * 16000, dtype=np.float32)
        samples[7 * 16000:8 * 16000] = 0.5
        crop, duration, start = four_second_crop(samples, 16000)
        self.assertEqual(duration, 10.0)
        self.assertGreaterEqual(start, 4.0)
        self.assertAlmostEqual(float(np.max(crop)), 0.5)


if __name__ == "__main__":
    unittest.main()
