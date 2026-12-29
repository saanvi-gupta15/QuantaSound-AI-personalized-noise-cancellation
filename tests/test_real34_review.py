"""Blind 34-file queue, append-only correction and resume workflow."""
import tempfile
import unittest
from pathlib import Path

from quantasound.ground_truth import (append_pilot_annotation, build_real34_review_manifest,
                                     pilot_export_rows, pilot_progress, rows)

ROOT = Path(__file__).resolve().parents[1]
LOCAL_REAL34_AUDIO = (ROOT / "data/raw/real_collection_50_v1/analysis_16k_mono").is_dir()


class Real34ReviewTests(unittest.TestCase):
    @unittest.skipUnless(LOCAL_REAL34_AUDIO, "Requires Git-ignored 34-recording analysis WAVs")
    def test_blind_manifest_and_append_only_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "review.jsonl"
            history = root / "history.jsonl"
            info = build_real34_review_manifest(review_path=manifest, history_path=history)
            self.assertEqual(info["recordings"], 34)
            queue = rows(manifest)
            self.assertEqual(len({row["review_id"] for row in queue}), 34)
            self.assertTrue(all("original_filename" not in row and "user_supplied_reference_labels" not in row
                                for row in queue))
            self.assertTrue(all("predictions" not in row or row["prediction_status"] == "withheld_from_review_interface"
                                for row in queue))
            first = queue[0]
            event = append_pilot_annotation(first["review_id"], "reviewer_test", "Unknown", [],
                                            pilot_path=manifest, history_path=history,
                                            sound_intervals=[])
            self.assertEqual(event["pilot_id"], "real_audio_34_diagnostic_v1")
            self.assertEqual(pilot_progress("reviewer_test", pilot_path=manifest,
                                            history_path=history)["completed"], 1)
            corrected = append_pilot_annotation(first["review_id"], "reviewer_test", "bird", ["wind"],
                                                pilot_path=manifest, history_path=history,
                                                sound_intervals=[{"label": "bird", "start_s": 0.2, "end_s": 1.5}])
            self.assertEqual(corrected["revision"], 2)
            self.assertEqual(len(rows(history)), 2)
            latest = pilot_export_rows("reviewer_test", pilot_path=manifest, history_path=history)
            self.assertEqual(len(latest), 1)
            self.assertEqual(latest[0]["main_label"], "bird")
            self.assertEqual(latest[0]["sound_intervals"][0]["label"], "bird")
            with self.assertRaises(ValueError):
                append_pilot_annotation(first["review_id"], "reviewer_test", "bird", [],
                                        pilot_path=manifest, history_path=history,
                                        sound_intervals=[{"label": "bird", "start_s": 1.5, "end_s": 0.2}])
            self.assertEqual(len(rows(history)), 2)


if __name__ == "__main__":
    unittest.main()
