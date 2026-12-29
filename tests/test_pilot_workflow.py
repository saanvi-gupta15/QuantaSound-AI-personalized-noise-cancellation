"""Simulate pilot submissions only in a temporary history, never the live log."""
from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import jsonschema
from streamlit.testing.v1 import AppTest

from scripts.ground_truth_workflow import _name_index, pilot_compare, pilot_export
from src.quantasound import ground_truth
from src.quantasound import review_ui


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = json.loads((ROOT / "data/schemas/pilot_annotation_event_v1.schema.json").read_text())
LOCAL_PILOT_AUDIO = ((ROOT / "data/raw/ESC-50-master/audio").is_dir()
                     and (ROOT / "data/raw/fsd50k_focus").is_dir())
LOCAL_PILOT_HISTORY = ground_truth.HISTORY.is_file()


class PilotWorkflowTests(unittest.TestCase):
    @unittest.skipUnless(LOCAL_PILOT_AUDIO, "Requires Git-ignored ESC-50 and FSD50K source WAVs")
    def test_resampled_pilot_crop_obeys_audio_packet_range(self):
        from src.quantasound.contracts import AudioPacket
        item = next(row for row in ground_truth.rows(ground_truth.PILOT)
                    if row["review_id"] == "freesound:76831::1-76831-E-42.wav")
        crop, playable = review_ui._crop(item)
        self.assertTrue(playable.startswith(b"RIFF"))
        self.assertLessEqual(float(abs(crop).max()), 1.0)
        AudioPacket.from_array(crop, 16000, "pilot_exact_crop", item["review_id"])

    @unittest.skipUnless(LOCAL_PILOT_AUDIO, "Requires Git-ignored ESC-50 and FSD50K source WAVs")
    def test_streamlit_submit_advances_and_resumes_without_live_history(self):
        with tempfile.TemporaryDirectory() as folder:
            history = Path(folder) / "history.jsonl"
            original_progress = ground_truth.pilot_progress
            original_latest = ground_truth.pilot_latest
            original_export = ground_truth.pilot_export_rows
            original_append = ground_truth.append_pilot_annotation
            with (patch.object(review_ui, "pilot_progress",
                               side_effect=lambda reviewer: original_progress(reviewer, history_path=history)),
                  patch.object(review_ui, "pilot_latest",
                               side_effect=lambda reviewer: original_latest(reviewer, history_path=history)),
                  patch.object(review_ui, "pilot_export_rows",
                               side_effect=lambda reviewer: original_export(reviewer, history_path=history)),
                  patch.object(review_ui, "append_pilot_annotation",
                               side_effect=lambda *args, **kwargs: original_append(
                                   *args, history_path=history, **kwargs))):
                app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
                app.sidebar.radio[0].set_value("50-Recording Pilot").run()
                app.text_input[0].set_value("simulated_ui_reviewer").run()
                self.assertEqual(app.title[0].value, "50-recording listening pilot")
                self.assertEqual(app.text_input[1].label, "Main sound (your words; use Unknown if unsure)")
                app.text_input[1].set_value("Unknown").run()
                submit = next(button for button in app.button if button.label == "Submit and next")
                submit.click().run()
                self.assertFalse(app.exception)
                self.assertEqual(len(ground_truth.rows(history)), 1)
                self.assertEqual(ground_truth.rows(history)[0]["main_label"], "Unknown")
                self.assertEqual(original_progress("simulated_ui_reviewer", history_path=history)["completed"], 1)
                self.assertEqual(app.text_input[1].value, "")
                first_id = ground_truth.rows(ground_truth.PILOT)[0]["review_id"]
                app.selectbox[0].set_value(first_id).run()
                self.assertEqual(app.text_input[1].value, "Unknown")
                app.text_input[1].set_value("rain").run()
                correction = next(button for button in app.button if button.label == "Save correction")
                correction.click().run()
                self.assertFalse(app.exception)
                self.assertEqual(len(ground_truth.rows(history)), 2)
                self.assertEqual(ground_truth.rows(history)[-1]["revision"], 2)
                resumed = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
                resumed.sidebar.radio[0].set_value("50-Recording Pilot").run()
                resumed.text_input[0].set_value("simulated_ui_reviewer").run()
                self.assertFalse(resumed.exception)
                self.assertEqual(resumed.text_input[1].value, "")
                self.assertEqual(original_progress("simulated_ui_reviewer", history_path=history)["completed"], 1)

    def test_registry_name_can_be_unsupported_by_selected_profile(self):
        names, trained = _name_index("broad")
        self.assertIn("speech", names)
        self.assertNotIn(names["speech"], trained)

    @unittest.skipUnless(LOCAL_PILOT_AUDIO, "Requires Git-ignored ESC-50 and FSD50K source WAVs")
    def test_selection_is_frozen_unique_source_and_reproducible(self):
        items = ground_truth.rows(ground_truth.PILOT)
        self.assertEqual(items, ground_truth._pilot_selection())
        self.assertEqual(len(items), 50)
        self.assertEqual(len({row["recording_id"] for row in items}), 50)
        self.assertEqual(len({row["source_id"].casefold() for row in items}), 50)
        self.assertEqual(sum(row["dataset"] == "ESC-50" for row in items), 25)
        self.assertEqual(sum(row["dataset"] == "FSD50K" for row in items), 25)
        self.assertTrue(all(row["experiment_split_for_traceability"] == "train"
                            for row in items))
        self.assertTrue(all(ground_truth.digest(ROOT / row["audio_path"]) == row["audio_sha256"]
                            for row in items))

    @unittest.skipUnless(LOCAL_PILOT_AUDIO and LOCAL_PILOT_HISTORY,
                         "Requires Git-ignored pilot annotations and source WAVs")
    def test_submit_resume_correct_export_and_compare(self):
        first = ground_truth.rows(ground_truth.PILOT)[0]
        live_history_before = ground_truth.digest(ground_truth.HISTORY)
        with tempfile.TemporaryDirectory() as folder:
            history = Path(folder) / "history.jsonl"
            reviewer = "simulated_test_reviewer"
            first_event = ground_truth.append_pilot_annotation(
                first["review_id"], reviewer, "Unknown", [],
                history_path=history)
            jsonschema.validate(first_event, SCHEMA)
            self.assertEqual(first_event["main_label"], "Unknown")
            self.assertEqual(ground_truth.pilot_progress(reviewer, history_path=history)["completed"], 1)
            self.assertNotEqual(ground_truth.pilot_progress(reviewer, history_path=history)["next_review_id"],
                                first["review_id"])
            unknown_report = pilot_compare(reviewer, "broad", Path(folder) / "unknown_comparison",
                                           history_path=history)
            self.assertEqual(ground_truth.rows(Path(unknown_report["jsonl"]))[0]["comparison_status"],
                             "unknown")
            corrected = ground_truth.append_pilot_annotation(
                first["review_id"], reviewer, "rain", ["wind", "bird"],
                history_path=history)
            jsonschema.validate(corrected, SCHEMA)
            self.assertEqual(corrected["revision"], 2)
            self.assertEqual(corrected["supersedes_event_id"], first_event["event_id"])
            self.assertEqual(len(ground_truth.rows(history)), 2)
            self.assertEqual(ground_truth.rows(history)[0], first_event)
            with patch.object(ground_truth, "HISTORY", history):
                self.assertFalse(ground_truth.latest_events())
            exported = ground_truth.pilot_export_rows(reviewer, history_path=history)
            self.assertEqual(len(exported), 1)
            self.assertEqual(exported[0]["main_label"], "rain")
            self.assertIsNone(exported[0]["final_labels"])
            result = pilot_export(reviewer, Path(folder) / "annotations",
                                  history_path=history)
            self.assertEqual(result["exported"], 1)
            self.assertEqual(len(ground_truth.rows(Path(result["jsonl"]))), 1)
            with Path(result["csv"]).open(newline="", encoding="utf-8") as stream:
                self.assertEqual(list(csv.DictReader(stream))[0]["main_label"], "rain")
            compared = pilot_compare(reviewer, "broad", Path(folder) / "comparison",
                                     history_path=history)
            self.assertEqual(compared["compared"], 1)
            comparison_row = ground_truth.rows(Path(compared["jsonl"]))[0]
            self.assertEqual(comparison_row["model_profile"], "broad")
            self.assertEqual(comparison_row["human_main_label"], "rain")
            self.assertEqual(comparison_row["annotation_status"],
                             "pilot_single_review_unverified")
            with self.assertRaises(ValueError):
                ground_truth.append_pilot_annotation("not-selected", reviewer, "dog", [],
                                                     history_path=history)
            with self.assertRaises(ValueError):
                ground_truth.append_pilot_annotation(first["review_id"], reviewer, "", [],
                                                     history_path=history)
        self.assertEqual(ground_truth.digest(ground_truth.HISTORY), live_history_before)


if __name__ == "__main__":
    unittest.main()
