"""Exercise clarification with temporary decisions; never write a human choice."""
from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import jsonschema
from streamlit.testing.v1 import AppTest

from scripts.ground_truth_workflow import clarification_report
from src.quantasound import ground_truth, review_ui


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = json.loads((ROOT / "data/schemas/pilot_clarification_event_v1.schema.json").read_text())
LOCAL_PILOT_DATA = (ground_truth.CLARIFICATION_QUEUE.is_file()
                    and ground_truth.HISTORY.is_file()
                    and (ROOT / "data/raw/ESC-50-master/audio").is_dir()
                    and (ROOT / "data/raw/fsd50k_focus").is_dir())


@unittest.skipUnless(LOCAL_PILOT_DATA, "Requires Git-ignored pilot annotations, clarification queue and source WAVs")
class ClarificationTests(unittest.TestCase):
    def test_frozen_queue_contains_only_original_unmapped_labels_and_valid_audio(self):
        queue = ground_truth.rows(ground_truth.CLARIFICATION_QUEUE)
        annotations = {row["review_id"]: row for row in ground_truth.pilot_export_rows("SG")}
        names = ground_truth.taxonomy_name_index()
        self.assertEqual(len(queue), 22)
        self.assertEqual(len({row["review_id"] for row in queue}), 22)
        self.assertEqual(len({row["source_id"].casefold() for row in queue}), 22)
        for item in queue:
            original = annotations[item["review_id"]]
            self.assertEqual(item["original_main_label"], original["main_label"])
            self.assertEqual(item["original_secondary_labels"], original["secondary_labels"])
            self.assertEqual(item["original_annotation_event_id"],
                             original["label_provenance_event_id"])
            self.assertIsNone(names.get(item["original_main_label"].casefold()))
            self.assertEqual(ground_truth.digest(ROOT / item["audio_path"]),
                             item["audio_sha256"])
        self.assertEqual(ground_truth.build_clarification_queue("SG")["items"], 22)

    def test_append_correction_and_report_preserve_original_history(self):
        queue = ground_truth.rows(ground_truth.CLARIFICATION_QUEUE)
        original_hash = ground_truth.digest(ground_truth.HISTORY)
        real_clarification_hash = (ground_truth.digest(ground_truth.CLARIFICATION_HISTORY)
                                   if ground_truth.CLARIFICATION_HISTORY.exists() else None)
        with tempfile.TemporaryDirectory() as folder:
            history = Path(folder) / "clarifications.jsonl"
            first = ground_truth.append_clarification(
                queue[0]["clarification_id"], "SG", "matched",
                class_id=ground_truth.taxonomy_rows()[0]["class_id"], history_path=history)
            jsonschema.validate(first, SCHEMA)
            second = ground_truth.append_clarification(
                queue[1]["clarification_id"], "SG", "unresolved",
                proposed_label="a proposed sound", history_path=history)
            jsonschema.validate(second, SCHEMA)
            third = ground_truth.append_clarification(
                queue[2]["clarification_id"], "SG", "excluded",
                notes="simulated test exclusion", history_path=history)
            jsonschema.validate(third, SCHEMA)
            correction = ground_truth.append_clarification(
                queue[0]["clarification_id"], "SG", "unresolved",
                notes="simulated correction", history_path=history)
            jsonschema.validate(correction, SCHEMA)
            self.assertEqual(correction["revision"], 2)
            self.assertEqual(correction["supersedes_event_id"], first["event_id"])
            self.assertEqual(len(ground_truth.rows(history)), 4)
            self.assertEqual(ground_truth.rows(history)[0], first)
            progress = ground_truth.clarification_progress("SG", history_path=history)
            self.assertEqual((progress["completed"], progress["pending"]), (3, 19))
            report = clarification_report("SG", Path(folder) / "mapping",
                                          history_path=history)
            self.assertEqual(report["decision_counts"],
                             {"unresolved": 2, "excluded": 1, "pending": 19})
            self.assertFalse(report["complete"])
            self.assertEqual(len(ground_truth.rows(Path(report["jsonl"]))), 22)
            with Path(report["csv"]).open(encoding="utf-8", newline="") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 22)
            with self.assertRaises(ValueError):
                ground_truth.append_clarification(queue[3]["clarification_id"], "SG",
                                                   "matched", history_path=history)
            with self.assertRaises(ValueError):
                ground_truth.append_clarification(queue[3]["clarification_id"], "SG",
                                                   "excluded", history_path=history)
        self.assertEqual(ground_truth.digest(ground_truth.HISTORY), original_hash)
        self.assertEqual((ground_truth.digest(ground_truth.CLARIFICATION_HISTORY)
                          if ground_truth.CLARIFICATION_HISTORY.exists() else None),
                         real_clarification_hash)

    def test_streamlit_clarification_form_is_blind_and_uses_temporary_history(self):
        with tempfile.TemporaryDirectory() as folder:
            history = Path(folder) / "clarifications.jsonl"
            original_progress = ground_truth.clarification_progress
            original_latest = ground_truth.clarification_latest
            original_report = ground_truth.clarification_report_rows
            original_append = ground_truth.append_clarification
            with (patch.object(review_ui, "clarification_progress",
                               side_effect=lambda reviewer: original_progress(reviewer, history_path=history)),
                  patch.object(review_ui, "clarification_latest",
                               side_effect=lambda reviewer: original_latest(reviewer, history_path=history)),
                  patch.object(review_ui, "clarification_report_rows",
                               side_effect=lambda reviewer: original_report(reviewer, history_path=history)),
                  patch.object(review_ui, "append_clarification",
                               side_effect=lambda *args, **kwargs: original_append(
                                   *args, history_path=history, **kwargs))):
                app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
                app.sidebar.radio[0].set_value("50-Recording Pilot").run()
                app.text_input[0].set_value("SG").run()
                task = next(radio for radio in app.radio if radio.label == "Pilot task")
                task.set_value("Clarify 22 main labels").run()
                self.assertFalse(app.exception)
                self.assertEqual(app.text_input[1].label,
                                 "Different class name, if the taxonomy has no suitable class")
                visible = " ".join(item.value for item in app.markdown)
                self.assertIn("Your original main label", visible)
                self.assertNotIn("model_version", visible)
                self.assertNotIn("scores_by_class_id", visible)
                decision = next(box for box in app.selectbox if box.label == "Your decision")
                decision.set_value("Leave unresolved").run()
                submit = next(button for button in app.button if button.label == "Save and next")
                submit.click().run()
                self.assertFalse(app.exception)
                self.assertEqual(len(ground_truth.rows(history)), 1)
                self.assertEqual(ground_truth.rows(history)[0]["decision"], "unresolved")
                self.assertEqual(original_progress("SG", history_path=history)["completed"], 1)


if __name__ == "__main__":
    unittest.main()
