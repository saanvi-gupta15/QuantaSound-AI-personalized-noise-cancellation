"""Prospective test-cohort design and independent-source audit checks."""
from __future__ import annotations

import csv
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from scripts import audit_real_collection


ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / "data/manifests/proposals/real_collection_v1/recording_design_110_v1.csv"
LOG = ROOT / "data/manifests/proposals/real_collection_v1/recording_log_110_v1.csv"


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


class RealStudyDesignTests(unittest.TestCase):
    def test_all_slots_are_untouched_test_with_preselected_counts(self):
        _, plan = csv_rows(DESIGN)
        _, log = csv_rows(LOG)
        self.assertEqual(len(plan), 110)
        self.assertEqual({row["planned_id"] for row in plan},
                         {row["planned_id"] for row in log})
        self.assertEqual({row["evaluation_split"] for row in plan},
                         {"independent_real_test_v1"})
        self.assertEqual(Counter((row["planned_subset"], row["intended_source_count"],
                                  row["preselected_class_id"], row["target_condition"])
                                 for row in plan), {
            ("overlap", "2", "", "natural_overlap"): 40,
            ("overlap", "3+", "", "natural_overlap"): 40,
            ("single_sound", "1", "/m/03kmc9", "single_primary_sound"): 10,
            ("single_sound", "1", "/m/0912c9", "single_primary_sound"): 10,
            ("quiet_or_unfamiliar", "0", "", "quiet"): 5,
            ("quiet_or_unfamiliar", "unknown", "", "unfamiliar_sound"): 5})
        _, profile_rows = csv_rows(ROOT / "data/taxonomy/profile_output_classes_v1.csv")
        for profile in ("broad", "focused"):
            ids = {row["class_id"] for row in profile_rows if row["profile"] == profile}
            self.assertTrue({"/m/03kmc9", "/m/0912c9"}.issubset(ids))

    def test_audit_catches_reused_session_and_existing_source(self):
        fields, log = csv_rows(LOG)
        for row in log[:2]:
            row.update(collection_status="recorded", session_id="same-session",
                       source_ids="Freesound:100032", audio_sha256="a" * 64)
        with tempfile.TemporaryDirectory() as folder:
            temporary = Path(folder) / "recording_log.csv"
            with temporary.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(log)
            result = audit_real_collection.audit(log_path=temporary)
        self.assertEqual(result["recorded"], 2)
        self.assertTrue(any("source overlaps an existing experiment" in issue
                            for issue in result["issues"]))
        self.assertTrue(any("session reused" in issue for issue in result["issues"]))
        self.assertTrue(any("audio hash duplicates" in issue for issue in result["issues"]))


if __name__ == "__main__":
    unittest.main()
