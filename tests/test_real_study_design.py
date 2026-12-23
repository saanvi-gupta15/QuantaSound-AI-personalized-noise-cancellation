"""Prospective test-cohort design and independent-source audit checks."""
from __future__ import annotations

import csv
import hashlib
import tempfile
import unittest
import wave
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

    def test_incoming_wav_is_validated_without_assigning_a_label(self):
        fields, log = csv_rows(LOG)
        with tempfile.TemporaryDirectory() as folder:
            audio_root = Path(folder) / "audio"
            audio_root.mkdir()
            name = "QSREAL1-001_S001_D01.wav"
            wav_path = audio_root / name
            with wave.open(str(wav_path), "wb") as stream:
                stream.setnchannels(1)
                stream.setsampwidth(2)
                stream.setframerate(48000)
                stream.writeframes(b"\0\0" * 480000)
            row = log[0]
            row.update(collection_status="recorded", file_name=name, session_id="S001",
                       source_ids="QS-SRC-001", device_id="D01", microphone_id="M01",
                       location_code="L01", recorded_at_local="2026-12-23T12:00:00+05:30",
                       duration_s="10", sample_rate_hz="48000", channels="1",
                       audio_sha256=hashlib.sha256(wav_path.read_bytes()).hexdigest(),
                       consent_record_id="C001", privacy_review="cleared", collector_id="K01")
            private_log = Path(folder) / "recording_log.csv"
            with private_log.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(log)
            result = audit_real_collection.audit(log_path=private_log, audio_root=audio_root)
            self.assertEqual(result["issues"], [])
            self.assertEqual(result["validated_recording_ids"], ["QSREAL1-001"])
            self.assertFalse(result["ground_truth_assigned"])
            self.assertFalse(result["ready_for_annotation"])
            row["sample_rate_hz"] = "44100"
            with private_log.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(log)
            mismatch = audit_real_collection.audit(log_path=private_log, audio_root=audio_root)
            self.assertTrue(any("logged sample_rate_hz differs from WAV" in issue
                                for issue in mismatch["issues"]))

    def test_unsupported_pcm_depth_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "eight_bit.wav"
            with wave.open(str(path), "wb") as stream:
                stream.setnchannels(1)
                stream.setsampwidth(1)
                stream.setframerate(48000)
                stream.writeframes(b"\x80" * 480000)
            _, issues, _ = audit_real_collection.inspect_pcm_wav(path)
            self.assertIn("original WAV must be 16-bit or 24-bit PCM", issues)
            pcm24 = Path(folder) / "twenty_four_bit.wav"
            with wave.open(str(pcm24), "wb") as stream:
                stream.setnchannels(1)
                stream.setsampwidth(3)
                stream.setframerate(48000)
                stream.writeframes(b"\0\0\0" * 480000)
            details, issues, _ = audit_real_collection.inspect_pcm_wav(pcm24)
            self.assertEqual(issues, [])
            self.assertEqual(details["bit_depth"], 24)


if __name__ == "__main__":
    unittest.main()
