"""Check the released audio and prediction contract without inventing acoustic truth."""
from __future__ import annotations

import hashlib
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import jsonschema
import numpy as np
from scipy.io import wavfile

from scripts.evaluate_microphone_audio import read_packet
from src.quantasound.contracts import AudioPacket
from src.quantasound.service import (PROFILES, get_profile_bundle,
                                    predict_sound_context, scan_sound_context)


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures/integration_audio_v1"
SCHEMA = json.loads((ROOT / "data/schemas/sound_context.schema.json").read_text())


class FinalMLHandoffTests(unittest.TestCase):
    def test_cli_exports_both_profile_contexts(self):
        with tempfile.TemporaryDirectory() as folder:
            for profile in ("broad", "focused"):
                with self.subTest(profile=profile):
                    output = Path(folder) / f"{profile}.json"
                    process = subprocess.run(
                        [sys.executable, "-m", "scripts.predict_for_rayna",
                         str(FIXTURES / "mix_3.wav"), "--model", profile,
                         "--audio-id", "controlled_3_source_v1", "--output", str(output)],
                        cwd=ROOT, capture_output=True, text=True)
                    self.assertEqual(process.returncode, 0, process.stderr)
                    result = json.loads(output.read_text())
                    jsonschema.validate(result, SCHEMA)
                    self.assertEqual(result["recognition_profile"], profile)

    def test_profile_class_handoff_matches_checkpoints(self):
        with (ROOT / "data/taxonomy/profile_output_classes_v1.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 58)
        for profile, expected_count in (("broad", 47), ("focused", 11)):
            output = [row for row in rows if row["profile"] == profile]
            self.assertEqual(len(output), expected_count)
            self.assertEqual(len({row["class_id"] for row in output}), expected_count)
            self.assertTrue(all(row["recognition_evidence_status"] ==
                                "experimental_trained_unvalidated" for row in output))
            self.assertTrue(all(row["checkpoint_sha256"] == PROFILES[profile]["sha256"]
                                for row in output))
            _, checkpoint, taxonomy, _ = get_profile_bundle(profile)
            trained = set(checkpoint["trained_class_ids"])
            self.assertEqual([(row["class_id"], row["display_name"]) for row in output],
                             [(row["class_id"], row["display_name"]) for row in taxonomy
                              if row["class_id"] in trained])

    def test_checked_in_example_json(self):
        for profile in ("broad", "focused"):
            path = FIXTURES / f"sound_context_{profile}_mix3.json"
            result = json.loads(path.read_text())
            jsonschema.validate(result, SCHEMA)
            self.assertEqual(result["recognition_profile"], profile)
            self.assertEqual(result["checkpoint_sha256"], PROFILES[profile]["sha256"])
            self.assertEqual(result["audio_id"], "controlled_3_source_v1")

    def test_controlled_wavs_and_stems_reconstruct(self):
        manifest = json.loads((FIXTURES / "manifest.json").read_text())
        self.assertFalse(manifest["semantic_sound_labels_verified"])
        for entry in [source["audio"] for source in manifest["sources"]] + [
                item for mix in manifest["mixtures"] for item in
                [mix["mixture"], mix["unwanted_reference"], *mix["stems"]]]:
            path = FIXTURES / entry["path"]
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), entry["sha256"])
            rate, samples = wavfile.read(path)
            self.assertEqual(rate, 16000)
            self.assertEqual(samples.shape, (64000,))
            self.assertEqual(samples.dtype, np.float32)
            self.assertTrue(np.isfinite(samples).all())
            self.assertLessEqual(float(np.max(np.abs(samples))), 1)
            AudioPacket.from_wav_bytes(path.read_bytes(), "fixture")
        for mix in manifest["mixtures"]:
            mixture = wavfile.read(FIXTURES / mix["mixture"]["path"])[1]
            stems = [wavfile.read(FIXTURES / item["path"])[1] for item in mix["stems"]]
            unwanted = wavfile.read(FIXTURES / mix["unwanted_reference"]["path"])[1]
            np.testing.assert_allclose(mixture, np.sum(stems, axis=0), atol=1e-7)
            np.testing.assert_allclose(unwanted, np.sum(stems[1:], axis=0), atol=1e-7)
            self.assertEqual(len(mix["components"]), mix["source_count"])
        try:
            import imageio_ffmpeg
        except ImportError:
            return
        for path in FIXTURES.glob("*.wav"):
            process = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error",
                                      "-i", str(path), "-f", "null", "-"],
                                     capture_output=True, text=True)
            self.assertEqual(process.returncode, 0, f"{path.name}: {process.stderr}")

    def test_both_profiles_json_silence_and_multiple_candidates(self):
        packet = AudioPacket.from_wav_bytes((ROOT / "tests/fixtures/mixture.wav").read_bytes(),
                                           "synthetic_fixture", "fixture:tones")
        for profile, expected_count in (("broad", 47), ("focused", 11)):
            with self.subTest(profile=profile):
                result = predict_sound_context(packet, profile)
                jsonschema.validate(result, SCHEMA)
                self.assertEqual(result["recognition_profile"], profile)
                self.assertEqual(result["checkpoint_sha256"], PROFILES[profile]["sha256"])
                self.assertEqual(len(result["probabilities_by_class_id"]), expected_count)
                self.assertGreater(len(result["detections"]), 1)
                self.assertFalse(result["automatic_control_allowed"])
                scan = scan_sound_context(packet, profile)
                self.assertEqual(scan["window_count"], 1)
                self.assertEqual(scan["recognition_profile"], profile)
                jsonschema.validate(scan["first_window_main_prediction"], SCHEMA)
                quiet = AudioPacket.from_array(np.zeros(16000, np.float32), 16000,
                                               "fixture", "fixture:silence")
                silent = predict_sound_context(quiet, profile)
                self.assertEqual(silent["status"], "silence")
                self.assertEqual(silent["detections"], [])

    def test_duration_and_bad_input(self):
        for seconds in (0.25, 6.0):
            packet = AudioPacket.from_array(np.zeros(round(seconds * 16000), np.float32),
                                           16000, "fixture", f"fixture:{seconds}")
            result = scan_sound_context(packet, "broad")
            self.assertEqual(result["duration_s"], seconds)
            self.assertEqual(result["windows"][-1]["end_s"], seconds)
        with tempfile.TemporaryDirectory() as folder:
            bad = Path(folder) / "invalid.wav"
            bad.write_bytes(b"not a wav")
            with self.assertRaises(ValueError):
                read_packet(bad)
        with self.assertRaises(ValueError):
            AudioPacket.from_array(np.array([np.nan], np.float32), 16000,
                                   "fixture", "fixture:nan")
        with self.assertRaises(ValueError):
            predict_sound_context(AudioPacket.from_array(np.zeros(16000, np.float32),
                                                         16000, "fixture", "fixture:bad"),
                                  "unknown")

    def test_media_decoding_uses_existing_reader(self):
        try:
            import imageio_ffmpeg
        except ImportError:
            self.skipTest("Optional imageio-ffmpeg is unavailable")
        source = FIXTURES / "mix_2.wav"
        with tempfile.TemporaryDirectory() as folder:
            for extension, codec in (("mp3", "libmp3lame"), ("m4a", "aac"),
                                     ("mp4", "aac")):
                with self.subTest(extension=extension):
                    target = Path(folder) / f"audio.{extension}"
                    process = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error",
                                              "-y", "-i", str(source), "-c:a", codec,
                                              str(target)], capture_output=True, text=True)
                    self.assertEqual(process.returncode, 0, process.stderr)
                    packet, metadata = read_packet(target)
                    self.assertEqual(metadata["source_format"], extension)
                    self.assertEqual(packet.channels, 1)
                    self.assertGreater(packet.duration_s, 3.9)
                    jsonschema.validate(predict_sound_context(packet, "focused"), SCHEMA)


if __name__ == "__main__":
    unittest.main()
