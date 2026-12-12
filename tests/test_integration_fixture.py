"""Exercise the real checkpoint and shared audio/prediction contracts together."""
import json
import unittest
from pathlib import Path

import jsonschema

from quantasound.contracts import AudioPacket
from quantasound.inference import predict_for_processing


ROOT = Path(__file__).resolve().parents[1]


class IndependentIntegrationTests(unittest.TestCase):
    def test_controlled_audio_reaches_classifier_without_claiming_anc(self):
        fixture = ROOT / "tests/fixtures/mixture.wav"
        packet = AudioPacket.from_wav_bytes(fixture.read_bytes(), "controlled_fixture")
        result = predict_for_processing(packet.samples, packet.sample_rate, packet.audio_id)
        schema = json.loads((ROOT / "data/schemas/sound_context.schema.json").read_text())
        jsonschema.validate(result, schema)
        self.assertEqual(result["audio_id"], packet.audio_id)
        self.assertEqual(result["sample_rate"], packet.sample_rate)
        self.assertEqual(len(result["probabilities"]), 47)
        self.assertFalse(result["automatic_control_allowed"])
        self.assertTrue(result["model_version"].startswith("esc50-cnn-"))


if __name__ == "__main__":
    unittest.main()
