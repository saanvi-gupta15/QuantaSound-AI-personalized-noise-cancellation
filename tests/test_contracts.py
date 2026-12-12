import unittest
import json
from io import BytesIO
from pathlib import Path

import jsonschema
import numpy as np
from scipy.io import wavfile

from quantasound.contracts import AudioPacket


class AudioPacketTests(unittest.TestCase):
    def test_wav_packet_has_versioned_metadata_without_embedding_audio(self):
        stream=BytesIO()
        wavfile.write(stream,16000,np.array([0,16384,-16384],dtype=np.int16))
        packet=AudioPacket.from_wav_bytes(stream.getvalue(),"upload")
        self.assertEqual(packet.samples.dtype,np.float32)
        self.assertEqual(packet.channels,1)
        self.assertEqual(packet.sample_count,3)
        self.assertAlmostEqual(float(packet.samples[1]),0.5)
        self.assertEqual(packet.metadata()["schema_version"],"1.0")
        self.assertNotIn("waveform",packet.metadata())
        schema=json.loads((Path(__file__).resolve().parents[1]/
                           "data/schemas/audio_packet.schema.json").read_text(encoding="utf-8"))
        jsonschema.validate(packet.metadata(),schema)

    def test_invalid_audio_is_rejected(self):
        with self.assertRaises(ValueError):
            AudioPacket.from_wav_bytes(b"", "upload")
        with self.assertRaises(ValueError):
            AudioPacket.from_wav_bytes(b"not a wav", "upload")
        with self.assertRaises(ValueError):
            AudioPacket.from_array(np.array([],dtype=np.float32),16000,"test","a")
        with self.assertRaises(ValueError):
            AudioPacket.from_array(np.array([np.nan],dtype=np.float32),16000,"test","a")
        with self.assertRaises(ValueError):
            AudioPacket.from_array(np.array([2.0],dtype=np.float32),16000,"test","a")


if __name__=="__main__": unittest.main()
