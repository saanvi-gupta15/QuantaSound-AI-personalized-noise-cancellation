import unittest
import csv
import hashlib

import numpy as np
import json
import tempfile
from unittest.mock import patch
from pathlib import Path
from scipy.io import wavfile
from quantasound.dataset import ManifestAudioDataset, load_manifest
from scripts.build_mixtures import generate
from quantasound.baseline import run_baseline

from quantasound.data import assert_group_disjoint, mix_sources_at_snr, split_by_group


class DataFoundationTests(unittest.TestCase):
    def test_shared_controlled_fixture_reconstructs_and_has_matching_reference(self):
        root=Path(__file__).resolve().parents[1]/"tests/fixtures"
        manifest=json.loads((root/"manifest.json").read_text(encoding="utf-8"))
        mixture=wavfile.read(root/"mixture.wav")[1]
        desired=wavfile.read(root/"desired_stem.wav")[1]
        unwanted=wavfile.read(root/"unwanted_stem.wav")[1]
        reference=wavfile.read(root/"correlated_reference.wav")[1]
        np.testing.assert_allclose(mixture,desired+unwanted,atol=1e-6)
        np.testing.assert_array_equal(reference,unwanted)
        self.assertEqual(manifest["mode"],"controlled_reference")
        self.assertEqual(manifest["sources"][1]["class_id"],None)
        for name,digest in manifest["sha256"].items():
            self.assertEqual(hashlib.sha256((root/f"{name}.wav").read_bytes()).hexdigest(),digest)

    def test_manifest_rejects_duplicate_recordings_and_cross_split_sources(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"records.jsonl"
            row={"recording_id":"a","group_id":"source","audio_uri":"a.wav",
                 "labels":["/m/a"],"label_completeness":"complete","split":"train"}
            path.write_text(json.dumps(row)+"\n"+json.dumps(row),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"Duplicate recording"):
                load_manifest(path)
            other={**row,"recording_id":"b","split":"test"}
            path.write_text(json.dumps(row)+"\n"+json.dumps(other),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"leaks across splits"):
                load_manifest(path)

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

    def test_training_waveform_mixup_merges_three_state_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            wave=(0.8*np.sin(2*np.pi*440*np.arange(64000)/16000)).astype(np.float32)
            wavfile.write(root/"a.wav",16000,wave)
            wavfile.write(root/"b.wav",16000,wave)
            rows=[{"recording_id":"a","source_id":"a","group_id":"a","audio_uri":"a.wav",
                   "labels":["a"],"observed_labels":["a","b","c"],
                   "label_completeness":"weak","split":"train"},
                  {"recording_id":"b","source_id":"b","group_id":"b","audio_uri":"b.wav",
                   "labels":["d"],"observed_labels":["b","d"],
                   "label_completeness":"weak","split":"train"}]
            taxonomy=[{"class_id":name} for name in ("a","b","c","d")]
            dataset=ManifestAudioDataset(rows,taxonomy,"train",root,mixup_probability=1.0)
            with patch("quantasound.dataset.log_mel_spectrogram",side_effect=lambda audio, rate: audio) as frontend:
                mixed,target,observed=dataset[0]
            self.assertEqual(target.tolist(),[1.0,0.0,0.0,1.0])
            self.assertEqual(observed.tolist(),[1.0,1.0,0.0,1.0])
            self.assertEqual(frontend.call_args.args[1],16000)
            self.assertLessEqual(float(np.max(np.abs(mixed))),1.0)
            with self.assertRaises(ValueError):
                ManifestAudioDataset(rows,taxonomy,"validation",root,mixup_probability=0.5)

    def test_mixture_cli_generator_respects_splits_and_preserves_stems(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);rows=[]
            for split in ("train","validation","test"):
                for idx,class_id in enumerate(("/m/a","/m/b")):
                    name=f"{split}_{idx}.wav"
                    wave=(np.sin(2*np.pi*(220+idx*120)*np.arange(16000)/16000)*0.1).astype(np.float32)
                    wavfile.write(root/name,16000,wave)
                    rows.append({"recording_id":name,"group_id":f"{split}_group_{idx}","dataset":"fixture",
                                 "source_id":name,"audio_uri":name,"sample_rate":16000,"channels":1,
                                 "duration_s":1,"labels":[class_id],"observed_labels":[class_id],
                                 "label_completeness":"weak","license":"test","split":split})
            sources=root/"sources.jsonl";sources.write_text("".join(json.dumps(r)+"\n" for r in rows),encoding="utf-8")
            manifest=generate(sources,root/"out",count_per_split=1,min_sources=2,max_sources=2,duration_s=1,seed=4)
            mixtures=load_manifest(manifest)
            self.assertEqual({r["split"] for r in mixtures},{"train","validation","test"})
            self.assertTrue(all(set(r["labels"])=={"/m/a","/m/b"} for r in mixtures))
            self.assertTrue(all(Path(manifest.parent,r["audio_uri"]).exists() for r in mixtures))
            for row in mixtures:
                stems=[wavfile.read(Path(manifest.parent,uri))[1] for uri in row["mixture_stem_uris"]]
                mixture=wavfile.read(Path(manifest.parent,row["audio_uri"]))[1]
                self.assertEqual(len(stems),len(row["mixture_sources"]))
                np.testing.assert_allclose(mixture,np.sum(np.stack(stems),axis=0,dtype=np.float32),atol=1e-6)
            self.assertTrue(all(r["label_completeness"]=="weak" for r in mixtures))

    def test_random_forest_baseline_runs_on_weak_rows_with_observed_classes(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);rows=[];taxonomy=root/"taxonomy.csv"
            with taxonomy.open("w",newline="",encoding="utf-8") as file:
                writer=csv.DictWriter(file,fieldnames=["class_id","display_name"]);writer.writeheader()
                writer.writerows([{"class_id":"/m/a","display_name":"A"},{"class_id":"/m/b","display_name":"B"},
                                  {"class_id":"/m/c","display_name":"C"}])
            for split in ("train","validation","test"):
                for idx,(class_id,frequency) in enumerate((("/m/a",220),("/m/b",660))):
                    name=f"{split}_{idx}.wav"
                    audio=(0.1*np.sin(2*np.pi*frequency*np.arange(16000)/16000)).astype(np.float32)
                    wavfile.write(root/name,16000,audio)
                    rows.append({"recording_id":name,"group_id":f"{split}_{idx}","audio_uri":name,
                                 "labels":[class_id],"observed_labels":["/m/a","/m/b"],
                                 "label_completeness":"weak","split":split})
            manifest=root/"records.jsonl"
            manifest.write_text("".join(json.dumps(row)+"\n" for row in rows),encoding="utf-8")
            report=run_baseline(manifest,taxonomy,root/"baseline.json",n_estimators=5)
            self.assertEqual(report["rows_by_split"],{"train":2,"validation":2,"test":2})
            self.assertIn("test_micro_f1",report)
            self.assertEqual(report["evaluated_class_count"],2)
            self.assertEqual(report["per_class"][2]["observed_test"],0)


if __name__ == "__main__":
    unittest.main()
