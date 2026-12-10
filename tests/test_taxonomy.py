import csv
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TaxonomyTests(unittest.TestCase):
    def test_registry_has_all_527_unique_audioset_classes_unvalidated(self):
        with (ROOT / "data/taxonomy/quantasound_taxonomy.csv").open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 527)
        self.assertEqual(len({row["class_id"] for row in rows}), 527)
        for row in rows:
            self.assertEqual(row["recognition_status"], "aspirational")
            self.assertEqual(row["recognition_validated"], "false")
            self.assertEqual(row["separation_available"], "false")
            self.assertEqual(row["cancellation_available"], "false")

    def test_registry_class_ids_match_official_index_and_hierarchy(self):
        with (ROOT / "data/taxonomy/class_labels_indices.csv").open(encoding="utf-8-sig", newline="") as file:
            official = list(csv.DictReader(file))
        with (ROOT / "data/taxonomy/quantasound_taxonomy.csv").open(encoding="utf-8", newline="") as file:
            registry = list(csv.DictReader(file))
        self.assertEqual([row["class_id"] for row in registry], [row["mid"] for row in official])
        ontology = json.loads((ROOT / "data/taxonomy/audioset_ontology.json").read_text(encoding="utf-8"))
        ontology_ids = {node["id"] for node in ontology}
        for row in registry:
            self.assertTrue(set(json.loads(row["parent_ids"])).issubset(ontology_ids))


if __name__ == "__main__":
    unittest.main()
