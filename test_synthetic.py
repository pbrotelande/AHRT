import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from training.fields import LABELS, ROOT
from training.synthetic import augment, build_synthetic, join, register_of


class SyntheticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.folder = Path(cls.temp.name) / "data"
        cls.records = build_synthetic(cls.folder, copies=1)
        source = json.loads((ROOT / "dataset_etat_civil/data.json").read_text())["data"]
        cls.labels = {r["path"]: r["trans"] for r in source}

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_held_out_rows_never_used(self):
        held_out = {f"table{i}.png" for i in LABELS["validation_ids"]}
        for record in self.records:
            for key in ("path", "source", "name_from", "date_from"):
                self.assertNotIn(record.get(key), held_out)
            self.assertFalse(str(record.get("source", "")).startswith("image.png"))

    def test_counts_and_unique_files(self):
        kinds = [r["kind"] for r in self.records]
        self.assertEqual(kinds.count("original"), 90)
        self.assertEqual(kinds.count("field"), 176)
        self.assertGreater(kinds.count("recombined"), 400)
        self.assertEqual(kinds.count("augmented"), len(self.records) - kinds.count("augmented"))
        self.assertEqual(len({r["path"] for r in self.records}), len(self.records))
        manifest = json.loads((self.folder / "data.json").read_text())["data"]
        self.assertEqual(len(manifest), len(self.records))
        self.assertFalse((self.folder / "_crops").exists())

    def test_recombined_labels_join_real_labels(self):
        for record in self.records:
            if record["kind"] != "recombined":
                continue
            name_index = int(record["name_from"][5:-4])
            date_index = int(record["date_from"][5:-4])
            self.assertEqual(register_of(name_index), register_of(date_index))
            self.assertNotEqual(name_index, date_index)
            name = self.labels[record["name_from"]].split()
            date = self.labels[record["date_from"]].split()
            suffix = 2 if 50 <= date_index < 70 else 3
            self.assertEqual(record["trans"].split(), name[:-suffix] + date[-suffix:])

    def test_registers_match_readme(self):
        readme = (ROOT / "dataset_etat_civil/readme.txt").read_text(encoding="utf-8-sig")
        for line in readme.splitlines():
            first, last = map(int, line.split(":")[0].split("-"))
            self.assertEqual({register_of(i) for i in range(first, last + 1)}, {register_of(first)})
            self.assertNotEqual(register_of(first), register_of(first - 1) if first else None)

    def test_augmented_copies_keep_label_and_size(self):
        by_path = {r["path"]: r for r in self.records}
        for record in self.records:
            if record["kind"] == "augmented":
                source = by_path[record["source"]]
                self.assertEqual(record["trans"], source["trans"])
                a = cv2.imread(str(self.folder / record["path"]))
                b = cv2.imread(str(self.folder / source["path"]))
                self.assertEqual(a.shape, b.shape)

    def test_helpers(self):
        left = np.zeros((40, 100, 3), np.uint8)
        right = np.full((80, 60, 3), 255, np.uint8)
        self.assertEqual(join(left, right).shape, (40, 130, 3))
        image = np.full((50, 200, 3), 230, np.uint8)
        cv2.putText(image, "12 mai 1870", (5, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (20, 20, 20), 2)
        out = augment(image, random.Random(0))
        self.assertEqual(out.shape, image.shape)
        self.assertLess(out.mean(), 255)
        self.assertGreater(out.std(), 5)


if __name__ == "__main__":
    unittest.main()
