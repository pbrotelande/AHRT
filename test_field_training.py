import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2

from date_review import date_status, page_review
from training.fields import build_fields, LABELS, ROOT
from training.reviewed import reviewed_rows


class FieldTests(unittest.TestCase):
    def test_field_provenance(self):
        refs = json.loads((ROOT / "dataset_etat_civil/data.json").read_text())["data"]
        blocked = {f"table{i}.png" for i in LABELS["validation_ids"]}
        originals = {r["path"]: r["trans"] for r in refs}
        with TemporaryDirectory() as folder:
            records = build_fields(Path(folder))
            self.assertEqual(len(records), len({r["path"] for r in records}))
            self.assertEqual(sum(r["field"] == "name" for r in records), 74)
            self.assertEqual(sum(r["field"] == "date" for r in records), 102)
            for r in records:
                self.assertNotIn(r["source"], blocked)
                self.assertFalse(r["source"].startswith("image.png"))
                if r["source"] in originals:
                    self.assertIn(r["trans"], originals[r["source"]])
                else:
                    self.assertTrue(r["source"].startswith("Screenshot.png#"))
                self.assertGreater(cv2.imread(str(Path(folder) / r["path"]), 0).std(), 1)

    def test_review_is_conservative(self):
        self.assertEqual(date_status("Jean 26 8bre 1864", "26 octobre 1864"), "agree")
        self.assertEqual(date_status("Anne 1882 16", "1882 18"), "disagree")
        self.assertEqual(date_status("Anne 3 juin 52", "3 juin 1852"), "disagree")
        self.assertEqual(date_status("Louis 31 avril 1860", "31 avril 1860"), "check_format")
        self.assertEqual(date_status("Marie 2 févier 1850", None), "check_format")
        self.assertEqual(date_status("Jean 14 mai 1850", None), "no_divider")
        self.assertEqual(date_status("Jean", "1 mai 1900"), "missing_or_incomplete")
        # The second reading may be a whole row. Only its trailing date counts.
        self.assertEqual(date_status("Jean 7 juin 1871", "Jean 5 juin 1871"), "disagree")
        self.assertEqual(date_status("Jean 7 juin 1871", "Jeam 7 Juin 1871"), "agree")
        self.assertEqual(date_status("Jean 7 juin 1871", "Jean"), "second_reading_unclear")

    def test_year_far_from_the_page_is_flagged(self):
        rows = [f"Jean 1 mai {year}" for year in (1863, 1864, 1865, 1870, 1890, 1872)] + ["Anne 2 Avel 1850"]
        self.assertEqual(page_review(rows, rows),
                         ["agree"] * 4 + ["year_outlier", "agree", "check_format"])
        self.assertEqual(page_review(rows[:6]), ["no_divider"] * 4 + ["year_outlier", "no_divider"])
        # Too few years to trust a median, and two-digit years have no century.
        self.assertEqual(page_review(rows[3:5], rows[3:5]), ["agree", "agree"])
        short = ["Jean 1 mai 52"] * 5 + ["Jean 1 mai 99"]
        self.assertEqual(page_review(short, short), ["agree"] * 6)
        belgian = ["Anne 1882 16"] * 5 + ["Anne 1852 17"]
        self.assertEqual(page_review(belgian, belgian), ["agree"] * 5 + ["year_outlier"])

    def test_only_verified_rows_are_reused(self):
        with TemporaryDirectory() as folder:
            csv_path = Path(folder) / "transcriptions.csv"
            csv_path.write_text("row,transcription,corrected_text\n1,guess,\n2,wrong,Marie 2 juin 1880\n")
            with self.assertRaises(FileNotFoundError):
                reviewed_rows(csv_path)
            (Path(folder) / "row_2.png").touch()
            self.assertEqual(reviewed_rows(csv_path), [{"path": "row_2.png", "trans": "Marie 2 juin 1880"}])

    def test_notebook_helpers_in_sync(self):
        notebook = json.loads((ROOT / "AHRT_Notebook.ipynb").read_text())
        sources = ["".join(cell["source"]) for cell in notebook["cells"]]
        self.assertIn((ROOT / "date_review.py").read_text(), sources)

    def test_validation_and_page_scoring(self):
        from training.refine import score, split_rows
        from training.benchmark import date_report

        train, validation = split_rows()
        self.assertEqual(len(validation), 10)
        self.assertTrue({r["path"] for r in train}.isdisjoint(r["path"] for r in validation))
        examples = [
            {"reference": "Jean 1 mai 1880", "prediction": "Jean 1 Mai 1880"},
            {"reference": "Anne 1887 42", "prediction": "Anne 1887 41"},
            {"reference": "Pierre 6 mars 52", "prediction": "Pierre"},
        ]
        metrics = score(examples)
        self.assertEqual((metrics["dated_rows"], metrics["date_present"], metrics["date_exact"]), (3, 2, 1))
        self.assertEqual(date_report([
            {"reference": "1 mai 1880", "prediction": "Jean 1 Mai 1880"},
            {"reference": "2 mars 1860", "prediction": "Anne 3 mars 1860"},
            {"reference": "6 juin 1861", "prediction": ""},
        ]), {"rows": 3, "date_exact": 1, "year_exact": 2})
