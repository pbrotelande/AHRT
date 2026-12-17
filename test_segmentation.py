import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from segmentation import RowSegmenter


ROOT = Path(__file__).parent


class RowTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.segmenter = RowSegmenter(folder.name)

    def test_colab_cell_matches_module(self):
        notebook = json.loads((ROOT / "AHRT_Notebook.ipynb").read_text())
        sources = ["".join(cell["source"]) for cell in notebook["cells"]]
        self.assertIn((ROOT / "segmentation.py").read_text(), sources)

    def test_example_pages(self):
        # Check each handwritten line's center, so a duplicate can't hide a miss.
        for name, count, first, last in [
            ("Screenshot.png", 36, 24, 594),
            ("image.png", 15, 36, 644),
        ]:
            page = cv2.imread(str(ROOT / "example_imgs" / name))
            for scale, angle in [(1, 0), (0.75, 0), (1.5, 0), (1, 2), (1, -2)]:
                with self.subTest(page=name, scale=scale, angle=angle):
                    scan = cv2.resize(page, None, fx=scale, fy=scale)
                    h, w = scan.shape[:2]
                    rotation = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
                    scan = cv2.warpAffine(scan, rotation, (w, h), borderValue=(255,) * 3)
                    path = self.segmenter.output_folder / "scan.png"
                    cv2.imwrite(str(path), scan)
                    rows = self.segmenter.process_image(path)
                    self.assertEqual(len(rows), count)
                    aligned = cv2.imread(str(path.parent / "debug_rows.png"))
                    margin = (aligned.shape[0] - h) // 2
                    centers = np.linspace(first, last, count) * scale + margin
                    for i, ((crop, (x, y, width, height)), center) in enumerate(zip(rows, centers), 1):
                        self.assertLess(y, center)
                        self.assertGreater(y + height, center)
                        self.assertEqual((x, width), (0, w))
                        saved = cv2.imread(str(path.parent / f"row_{i}.png"))
                        np.testing.assert_array_equal(saved, crop)

    def test_blank_single_and_missing_lines(self):
        for baselines in [[], [45], [40, 80, 160, 200]]:
            with self.subTest(baselines=baselines):
                page = np.full((230, 600, 3), 255, np.uint8)
                for y in baselines:
                    cv2.putText(page, "Name   Jean   12  Mars  1894", (15, y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (10,) * 3, 2)
                path = self.segmenter.output_folder / "test.png"
                cv2.imwrite(str(path), page)
                rows = self.segmenter.process_image(path)
                self.assertEqual(len(rows), len(baselines))
                for crop, _ in rows:
                    self.assertTrue(np.all(crop[:5] == 255))
                    self.assertTrue(np.all(crop[-5:] == 255))


if __name__ == "__main__":
    unittest.main()
