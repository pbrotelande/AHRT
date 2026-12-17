"""Check the notebook's validation metrics without downloading a model."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import cv2
import numpy as np


class Tokenizer:
    pad_token_id = 0
    texts = ["", "Été  bleu", "E\u0301té bleu", "chat", "chut", "Chat", "Ete bleu"]

    def batch_decode(self, rows, **kwargs):
        return ["".join(self.texts[i] for i in row) for row in rows]


class MetricTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        notebook = json.loads(Path(__file__).with_name("AHRT_Notebook.ipynb").read_text())
        context = {"np": np, "cv2": cv2, "tokenizer": Tokenizer()}
        for cell in notebook["cells"]:
            if cell["metadata"]["id"] in {"date_fields", "metrics", "date_column"}:
                exec("".join(cell["source"]), context)
        cls.divider = staticmethod(context["date_column_start"])
        cls.score = staticmethod(context["compute_metrics"])
        cls.dates = staticmethod(context["date_metrics"])

    def test_date_column(self):
        for name, x in [("image.png", 631), ("Screenshot.png", 323)]:
            gray = cv2.imread(str(Path(__file__).parent / "example_imgs" / name), 0)
            start = self.divider(gray)
            self.assertIsNotNone(start)
            self.assertLessEqual(start, x)
            self.assertGreater(start, x - 0.05 * gray.shape[1])
        self.assertIsNone(self.divider(np.full((200, 500), 255, dtype=np.uint8)))

    def test_date_fields(self):
        refs = ["Jean 11 Juin 93", "12 Paul 3 mars 1898", "Louise 1887 187", "Anne"]
        texts = ["Jean 11 juin 93", "12 Paul", "Louise 1887 180", "Anne"]
        rates = self.dates(refs, texts)
        self.assertEqual(rates["dated_rows"], 3)
        self.assertEqual(rates["date_present"], 2 / 3)
        self.assertEqual(rates["date_exact"], 1 / 3)
        self.assertEqual(self.dates(["Jane"], ["Jane"]), {})

    def test_aligned_loss_includes_eos_and_ignores_padding(self):
        import torch

        notebook = json.loads(Path(__file__).with_name("AHRT_Notebook.ipynb").read_text())
        cell = next(c for c in notebook["cells"] if c["metadata"]["id"] == "encode")
        tree = ast.parse("".join(cell["source"]))
        tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
        scope = {"torch": torch}
        exec(compile(tree, "encode", "exec"), scope)
        loss = scope["transcription_loss"]
        labels = torch.tensor([[0, 3, 2, -100]])
        scores = torch.eye(4)[[0, 3, 2, 1]].unsqueeze(0) * 20
        self.assertLess(loss(scores, labels, 4).item(), 1e-5)
        # A mistaken EOS must be penalized, even though padding follows it.
        scores[0, 2] = scores[0, 1]
        self.assertGreater(loss(scores, labels, 4).item(), 6)
        self.assertAlmostEqual(loss(scores, labels, 4, 6).item(),
                               loss(scores, labels, 4).item() / 2)

    def test_corpus_rates_and_ignored_tokens(self):
        labels = np.array([[1, -100], [3, -100]])
        scores = self.score(SimpleNamespace(
            label_ids=labels, predictions=np.array([[2, 0], [4, -100]])
        ))
        self.assertAlmostEqual(scores["cer"], 1 / 12)
        self.assertAlmostEqual(scores["wer"], 1 / 3)
        np.testing.assert_array_equal(labels[:, 1], [-100, -100])

    def test_case_accents_and_empty_prediction(self):
        scores = self.score(SimpleNamespace(
            label_ids=np.array([[3], [1], [3]]), predictions=np.array([[5], [6], [0]])
        ))
        self.assertEqual(scores["cer"], 7 / 16)
        self.assertEqual(scores["wer"], 3 / 4)


if __name__ == "__main__":
    unittest.main()
