"""Report end-to-end date accuracy on the sample page reserved for testing."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from segmentation import RowSegmenter
from training.fields import LABELS, ROOT
from training.refine import encode, predict, save_rows


def date_report(rows):
    exact = year = 0
    for row in rows:
        expected = row["reference"].casefold().split()
        words = row["prediction"].casefold().split()
        exact += words[-len(expected):] == expected
        year += words[-1:] == expected[-1:]
    return {"rows": len(rows), "date_exact": exact, "year_exact": year}


def page_rows(folder):
    page = ROOT / "example_imgs/image.png"
    rows = RowSegmenter(folder, debug=False).process_image(page)
    if len(rows) != 15:
        raise ValueError("Review page segmentation before comparing row numbers")
    # Row 1 also appears as a record in the source training data.
    return [dict(path=f"row_{number}.png", trans=text)
            for number, text in LABELS["image_page_test_dates"].items()]


def date_column_start(gray):
    # The notebook holds the only copy of the divider detector.
    notebook = json.loads((ROOT / "AHRT_Notebook.ipynb").read_text())
    source = next(c["source"] for c in notebook["cells"] if c["metadata"]["id"] == "date_column")
    scope = {"cv2": cv2, "np": np}
    exec("".join(source), scope)
    return scope["date_column_start"](gray)


def column_rows(folder, rows):
    """Crop the date column of each labeled row, as the notebook does."""
    page = cv2.imread(str(ROOT / "example_imgs/image.png"), cv2.IMREAD_GRAYSCALE)
    divider = date_column_start(page)
    if divider is None:
        raise ValueError("No date column found on the test page")
    crops = []
    for row in rows:
        name = "date_" + row["path"]
        cv2.imwrite(str(folder / name), cv2.imread(str(folder / row["path"]))[:, divider:])
        crops.append(dict(path=name, trans=row["trans"]))
    return crops


def evaluate(model_dir, output):
    processor = TrOCRProcessor.from_pretrained(model_dir)
    model = VisionEncoderDecoderModel.from_pretrained(model_dir).eval()
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    with TemporaryDirectory() as directory:
        folder = Path(directory)
        whole = page_rows(folder)
        examples = encode(model, processor, folder, whole + column_rows(folder, whole))
        rows = predict(model, processor.tokenizer, examples)
    save_rows(output, rows)
    print(json.dumps({"whole_row": date_report(rows[:len(whole)]),
                      "date_column": date_report(rows[len(whole):])}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    evaluate(args.model_dir, args.output)
