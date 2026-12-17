"""Materialize extra, training-only field crops from the repository scans."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from segmentation import RowSegmenter

ROOT = Path(__file__).resolve().parents[1]
LABELS = json.loads(Path(__file__).with_name("field_labels.json").read_text())


def build_fields(output):
    output.mkdir(parents=True, exist_ok=True)
    records = []

    def save(image, name, text, source, field, box):
        if not cv2.imwrite(str(output / name), image):
            raise OSError(name)
        records.append(dict(path=name, trans=text, source=source, field=field, box=box))

    dataset = ROOT / "dataset_etat_civil"
    rows = json.loads((dataset / "data.json").read_text())["data"]
    excluded = set(LABELS["validation_ids"]) | set(LABELS["exclude_uncertain"])
    known = {f"table{i}.png": i for i in range(len(LABELS["column_x_per_810_pixels"]))}
    for row in rows:
        source = row["path"]
        index = known.get(source)
        if index is None or index in excluded:
            continue
        image = cv2.imread(str(dataset / source))
        height, width = image.shape[:2]
        cut = round(width * LABELS["column_x_per_810_pixels"][index] / 810)
        # The Belgian rows end with year and register number.
        tokens = row["trans"].split()
        suffix = 2 if 50 <= index < 70 else 3
        for field, x0, x1, words in [
            ("name", 0, cut, tokens[:-suffix]),
            ("date", cut, width, tokens[-suffix:]),
        ]:
            save(image[:, x0:x1], f"{field}_{index}.png", " ".join(words),
                 source, field, [x0, 0, x1, height])

    with TemporaryDirectory() as temp:
        rows = RowSegmenter(temp, debug=False).process_image(ROOT / "example_imgs/Screenshot.png")
        if len(rows) != 36:
            raise ValueError("Recheck the 36 source rows before using the date annotations")
        for number, text in LABELS["screenshot_dates"].items():
            image, (_, y, width, height) = rows[int(number) - 1]
            save(image[:, 321:], f"scan_{number}.png", text, f"Screenshot.png#{number}",
                 "date", [321, y, width, y + height])

    (output / "data.json").write_text(json.dumps({"data": records}, indent=2, ensure_ascii=False))
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(f"Saved {len(build_fields(args.output))} training crops to {args.output}")
