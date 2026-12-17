"""Generate extra training rows from the real scans, never from validation or test rows.

Two label-preserving sources:

* Recombined rows. Within one register (same hand, ink and layout), the name part of
  one row is joined to the date part of another. The label joins the matching words.
* Augmented copies. Small rotations, shear, blur, ink thickness, contrast and noise
  applied to every original row, recombined row and field crop.
"""
import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

from training.fields import LABELS, ROOT, build_fields

DATASET = ROOT / "dataset_etat_civil"
# dataset_etat_civil/readme.txt: 0-10, 11-19, then blocks of ten from 20 to 99.
REGISTERS = [range(0, 11), range(11, 20)] + [range(start, start + 10) for start in range(20, 100, 10)]


def register_of(index):
    return next(number for number, block in enumerate(REGISTERS) if index in block)


def date_suffix(index):
    # The Belgian rows end with year and register number instead of day, month and year.
    return 2 if 50 <= index < 70 else 3


def usable_rows():
    """Training rows with a verified column cut, keyed by register."""
    rows = json.loads((DATASET / "data.json").read_text())["data"]
    excluded = set(LABELS["validation_ids"]) | set(LABELS["exclude_uncertain"])
    columns = LABELS["column_x_per_810_pixels"]
    by_register = {}
    for row in rows:
        index = int(row["path"].removeprefix("table").removesuffix(".png"))
        if index in excluded or columns[index] is None:
            continue
        image = cv2.imread(str(DATASET / row["path"]))
        cut = round(image.shape[1] * columns[index] / 810)
        tokens = row["trans"].split()
        suffix = date_suffix(index)
        by_register.setdefault(register_of(index), []).append(dict(
            index=index, image=image, cut=cut,
            name=" ".join(tokens[:-suffix]), date=" ".join(tokens[-suffix:]),
        ))
    return by_register


def join(left, right):
    """Place two crops side by side at the left crop's height."""
    height = left.shape[0]
    width = max(1, round(right.shape[1] * height / right.shape[0]))
    right = cv2.resize(right, (width, height), interpolation=cv2.INTER_AREA)
    return np.hstack([left, right])


def recombine(by_register):
    for register, rows in sorted(by_register.items()):
        for a in rows:
            for b in rows:
                if a is b:
                    continue
                image = join(a["image"][:, :a["cut"]], b["image"][:, b["cut"]:])
                yield (f"mix_{a['index']}_{b['index']}.png", image, f"{a['name']} {b['date']}",
                       dict(register=register, name_from=f"table{a['index']}.png",
                            date_from=f"table{b['index']}.png"))


def augment(image, rng):
    """Return a plausible rescan of the same handwriting."""
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    background = int(np.percentile(gray, 90))

    # Small rotation, horizontal shear (slant) and vertical squeeze.
    angle = rng.uniform(-1.5, 1.5)
    shear = rng.uniform(-0.15, 0.15)
    scale_y = rng.uniform(0.9, 1.08)
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    matrix = np.vstack([matrix, [0, 0, 1]]) @ np.array(
        [[1, shear, -shear * height / 2], [0, scale_y, (1 - scale_y) * height / 2], [0, 0, 1]])
    gray = cv2.warpAffine(gray, matrix[:2], (width, height), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=background)

    # Ink thickness. Ink is dark, so erosion thickens strokes and dilation thins them.
    stroke = rng.choice(["thicker", "thinner", "same", "same"])
    kernel = np.ones((2, 2), np.uint8)
    if stroke == "thicker":
        gray = cv2.erode(gray, kernel)
    elif stroke == "thinner":
        gray = cv2.dilate(gray, kernel)

    if rng.random() < 0.5:
        gray = cv2.GaussianBlur(gray, (3, 3), rng.uniform(0.3, 1.0))

    # Faded or darker ink and paper.
    contrast = rng.uniform(0.75, 1.2)
    brightness = rng.uniform(-20, 20)
    gray = np.clip((gray.astype(np.float32) - 128) * contrast + 128 + brightness, 0, 255)
    if rng.random() < 0.5:
        gray += np.random.default_rng(rng.getrandbits(32)).normal(0, rng.uniform(2, 7), gray.shape)
    gray = np.clip(gray, 0, 255).astype(np.uint8)

    if rng.random() < 0.3:
        quality = rng.randint(45, 85)
        _, encoded = cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, quality])
        gray = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def build_synthetic(output, copies=2, seed=42):
    """Write training images and a data.json manifest. Returns its records."""
    output.mkdir(parents=True, exist_ok=False)
    rng = random.Random(seed)
    records = []

    def save(name, image, text, kind, **source):
        if not cv2.imwrite(str(output / name), image):
            raise OSError(name)
        records.append(dict(path=name, trans=text, kind=kind, **source))

    by_register = usable_rows()
    originals = []
    for rows in by_register.values():
        for row in rows:
            originals.append((f"table{row['index']}.png", row["image"],
                              f"{row['name']} {row['date']}"))
    # Validation rows and rows without a verified cut are still training rows in the
    # source split. Include the latter as originals, never the former.
    split = json.loads((DATASET / "data.json").read_text())["data"]
    held_out = {f"table{i}.png" for i in LABELS["validation_ids"]}
    known = {name for name, _, _ in originals}
    for row in split:
        if row["path"] not in held_out and row["path"] not in known:
            originals.append((row["path"], cv2.imread(str(DATASET / row["path"])), row["trans"]))
    for name, image, text in originals:
        save(name, image, text, "original", source=name)

    for name, image, text, source in recombine(by_register):
        save(name, image, text, "recombined", **source)

    crops = output / "_crops"
    for crop in build_fields(crops):
        image = cv2.imread(str(crops / crop["path"]))
        save(crop["path"], image, crop["trans"], "field", source=crop["source"], field=crop["field"])
    for file in crops.iterdir():
        file.unlink()
    crops.rmdir()

    base = list(records)
    for record in base:
        image = cv2.imread(str(output / record["path"]))
        stem = Path(record["path"]).stem
        for copy in range(copies):
            save(f"{stem}_aug{copy}.png", augment(image, rng), record["trans"], "augmented",
                 source=record["path"])

    (output / "data.json").write_text(json.dumps({"data": records}, indent=2, ensure_ascii=False))
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--copies", type=int, default=2, help="Augmented copies per image")
    args = parser.parse_args()
    records = build_synthetic(args.output, args.copies)
    kinds = {}
    for record in records:
        kinds[record["kind"]] = kinds.get(record["kind"], 0) + 1
    print(f"Saved {len(records)} training images to {args.output}: {kinds}")
