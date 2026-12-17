"""Read explicitly corrected row transcriptions for the next training pass."""
import csv
from pathlib import Path


def reviewed_rows(csv_path):
    records = []
    seen = set()
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"row", "corrected_text"}.issubset(reader.fieldnames or []):
            raise ValueError("Expected row and corrected_text columns")
        for record in reader:
            correction = (record["corrected_text"] or "").strip()
            if not correction:
                continue
            number = int(record["row"])
            if number < 1 or number in seen:
                raise ValueError(f"Invalid or duplicate row {number}")
            seen.add(number)
            name = f"row_{number}.png"
            if not (Path(csv_path).parent / name).is_file():
                raise FileNotFoundError(name)
            records.append({"path": name, "trans": correction})
    if not records:
        raise ValueError("No reviewed transcriptions found in corrected_text")
    return records
