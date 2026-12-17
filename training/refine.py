"""Fine-tune the decoder on mixed rows and fields, keeping the base model intact."""
import argparse
import csv
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import jiwer
import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from transformers.modeling_outputs import BaseModelOutput

from date_review import date_fields, normalize_text
from training.fields import LABELS, ROOT, build_fields
from training.reviewed import reviewed_rows


def split_rows():
    rows = json.loads((ROOT / "dataset_etat_civil/data.json").read_text())["data"]
    by_name = {row["path"]: row for row in rows}
    validation = [by_name[f"table{i}.png"] for i in LABELS["validation_ids"]]
    return [row for row in rows if row not in validation], validation


@torch.no_grad()
def encode(model, processor, folder, rows):
    # The encoder is frozen. Cache once for all epochs, storing features on CPU.
    result = []
    for i in range(0, len(rows), 3):
        batch = rows[i:i + 3]
        images = []
        for row in batch:
            with Image.open(folder / row["path"]) as source:
                images.append(source.convert("RGB"))
        pixels = processor(images=images, return_tensors="pt").pixel_values
        features = model.encoder(pixels.to(model.device)).last_hidden_state
        result.extend(zip(batch, features.cpu().half()))
    return result


def features(batch, device):
    return BaseModelOutput(last_hidden_state=torch.stack([x for _, x in batch]).to(device, torch.float32))


def train_epoch(model, tokenizer, optimizer, examples, rng):
    model.decoder.train()
    rng.shuffle(examples)
    for start in range(0, len(examples), 4):
        batch = examples[start:start + 4]
        targets = tokenizer([r["trans"] for r, _ in batch], padding=True, return_tensors="pt")
        labels = targets.input_ids.masked_fill(targets.attention_mask == 0, -100).to(model.device)
        decoder_ids = model.prepare_decoder_input_ids_from_labels(labels)
        optimizer.zero_grad(set_to_none=True)
        logits = model(encoder_outputs=features(batch, model.device),
                       decoder_input_ids=decoder_ids, use_cache=False).logits
        # Decoder inputs are already shifted. Align logits with the unshifted labels.
        loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.decoder.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()


@torch.inference_mode()
def predict(model, tokenizer, examples):
    model.eval()
    results = []
    for start in range(0, len(examples), 2):
        batch = examples[start:start + 2]
        ids = model.generate(encoder_outputs=features(batch, model.device), use_cache=True)
        text = tokenizer.batch_decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        for (row, _), prediction in zip(batch, text):
            results.append(dict(path=row["path"], reference=row["trans"], prediction=prediction))
    return results


def score(rows):
    refs = [normalize_text(r["reference"]) for r in rows]
    texts = [normalize_text(r["prediction"]) for r in rows]
    exact = sum(r == t for r, t in zip(refs, texts))
    fields = [(date_fields(r), date_fields(t)) for r, t in zip(refs, texts) if date_fields(r)]
    return dict(cer=jiwer.cer(refs, texts), wer=jiwer.wer(refs, texts), exact_rows=exact,
                dated_rows=len(fields), date_present=sum(len(a) == len(b) for a, b in fields),
                date_exact=sum(a == b for a, b in fields))


def save_rows(file, rows):
    with file.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["path", "reference", "prediction"])
        writer.writeheader()
        writer.writerows(rows)


def refine(base, output, epochs, reviews=(), strategy="upper"):
    if epochs < 1:
        raise ValueError("At least one epoch is required")
    if len({p.resolve() for p in reviews}) != len(reviews):
        raise ValueError("Duplicate review file")
    corrections = [(p.parent, reviewed_rows(p)) for p in reviews]
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(42)
    rng = random.Random(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = VisionEncoderDecoderModel.from_pretrained(base).to(device).eval()
    processor = TrOCRProcessor.from_pretrained(base)
    model.requires_grad_(False)
    layers = model.decoder.model.decoder.layers
    if strategy == "upper":
        for layer in layers[-6:]:
            layer.requires_grad_(True)
    else:
        for layer in layers:
            layer.encoder_attn.q_proj.requires_grad_(True)
            layer.encoder_attn.out_proj.requires_grad_(True)
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    optimizer = torch.optim.AdamW(params.values(), lr=1e-5)
    train, valid = split_rows()
    print(f"Scoring {len(valid)} held-out rows on {device}", flush=True)
    validation = encode(model, processor, ROOT / "dataset_etat_civil", valid)
    records = []
    best = float("inf")
    for epoch in range(epochs + 1):
        if epoch == 1:
            with TemporaryDirectory() as temp:
                crops = build_fields(Path(temp))
                print(f"Encoding {len(train)} rows and {len(crops)} crops", flush=True)
                examples = encode(model, processor, ROOT / "dataset_etat_civil", train)
                examples += encode(model, processor, Path(temp), crops)
                for folder, rows in corrections:
                    examples += encode(model, processor, folder, rows)
        if epoch:
            train_epoch(model, processor.tokenizer, optimizer, examples, rng)
        rows = predict(model, processor.tokenizer, validation)
        metrics = dict(epoch=epoch, **score(rows))
        print(metrics, flush=True)
        records.append(metrics)
        save_rows(output / f"epoch{epoch}.csv", rows)
        if metrics["cer"] >= best:
            if epoch - best_epoch >= 2:
                break
            continue
        best = metrics["cer"]
        best_epoch = epoch
        torch.save({k: p.detach().cpu() for k, p in params.items()}, output / "attention.pt")

    report = dict(strategy=strategy, best_epoch=best_epoch, history=records, training_rows=len(train),
                  training_fields=len(crops), reviewed_rows=sum(len(rows) for _, rows in corrections))
    (output / "validation.json").write_text(json.dumps(report, indent=2))
    if best_epoch:
        weights = torch.load(output / "attention.pt", map_location=device, weights_only=True)
        with torch.no_grad():
            for k, p in params.items():
                p.copy_(weights[k])
        model.save_pretrained(output / "model")
        processor.save_pretrained(output / "model")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--strategy", choices=["upper", "attention"], default="upper")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--reviewed", action="append", type=Path, default=[],
                        help="CSV of verified corrections from a separate training page")
    args = parser.parse_args()
    refine(args.base, args.output, args.epochs, args.reviewed, args.strategy)
