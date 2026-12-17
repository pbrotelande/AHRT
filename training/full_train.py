"""Train TrOCR on the expanded dataset (training/synthetic.py) with a GPU.

Starts from the French base checkpoint, scores generated text on the 10 held-out rows
after every epoch, and keeps the checkpoint with the lowest CER. The 14 dated rows
of example_imgs/image.png are a second, untouched check.

The decoder always trains. With --encoder-lr 0 the image encoder stays frozen and its
features are computed once. A positive value fine-tunes the encoder as well.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from transformers.modeling_outputs import BaseModelOutput

from training.benchmark import date_report, page_rows
from training.refine import save_rows, score, split_rows

BASE = "agomberto/trocr-large-handwritten-fr"
DATASET = Path(__file__).resolve().parents[1] / "dataset_etat_civil"


def load_images(folder, rows):
    images = []
    for row in rows:
        with Image.open(folder / row["path"]) as source:
            images.append(source.convert("RGB"))
    return images


def pixels(processor, folder, rows, device):
    return processor(images=load_images(folder, rows), return_tensors="pt").pixel_values.to(device)


@torch.no_grad()
def encode_all(model, processor, folder, rows, batch, dtype):
    features = []
    for start in range(0, len(rows), batch):
        with torch.autocast("cuda", dtype=dtype):
            out = model.encoder(pixels(processor, folder, rows[start:start + batch], model.device))
        features.append(out.last_hidden_state.half().cpu())
        if start % (batch * 50) == 0:
            print(f"  encoded {start + batch}/{len(rows)}", flush=True)
    return torch.cat(features)


@torch.inference_mode()
def predict(model, processor, folder, rows, dtype):
    model.eval()
    results = []
    for start in range(0, len(rows), 4):
        batch = rows[start:start + 4]
        with torch.autocast("cuda", dtype=dtype):
            ids = model.generate(pixels(processor, folder, batch, model.device), use_cache=True)
        text = processor.tokenizer.batch_decode(ids, skip_special_tokens=True,
                                                clean_up_tokenization_spaces=False)
        results += [dict(path=r["path"], reference=r["trans"], prediction=t)
                    for r, t in zip(batch, text)]
    return results


def aligned_loss(logits, labels):
    # VisionEncoderDecoderModel already shifted the decoder inputs. Score each position
    # against its own label. The default loss would shift a second time.
    return torch.nn.functional.cross_entropy(logits.float().transpose(1, 2), labels)


def train(data_dir, output, epochs, patience, decoder_lr, encoder_lr, batch, seed, limit=None):
    if not torch.cuda.is_available():
        raise RuntimeError("full_train.py needs a CUDA GPU. Use training/refine.py on CPU.")
    output.mkdir(parents=True, exist_ok=False)
    random.seed(seed)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    device = "cuda"
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler(enabled=dtype == torch.float16)
    print(f"{torch.cuda.get_device_name(0)} · {dtype} · encoder lr {encoder_lr} · "
          f"decoder lr {decoder_lr}", flush=True)

    processor = TrOCRProcessor.from_pretrained(BASE)
    model = VisionEncoderDecoderModel.from_pretrained(BASE).to(device)
    tokenizer = processor.tokenizer
    frozen = encoder_lr == 0
    model.encoder.requires_grad_(not frozen)
    groups = [dict(params=[p for p in model.decoder.parameters() if p.requires_grad], lr=decoder_lr)]
    if not frozen:
        model.encoder.gradient_checkpointing_enable()
        groups.append(dict(params=list(model.encoder.parameters()), lr=encoder_lr))
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01)

    examples = json.loads((data_dir / "data.json").read_text())["data"]
    if limit:
        examples = random.Random(seed).sample(examples, limit)
    _, validation = split_rows()
    held_out = {row["path"] for row in validation}
    leaked = [r["path"] for r in examples if r["path"] in held_out or r.get("source") in held_out]
    if leaked:
        raise ValueError(f"Validation rows in the training data: {leaked[:5]}")
    print(f"{len(examples)} training images · {len(validation)} validation rows", flush=True)

    cache = None
    if frozen:
        print("Encoding training images once", flush=True)
        cache = encode_all(model, processor, data_dir, examples, 32, dtype)

    steps_per_epoch = math.ceil(len(examples) / batch)
    total = steps_per_epoch * epochs
    warmup = max(1, total // 20)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min((step + 1) / warmup, max(0.0, (total - step) / (total - warmup))))

    with TemporaryDirectory() as temp:
        page_folder = Path(temp)
        page = page_rows(page_folder)

        def evaluate(epoch):
            rows = predict(model, processor, DATASET, validation, dtype)
            page_results = predict(model, processor, page_folder, page, dtype)
            save_rows(output / f"validation_epoch{epoch}.csv", rows)
            save_rows(output / f"page_epoch{epoch}.csv", page_results)
            metrics = dict(epoch=epoch, **score(rows),
                           page=date_report(page_results))
            print(json.dumps(metrics), flush=True)
            return metrics

        history = [evaluate(0)]
        best_cer, best_epoch = history[0]["cer"], 0
        for epoch in range(1, epochs + 1):
            start = time.time()
            model.train()
            if frozen:
                model.encoder.eval()
            order = list(range(len(examples)))
            rng.shuffle(order)
            running = 0.0
            for step in range(steps_per_epoch):
                idx = order[step * batch:(step + 1) * batch]
                rows = [examples[i] for i in idx]
                targets = tokenizer([r["trans"] for r in rows], padding=True, return_tensors="pt")
                labels = targets.input_ids.masked_fill(targets.attention_mask == 0, -100).to(device)
                decoder_ids = model.prepare_decoder_input_ids_from_labels(labels)
                with torch.autocast("cuda", dtype=dtype):
                    if frozen:
                        hidden = cache[idx].to(device, non_blocking=True)
                        outputs = model(encoder_outputs=BaseModelOutput(last_hidden_state=hidden),
                                        decoder_input_ids=decoder_ids, use_cache=False)
                    else:
                        outputs = model(pixel_values=pixels(processor, data_dir, rows, device),
                                        decoder_input_ids=decoder_ids, use_cache=False)
                    loss = aligned_loss(outputs.logits, labels)
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for g in groups for p in g["params"]], 1.0, error_if_nonfinite=False)
                scaler.step(optimizer)
                scaler.update()
                schedule.step()
                running += loss.item()
                if (step + 1) % 100 == 0:
                    print(f"  epoch {epoch} step {step + 1}/{steps_per_epoch} "
                          f"loss {running / (step + 1):.3f}", flush=True)
            metrics = evaluate(epoch)
            metrics["train_loss"] = running / steps_per_epoch
            metrics["minutes"] = round((time.time() - start) / 60, 1)
            history.append(metrics)
            if metrics["cer"] < best_cer:
                best_cer, best_epoch = metrics["cer"], epoch
                model.save_pretrained(output / "model")
                processor.save_pretrained(output / "model")
            elif epoch - best_epoch >= patience:
                print(f"No lower CER for {patience} epochs. Stopping.", flush=True)
                break

    report = dict(base=BASE, best_epoch=best_epoch, encoder_lr=encoder_lr, decoder_lr=decoder_lr,
                  batch=batch, training_images=len(examples), history=history)
    (output / "validation.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--decoder-lr", type=float, default=1e-5)
    parser.add_argument("--encoder-lr", type=float, default=0.0)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, help="Smoke test on this many training images")
    args = parser.parse_args()
    train(args.data_dir, args.output, args.epochs, args.patience, args.decoder_lr,
          args.encoder_lr, args.batch, args.seed, args.limit)
