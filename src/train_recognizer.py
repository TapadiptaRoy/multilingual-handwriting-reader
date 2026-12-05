"""
train_recognizer.py
Trains the CRNN handwriting recognizer with CTC loss, measuring CER and WER on
the validation set after every epoch, and saving the model with the lowest CER.
"""

import time
from datetime import datetime
from pathlib import Path

import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from src.charset import BLANK_INDEX, Charset
from src.ctc_utils import error_rates, greedy_decode
from src.models.crnn import build_crnn
from src.recognition_data import get_recognition_dataloaders
from src.utils import get_device, load_config, set_seed


def real_slices(widths, reduction, max_slices):
    """Number of slices each word really has (padding excluded)."""
    return torch.clamp(widths // reduction, max=max_slices)


def train_one_epoch(model, loader, ctc_loss, optimizer, device, grad_clip, reduction, print_every=300):
    """Train on every batch once. Return the average CTC loss."""
    model.train()
    total_loss, total_words = 0.0, 0
    start = time.time()

    for batch_number, (images, targets, target_lengths, widths, _) in enumerate(loader, start=1):
        images, targets = images.to(device), targets.to(device)

        log_probs = model(images)                                          # 1. Predict
        input_lengths = real_slices(widths, reduction, log_probs.size(0))
        loss = ctc_loss(log_probs, targets, input_lengths, target_lengths)  # 2. Measure
        optimizer.zero_grad()                                              # 3. Clear
        loss.backward()                                                    # 4. Gradients
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)            # 5. Clip
        optimizer.step()                                                   # 6. Update

        total_loss += loss.item() * len(widths)
        total_words += len(widths)

        if print_every and batch_number % print_every == 0:
            seconds = time.time() - start
            print(f"    batch {batch_number:>5,}/{len(loader):,} | "
                  f"loss {total_loss / total_words:.4f} | {seconds:.0f}s")

    return total_loss / total_words


def evaluate(model, loader, ctc_loss, device, charset, reduction):
    """Read every word without learning. Return loss, CER, WER, predictions, and references."""
    model.eval()
    total_loss, total_words = 0.0, 0
    predictions, references = [], []

    with torch.no_grad():
        for images, targets, target_lengths, widths, texts in loader:
            log_probs = model(images.to(device))
            input_lengths = real_slices(widths, reduction, log_probs.size(0))
            loss = ctc_loss(log_probs, targets.to(device), input_lengths, target_lengths)

            total_loss += loss.item() * len(texts)
            total_words += len(texts)
            predictions.extend(greedy_decode(log_probs, input_lengths, charset))
            references.extend(texts)

    cer, wer = error_rates(predictions, references)
    return total_loss / total_words, cer, wer, predictions, references


def main():
    config = load_config()
    rec_cfg = config["recognizer"]

    set_seed(config["seed"])
    device = get_device()
    print(f"Using device: {device}")
    print(f"Language: {rec_cfg['language']}")

    # Character set, data, model, loss, optimizer, and learning rate schedule
    charset = Charset.load(rec_cfg["charset_path"])
    train_loader, val_loader, _ = get_recognition_dataloaders(config, charset)
    model = build_crnn(config, charset).to(device)
    ctc_loss = nn.CTCLoss(blank=BLANK_INDEX, zero_infinity=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=rec_cfg["learning_rate"])
    epochs = rec_cfg["epochs"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    reduction = rec_cfg["width_reduction"]

    run_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    writer = SummaryWriter(log_dir=Path(rec_cfg["log_dir"]) / run_name)

    checkpoint_path = Path(rec_cfg["checkpoint_path"])
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_cer = float("inf")

    for epoch in range(1, epochs + 1):
        start = time.time()
        learning_rate = optimizer.param_groups[0]["lr"]
        print(f"\nEpoch {epoch}/{epochs} (learning rate {learning_rate:.6f})")

        train_loss = train_one_epoch(
            model, train_loader, ctc_loss, optimizer, device, rec_cfg["grad_clip"], reduction
        )
        val_loss, val_cer, val_wer, predictions, references = evaluate(
            model, val_loader, ctc_loss, device, charset, reduction
        )
        scheduler.step()

        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/val", val_loss, epoch)
        writer.add_scalar("error_rate/val_cer", val_cer, epoch)
        writer.add_scalar("error_rate/val_wer", val_wer, epoch)
        writer.add_scalar("learning_rate", learning_rate, epoch)

        minutes = (time.time() - start) / 60
        message = (
            f"  train loss {train_loss:.4f} | val loss {val_loss:.4f} | "
            f"val CER {val_cer:.2%} | val WER {val_wer:.2%} | {minutes:.1f} min"
        )

        if val_cer < best_cer:
            best_cer = val_cer
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "characters": charset.characters,
                    "language": rec_cfg["language"],
                    "model_settings": {
                        "image_height": config["preprocess"]["height"],
                        "cnn_channels": rec_cfg["cnn_channels"],
                        "rnn_hidden": rec_cfg["rnn_hidden"],
                        "rnn_layers": rec_cfg["rnn_layers"],
                        "dropout": rec_cfg["dropout"],
                    },
                    "epoch": epoch,
                    "val_cer": val_cer,
                    "val_wer": val_wer,
                },
                checkpoint_path,
            )
            message += " | saved best model"
        print(message)

        # A few example readings, always the same words, so progress is easy to follow
        n = rec_cfg["examples_shown"]
        print("  Examples (correct -> model's reading):")
        for i in range(n):
            index = i * len(references) // n
            reading = predictions[index] or "(nothing)"
            mark = "✓" if predictions[index] == references[index] else "✗"
            print(f"    {mark} {references[index]} -> {reading}")

    writer.close()
    print(f"\nTraining complete. Best validation CER: {best_cer:.2%}")
    print(f"Best model saved to: {checkpoint_path}")


if __name__ == "__main__":
    main()