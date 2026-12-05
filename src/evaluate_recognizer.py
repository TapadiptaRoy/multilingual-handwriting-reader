"""
evaluate_recognizer.py
Tests the trained recognizer on the test set: overall CER and WER, seen vs
unseen words, results by word length, the most common character mistakes,
and example mistakes saved for viewing.
"""

import math
import random
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from PIL import Image
from torch import nn

from src.charset import BLANK_INDEX, Charset
from src.ctc_utils import edit_distance
from src.models.crnn import CRNN
from src.recognition_data import get_recognition_dataloaders
from src.train_recognizer import evaluate
from src.utils import get_device, load_config, set_seed

N_EXAMPLES = 20       # example mistakes shown
TOP_MISTAKES = 15     # character mistakes listed


def load_recognizer(config, device):
    """Rebuild the character set and the CRNN from the checkpoint, and load its weights."""
    rec_cfg = config["recognizer"]
    checkpoint = torch.load(rec_cfg["checkpoint_path"], map_location=device, weights_only=True)

    assert checkpoint["language"] == rec_cfg["language"], (
        f"The checkpoint is a {checkpoint['language']} model, but the config's language is "
        f"{rec_cfg['language']}. Change the config or use the matching checkpoint."
    )

    charset = Charset(checkpoint["characters"])
    settings = checkpoint["model_settings"]
    model = CRNN(
        num_classes=len(charset),
        image_height=settings["image_height"],
        cnn_channels=settings["cnn_channels"],
        rnn_hidden=settings["rnn_hidden"],
        rnn_layers=settings["rnn_layers"],
        dropout=settings["dropout"],
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()

    print(f"Loaded {checkpoint['language']} model from epoch {checkpoint['epoch']} "
          f"(validation CER {checkpoint['val_cer']:.2%}, WER {checkpoint['val_wer']:.2%})")
    return model, charset


def summarize(results, by):
    """CER and WER for each group of words."""
    grouped = results.groupby(by, observed=True)
    table = pd.DataFrame({
        "words": grouped.size(),
        "CER %": 100 * grouped["edits"].sum() / grouped["length"].sum(),
        "WER %": 100 * (1 - grouped["correct"].mean()),
    })
    return table.round(2)


def character_mistakes(results):
    """Line up every wrong reading with its correct word, and count the mistakes."""
    confusions, missed, added = Counter(), Counter(), Counter()
    wrong = results[~results["correct"]]

    for correct, reading in zip(wrong["label"], wrong["prediction"]):
        operations = SequenceMatcher(None, correct, reading).get_opcodes()
        for operation, i1, i2, j1, j2 in operations:
            part_correct = correct[i1:i2]
            part_read = reading[j1:j2]
            if operation == "replace":
                if len(part_correct) == len(part_read):
                    for a, b in zip(part_correct, part_read):
                        confusions[(a, b)] += 1
                else:
                    confusions[(part_correct, part_read)] += 1
            elif operation == "delete":
                missed.update(part_correct)
            elif operation == "insert":
                added.update(part_read)

    return confusions, missed, added


def names(text):
    """Short Unicode names, e.g. 'LETTER SHA + VOWEL SIGN AA'."""
    return " + ".join(unicodedata.name(c, "UNKNOWN").replace("BENGALI ", "") for c in text)


def save_mistakes_plot(examples, path):
    """Draw the example mistakes, numbered to match the printed list."""
    columns = 4
    rows = math.ceil(len(examples) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(16, 1.6 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")

    image_paths = examples["processed_path"]
    for number, (ax, image_path) in enumerate(zip(axes.flat, image_paths), start=1):
        with Image.open(image_path) as img:
            ax.imshow(img, cmap="gray")
        ax.set_title(str(number))

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    config = load_config()
    rec_cfg = config["recognizer"]
    language = rec_cfg["language"]
    set_seed(config["seed"])
    device = get_device()
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)

    model, charset = load_recognizer(config, device)
    _, _, test_loader = get_recognition_dataloaders(config, charset)

    # Read every test word
    ctc_loss = nn.CTCLoss(blank=BLANK_INDEX, zero_infinity=True)
    test_loss, _, _, predictions, references = evaluate(
        model, test_loader, ctc_loss, device, charset, rec_cfg["width_reduction"]
    )

    # One row per test word, in the order the DataLoader served them
    results = test_loader.dataset.rows.copy()
    assert list(results["label"]) == references, (
        "Predictions are not in the same order as the test rows."
    )
    results["prediction"] = predictions
    results["correct"] = results["prediction"] == results["label"]
    results["length"] = results["label"].str.len()
    results["edits"] = [edit_distance(p, r) for p, r in zip(predictions, references)]

    # 1. Overall
    cer = results["edits"].sum() / results["length"].sum()
    wer = 1 - results["correct"].mean()
    print(f"\nTEST RESULTS ({language}, {len(results):,} words)")
    print(f"  CER: {cer:.2%}")
    print(f"  WER: {wer:.2%}")
    print(f"  CTC loss: {test_loss:.4f}")

    # 2. Seen vs unseen words
    manifest = pd.read_csv(
        config["preprocess"]["processed_manifest_path"],
        encoding="utf-8",
        keep_default_na=False,
    )
    is_train = (manifest["language"] == language) & (manifest["split"] == "train")
    train_words = set(manifest.loc[is_train, "label"])
    results["seen"] = results["label"].isin(train_words).map({True: "seen", False: "unseen"})
    print("\nSEEN vs UNSEEN WORDS")
    print(summarize(results, "seen"))

    # 3. By word length (in code points)
    results["length_group"] = pd.cut(
        results["length"],
        bins=[0, 3, 6, 9, 12, float("inf")],
        labels=["1-3", "4-6", "7-9", "10-12", "13+"],
    )
    print("\nBY WORD LENGTH (code points)")
    print(summarize(results, "length_group"))

    # 4. Character mistakes
    confusions, missed, added = character_mistakes(results)

    print("\nMOST COMMON CONFUSIONS (correct -> read as)")
    for (a, b), count in confusions.most_common(TOP_MISTAKES):
        print(f"  {count:>5}  {a} -> {b}    ({names(a)} -> {names(b)})")

    print("\nMOST OFTEN MISSED (in the word, but not read)")
    for char, count in missed.most_common(TOP_MISTAKES):
        print(f"  {count:>5}  {char}    ({names(char)})")

    print("\nMOST OFTEN ADDED (read, but not in the word)")
    for char, count in added.most_common(TOP_MISTAKES):
        print(f"  {count:>5}  {char}    ({names(char)})")

    # 5. Example mistakes
    wrong = results[~results["correct"]]
    rng = random.Random(config["seed"])
    sample_index = rng.sample(list(wrong.index), min(N_EXAMPLES, len(wrong)))
    examples = wrong.loc[sample_index]

    print("\nEXAMPLE MISTAKES (numbers match the image grid)")
    for number, (_, row) in enumerate(examples.iterrows(), start=1):
        reading = row["prediction"] or "(nothing)"
        print(f"  {number:>2}. {row['label']} -> {reading}   "
              f"[{row['seen']}, {row['edits']} edit(s)]")
    save_mistakes_plot(examples, out_dir / "recognizer_mistakes.png")

    # 6. Save every result
    csv_path = out_dir / f"recognizer_{language}_test_results.csv"
    columns = ["label", "prediction", "correct", "edits", "length", "seen", "processed_path"]
    results[columns].to_csv(csv_path, index=False, encoding="utf-8-sig")

    print(f"\nSaved: {out_dir / 'recognizer_mistakes.png'}")
    print(f"Saved: {csv_path}")


if __name__ == "__main__":
    main()