"""
crnn.py
CRNN handwriting recognizer: a CNN that keeps the width, a bidirectional LSTM
that reads the word slice by slice, and an output layer giving a score for
every character (plus the CTC blank) at every slice.
"""

import torch
from torch import nn

# Pooling for each Conv block, as (height, width).
# The first two blocks halve both; the last two halve only the height.
POOL_SIZES = [(2, 2), (2, 2), (2, 1), (2, 1)]


def conv_block(in_channels, out_channels, pool_size):
    """Conv -> BatchNorm -> ReLU -> MaxPool, with an adjustable pooling shape."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=pool_size),
    )


def width_reduction():
    """How many times the CNN shrinks the width (2 x 2 x 1 x 1 = 4)."""
    reduction = 1
    for _, pool_width in POOL_SIZES:
        reduction *= pool_width
    return reduction


class CRNN(nn.Module):
    """CNN feature extractor + bidirectional LSTM + per-slice character scores."""

    def __init__(self, num_classes, image_height=64, cnn_channels=(64, 128, 256, 256),
                 rnn_hidden=256, rnn_layers=2, dropout=0.25):
        super().__init__()

        # Part 1: the CNN, which keeps the width after the first two blocks
        blocks = []
        in_channels = 1
        for out_channels, pool_size in zip(cnn_channels, POOL_SIZES):
            blocks.append(conv_block(in_channels, out_channels, pool_size))
            in_channels = out_channels
        self.cnn = nn.Sequential(*blocks)

        # Work out how many numbers describe each slice after the CNN
        height_after_cnn = image_height
        for pool_height, _ in POOL_SIZES:
            height_after_cnn //= pool_height             # 64 -> 32 -> 16 -> 8 -> 4
        slice_features = cnn_channels[-1] * height_after_cnn   # 256 x 4 = 1,024

        # Part 2: compress each slice, then read the sequence with the LSTM
        self.to_sequence = nn.Linear(slice_features, rnn_hidden)
        self.rnn = nn.LSTM(
            input_size=rnn_hidden,
            hidden_size=rnn_hidden,
            num_layers=rnn_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if rnn_layers > 1 else 0.0,
        )

        # Part 3: a score for every character (plus blank) at every slice
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(2 * rnn_hidden, num_classes)

    def forward(self, x):
        features = self.cnn(x)                           # (batch, channels, height, slices)
        batch, channels, height, slices = features.shape

        features = features.permute(0, 3, 1, 2)          # (batch, slices, channels, height)
        features = features.reshape(batch, slices, channels * height)   # (batch, slices, 1024)

        sequence = self.to_sequence(features)            # (batch, slices, 256)
        sequence, _ = self.rnn(sequence)                 # (batch, slices, 512)

        scores = self.output(self.dropout(sequence))     # (batch, slices, num_classes)
        log_probs = scores.log_softmax(dim=2)
        return log_probs.permute(1, 0, 2)                # (slices, batch, num_classes) for CTC


def build_crnn(config, charset):
    """Create a CRNN using the config's settings, with one output per charset symbol."""
    rec_cfg = config["recognizer"]
    assert width_reduction() == rec_cfg["width_reduction"], (
        f"The model shrinks the width by {width_reduction()}, but the config says "
        f"{rec_cfg['width_reduction']}. Make them match."
    )
    return CRNN(
        num_classes=len(charset),
        image_height=config["preprocess"]["height"],
        cnn_channels=rec_cfg["cnn_channels"],
        rnn_hidden=rec_cfg["rnn_hidden"],
        rnn_layers=rec_cfg["rnn_layers"],
        dropout=rec_cfg["dropout"],
    )


def count_parameters(model):
    """Count how many numbers (weights) the model can learn."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # This test only runs when the file is run directly, not when it is imported.
    from src.charset import Charset
    from src.recognition_data import get_recognition_dataloaders
    from src.utils import load_config

    config = load_config()
    charset = Charset.load(config["recognizer"]["charset_path"])
    model = build_crnn(config, charset)
    model.eval()

    print(f"Output symbols (characters + blank): {len(charset)}")
    print(f"Trainable parameters: {count_parameters(model):,}")

    # Pass one real validation batch through the model
    _, val_loader, _ = get_recognition_dataloaders(config, charset)
    images, targets, target_lengths, widths, texts = next(iter(val_loader))

    with torch.no_grad():
        cnn_output = model.cnn(images)
        log_probs = model(images)

    input_lengths = widths // width_reduction()

    print(f"\nInput images:      {tuple(images.shape)}")
    print(f"After the CNN:     {tuple(cnn_output.shape)}")
    print(f"Model output:      {tuple(log_probs.shape)}   (slices, batch, symbols)")
    print(f"\nFirst 5 real widths:   {widths[:5].tolist()}")
    print(f"First 5 real slices:   {input_lengths[:5].tolist()}")
    print(f"First 5 label lengths: {target_lengths[:5].tolist()}")

    # The probabilities at every slice should add up to 1
    sums = log_probs.exp().sum(dim=2)
    print(f"\nProbabilities per slice add up to: {sums.min().item():.4f} to {sums.max().item():.4f}")