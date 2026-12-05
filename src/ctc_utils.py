"""
ctc_utils.py
Tools for reading the recognizer's output: greedy CTC decoding, edit distance,
and the character and word error rates (CER and WER).
"""

from src.charset import BLANK_INDEX


def greedy_decode(log_probs, input_lengths, charset):
    """Turn the model's output (slices, batch, symbols) into a list of words."""
    best = log_probs.argmax(dim=2).transpose(0, 1).cpu()   # (batch, slices)

    words = []
    for sequence, length in zip(best.tolist(), input_lengths.tolist()):
        kept = []
        previous = None
        for symbol in sequence[:length]:            # only the word's real slices
            if symbol != previous and symbol != BLANK_INDEX:
                kept.append(symbol)                 # merge repeats, remove blanks
            previous = symbol
        words.append(charset.decode(kept))
    return words


def edit_distance(a, b):
    """Smallest number of insertions, deletions, and substitutions turning a into b."""
    previous_row = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        current_row = [i]
        for j, char_b in enumerate(b, start=1):
            insert = current_row[j - 1] + 1
            delete = previous_row[j] + 1
            substitute = previous_row[j - 1] + (char_a != char_b)
            current_row.append(min(insert, delete, substitute))
        previous_row = current_row
    return previous_row[-1]


def error_rates(predictions, references):
    """Return (CER, WER) for lists of predicted and correct words."""
    total_edits = sum(edit_distance(p, r) for p, r in zip(predictions, references))
    total_chars = sum(len(r) for r in references)
    wrong_words = sum(p != r for p, r in zip(predictions, references))
    return total_edits / max(1, total_chars), wrong_words / max(1, len(references))


if __name__ == "__main__":
    # This test only runs when the file is run directly, not when it is imported.
    import torch
    import torch.nn.functional as F

    from src.charset import Charset

    def check(name, result, expected):
        status = "OK" if result == expected else "FAIL"
        print(f"  [{status}] {name}: got {result!r}, expected {expected!r}")

    # A tiny character set: 0 = blank, 1 = ম, 2 = ন
    charset = Charset(["ম", "ন"])

    def fake_output(symbols):
        """Make a model-like output where each slice clearly 'chooses' one symbol."""
        one_hot = F.one_hot(torch.tensor(symbols), num_classes=len(charset)).float()
        return one_hot.unsqueeze(1)                 # (slices, batch of 1, symbols)

    print("Greedy decoding:")
    cases = [
        ("merge repeats, remove blanks", [0, 0, 1, 1, 0, 0, 2, 2, 0, 0], 10, "মন"),
        ("same letter twice, blank between", [1, 0, 1], 3, "মম"),
        ("same letter, no blank between", [1, 1, 1], 3, "ম"),
        ("padded slices are ignored", [1, 2, 2, 1, 1], 3, "মন"),
        ("only blanks", [0, 0, 0], 3, ""),
    ]
    for name, symbols, length, expected in cases:
        result = greedy_decode(fake_output(symbols), torch.tensor([length]), charset)[0]
        check(name, result, expected)

    # ভিসায় written with explicit code points: ভ ি স া য ়  (the nukta is separate)
    visay = "\u09ad\u09bf\u09b8\u09be\u09af\u09bc"
    visay_no_nukta = visay[:-1]

    print("\nEdit distance:")
    check("identical words", edit_distance("abc", "abc"), 0)
    check("kitten -> sitting", edit_distance("kitten", "sitting"), 3)
    check("empty -> abc", edit_distance("", "abc"), 3)
    check("ভিসায় without its nukta", edit_distance(visay_no_nukta, visay), 1)

    print("\nError rates:")
    cer, wer = error_rates(["মন", visay_no_nukta], ["মন", visay])
    check("CER (1 error in 8 characters)", round(cer, 4), round(1 / 8, 4))
    check("WER (1 of 2 words wrong)", wer, 0.5)