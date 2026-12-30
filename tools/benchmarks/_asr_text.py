"""Text normalization shared by the HTTP and streaming ASR benchmarks."""

import unicodedata
from typing import Any


def normalize_text(value: Any) -> str:
    """Normalize text for WER, CER and exact-match comparisons."""
    normalized = unicodedata.normalize("NFKC", str(value or "")).casefold()
    chars = []
    for char in normalized:
        if char.isalnum():
            chars.append(char)
        elif (
            "\u0900" <= char <= "\u0dff"
            and unicodedata.category(char).startswith("M")
            and chars
            and "\u0900" <= chars[-1] <= "\u0dff"
        ):
            # As in tail transcription, keep attached Brahmic vowel signs.
            chars.append(char)
        else:
            chars.append(" ")
    return " ".join("".join(chars).split())
