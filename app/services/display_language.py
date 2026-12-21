"""Recognize Korean display labels and visit prose without translating routes."""

import unicodedata


def place_display_name(name: str, display_name: str) -> str:
    """Use the proposed label for placeName, preserving brand and branch spelling.

    Args:
        name: Search name retained if no usable label was supplied.
        display_name: User-facing place name proposed for this visit.
    Returns:
        A nonempty label when the validated search name is present.
    """
    label = " ".join(display_name.split())
    return label if 0 < len(label) <= 160 else name


def is_korean_text(value: str) -> bool:
    """Return whether nonempty alphabetic content uses only Hangul.

    Args:
        value: Display label or prose; digits and punctuation do not set language.
    Returns:
        True when at least one letter is present and every letter is Hangul.
    """
    text = unicodedata.normalize('NFKC', value)
    letters = [unicodedata.name(char, '') for char in text if unicodedata.category(char).startswith('L')]
    return bool(letters) and all(name.startswith('HANGUL') for name in letters)
