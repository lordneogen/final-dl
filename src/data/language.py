# Apply language-marker heuristics to identify Russian, Kazakh and mixed text.
from __future__ import annotations

from dataclasses import dataclass

from src.config import Taxonomy, taxonomy
from src.data.normalize import tokenize


@dataclass(frozen=True)
class LanguageGuess:
    language: str
    kazakh_letter_hits: int
    kazakh_marker_hits: int
    russian_marker_hits: int
    needs_review: bool
    reason: str


def has_kazakh_letters(text: str, tax: Taxonomy | None = None) -> bool:
    tax = tax or taxonomy()
    alphabet = tax.kazakh_letters + tax.latin_kazakh_letters
    return any(char in alphabet for char in text.casefold())


def kazakh_marker_count(text: str, tax: Taxonomy | None = None) -> int:
    tax = tax or taxonomy()
    return len(set(tokenize(text)) & tax.kazakh_markers)


def russian_marker_count(text: str, tax: Taxonomy | None = None) -> int:
    tax = tax or taxonomy()
    return len(set(tokenize(text)) & tax.russian_markers)


# Use marker counts and Kazakh-specific letters to classify the text heuristically.
def guess_language(text: str, tax: Taxonomy | None = None) -> LanguageGuess:
    tax = tax or taxonomy()
    kazakh_hits = sum(1 for char in text.casefold() if char in tax.kazakh_letters + tax.latin_kazakh_letters)
    kazakh_markers = kazakh_marker_count(text, tax)
    markers = russian_marker_count(text, tax)
    tokens = tokenize(text)
    short = len(tokens) < 3

    kazakh_signal = kazakh_hits > 0 or kazakh_markers >= tax.kazakh_marker_min
    russian_signal = markers >= tax.russian_marker_min

    if kazakh_signal and russian_signal:
        return LanguageGuess(
            "mixed",
            kazakh_hits,
            kazakh_markers,
            markers,
            short,
            "kazakh_and_russian_markers",
        )
    if kazakh_signal:
        return LanguageGuess("kk", kazakh_hits, kazakh_markers, markers, short, "kazakh_signal_only")
    if russian_signal:
        return LanguageGuess("ru", kazakh_hits, kazakh_markers, markers, short, "russian_markers_only")
    return LanguageGuess("ru", kazakh_hits, kazakh_markers, markers, True, "no_language_signal_default_ru")
