"""Word-counting rules used by IFEval."""

import typing as t

from icu4py.breakers import WordBreaker
from nltk.tokenize import RegexpTokenizer

from ...exceptions import InvalidBenchmark

WordCountMode = t.Literal["multilingual", "ifeval_en"]


def count_words(
    text: str, *, language: str = "en", mode: WordCountMode = "multilingual"
) -> int:
    """Count words using multilingual ICU rules or canonical English IFEval rules.

    ICU applies language-specific dictionary segmentation where available, with
    generic Unicode word rules otherwise. The English mode preserves the original
    IFEval regular-expression tokenizer exactly and accepts English only.

    Args:
        text: Text to segment.
        language: BCP-47 language tag for multilingual segmentation.
        mode: Word-counting convention to apply.

    Returns:
        Number of word segments.

    Raises:
        InvalidBenchmark: If the mode is unknown or English mode receives another
            language.
    """
    if mode not in ("multilingual", "ifeval_en"):
        raise InvalidBenchmark(f"Unknown IFEval word-count mode: {mode!r}.")
    if mode == "ifeval_en":
        if language.split("-")[0].lower() != "en":
            raise InvalidBenchmark("The ifeval_en word-count mode requires English.")
        return len(RegexpTokenizer(pattern=r"\w+").tokenize(text=text))
    return sum(
        any(character.isalnum() for character in segment)
        for segment in WordBreaker(text, language)
    )
