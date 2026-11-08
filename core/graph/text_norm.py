"""Text normalisation shared by mention alignment and entity/label merging."""

import re
import unicodedata

_NON_ALNUM = re.compile(r"[^0-9a-z]+")


def _ascii_lower(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()


def squash(text: str) -> str:
    """Lowercase and drop everything except letters/digits: 'TF-IDF,' -> 'tfidf'."""
    return _NON_ALNUM.sub("", _ascii_lower(text))


def singularize(word: str) -> str:
    """Cheap English singular for the last word of a label (no dictionary)."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith(("sses", "shes", "ches", "xes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is", "ias")):
        return word[:-1]
    return word


def normalize_label(text: str) -> str:
    """'Neural Networks' -> 'neural network', 'TF-IDF' -> 'tf idf'."""
    words = _NON_ALNUM.sub(" ", _ascii_lower(text)).split()
    if not words:
        return ""
    words[-1] = singularize(words[-1])
    return " ".join(words)


def label_key(text: str) -> str:
    """Merge key for entity names: 'Convolutional Neural Networks' -> 'convolutionalneuralnetwork'."""
    return normalize_label(text).replace(" ", "")
