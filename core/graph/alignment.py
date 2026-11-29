"""Find where entity mentions are spoken, using Whisper's word timestamps.

The LLM only says which phrases refer to an entity. This module locates each phrase
in the word sequence, so every Occurrence gets the exact time it was said.
Matching ignores case and punctuation and may span several words
('convolutional neural networks'), or join split words ('TF IDF' == 'TF-IDF').
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from core.graph.text_norm import squash
from core.transcript import Word

MIN_MENTION_CHARS = 2


@dataclass(frozen=True)
class MentionMatch:
    entity_key: str
    word_start: int  # global index into transcript words, inclusive
    word_end: int  # exclusive
    mention: str  # the phrase that matched


def _variants(target: str) -> set[str]:
    """Accept simple plural/singular differences: 'cnn' also matches 'cnns'."""
    variants = {target, target + "s", target + "es"}
    if target.endswith("y") and len(target) > 2:
        variants.add(target[:-1] + "ies")
    if target.endswith("s") and len(target) > 3:
        variants.add(target[:-1])
    return variants


def align_mentions(
    words: Sequence[Word],
    start: int,
    end: int,
    mentions: Mapping[str, Iterable[str]],
) -> list[MentionMatch]:
    """Locate mentions inside words[start:end].

    mentions maps an entity key to the phrases that refer to it. Overlapping
    matches are resolved by keeping the longest (so 'convolutional neural network'
    wins over 'neural network'). Returns matches sorted by position.
    """
    squashed = [squash(w.text) for w in words[start:end]]
    candidates: list[tuple[str, int, int, str]] = []

    for entity_key, forms in mentions.items():
        for form in sorted(set(forms)):
            target = squash(form)
            if len(target) < MIN_MENTION_CHARS:
                continue
            variants = _variants(target)
            longest = max(len(v) for v in variants)
            for i, first in enumerate(squashed):
                if not first:
                    continue
                acc = ""
                for j in range(i, len(squashed)):
                    acc += squashed[j]
                    if len(acc) > longest:
                        break
                    if acc in variants:
                        candidates.append((entity_key, i, j + 1, form))
                    if not any(v.startswith(acc) for v in variants):
                        break

    # Longest span first, then longest phrase, then earliest, then entity key.
    candidates.sort(key=lambda c: (-(c[2] - c[1]), -len(squash(c[3])), c[1], c[0]))
    taken = [False] * len(squashed)
    matches: list[MentionMatch] = []
    for entity_key, i, j, form in candidates:
        if any(taken[i:j]):
            continue
        for k in range(i, j):
            taken[k] = True
        matches.append(MentionMatch(entity_key, start + i, start + j, form))

    return sorted(matches, key=lambda m: m.word_start)
