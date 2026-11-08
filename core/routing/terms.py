"""Find this video's graph terms in a question, and mask them.

Reuses the transcript mention matcher, so 'CNNs', 'back propagation' and
'TF-IDF' are found the same way they were found in the speech.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from core.graph.alignment import align_mentions
from core.graph.queries import GraphIndex
from core.graph.schema import NodeType
from core.graph.text_norm import squash
from core.routing.examples import CATEGORY_PLACEHOLDER, PLACEHOLDER
from core.transcript import Word

TermKind = Literal["entity", "concept", "attribute"]
_ARTICLES = frozenset({"the", "a", "an"})


@dataclass(frozen=True)
class TermSpan:
    kind: TermKind
    node_id: str
    text: str  # as written in the question
    form: str  # the name/alias/label it matched
    start: int  # token range [start, end)
    end: int


@dataclass(frozen=True)
class QuestionTerms:
    tokens: list[str]
    spans: list[TermSpan]  # sorted by position; an entity and a label may share a span

    def of_kind(self, kind: TermKind) -> list[TermSpan]:
        return [s for s in self.spans if s.kind == kind]

    def covered(self, kinds: tuple[TermKind, ...] = ("entity", "concept", "attribute")) -> set[int]:
        return {i for s in self.spans if s.kind in kinds for i in range(s.start, s.end)}

    def masked(self) -> str:
        """Entities -> 'X', categories -> 'Y'. Properties stay: 'Which Y are red?'.

        A span that is both an entity alias and a category label ('derivatives') is a
        category when written in the plural, otherwise an entity.
        """
        intervals: list[list[int]] = []
        for s in sorted((s for s in self.spans if s.kind != "attribute"), key=lambda s: s.start):
            if intervals and s.start < intervals[-1][1]:
                intervals[-1][1] = max(intervals[-1][1], s.end)
            else:
                intervals.append([s.start, s.end])
        starts = {a: b for a, b in intervals}
        out: list[str] = []
        i = 0
        while i < len(self.tokens):
            if i in starts:
                if out and out[-1].lower() in _ARTICLES:  # 'the chain rule' -> 'X'
                    out.pop()
                end = starts[i]
                placeholder = CATEGORY_PLACEHOLDER if self._is_category(i, end) else PLACEHOLDER
                out.append(placeholder + _trailing_punctuation(self.tokens[end - 1]))
                i = starts[i]
            else:
                out.append(self.tokens[i])
                i += 1
        return " ".join(out)

    def _is_category(self, start: int, end: int) -> bool:
        exact = [s for s in self.spans if s.start == start and s.end == end]
        concepts = [s for s in exact if s.kind == "concept"]
        if not concepts:
            return False
        is_entity = any(s.kind == "entity" for s in exact)
        return not is_entity or any(squash(s.text) != squash(s.form) for s in concepts)


def _trailing_punctuation(token: str) -> str:
    stripped = token.rstrip("?.!,;:")
    return token[len(stripped):]


def tokenize(question: str) -> list[str]:
    return question.split()


def find_terms(question: str, index: GraphIndex | None) -> QuestionTerms:
    tokens = tokenize(question)
    if index is None or not tokens:
        return QuestionTerms(tokens, [])
    words = [Word(text=t, start=float(i), end=float(i + 1)) for i, t in enumerate(tokens)]

    spans: list[TermSpan] = []
    groups: list[tuple[TermKind, dict[str, list[str]]]] = [
        ("entity", index.entity_forms()),
        ("concept", {n: [label] for n, label in index.label_names(NodeType.CONCEPT).items()}),
        ("attribute", {n: [label] for n, label in index.label_names(NodeType.ATTRIBUTE).items()}),
    ]
    for kind, forms in groups:
        for m in align_mentions(words, 0, len(words), forms):
            spans.append(TermSpan(kind, m.entity_key, " ".join(tokens[m.word_start:m.word_end]),
                                  m.mention, m.word_start, m.word_end))
    spans.sort(key=lambda s: (s.start, -s.end, s.kind))
    return QuestionTerms(tokens, spans)
