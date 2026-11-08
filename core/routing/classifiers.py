"""Route classifiers compared in the thesis: rules, nearest examples, logistic regression.

All three see the question text (masked or not) plus its graph terms, and return
their best route with a confidence. "content" is a route of its own, so there is no
separate "no match" threshold here; an optional confidence floor is applied by the
QueryRouter, the same way for every classifier.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
from sklearn.linear_model import LogisticRegression

from core.graph.queries import Embedder
from core.graph.text_norm import squash
from core.routing.examples import Route, training_examples
from core.routing.slots import AFTER_CUES, BEFORE_CUES, ORDINAL_CUES
from core.routing.terms import QuestionTerms

# Fixed default, deliberately not tuned on the evaluation questions (that would leak).
NEAREST_TOP_K = 3


class RouteClassifier(Protocol):
    name: str
    uses_masking: bool

    def classify(self, text: str, terms: QuestionTerms) -> tuple[Route, float]: ...


# ---------------------------------------------------------------------------
# 1. Rules (cue words + graph terms): the baseline router
# ---------------------------------------------------------------------------
TEMPORAL_RULE_CUES = AFTER_CUES | BEFORE_CUES | set(ORDINAL_CUES) | {"when", "timestamp", "point", "times"}
ATTRIBUTE_RULE_CUES = frozenset({"which", "list", "all", "name", "kinds", "types", "enumerate", "every", "examples"})


class RulesClassifier:
    name = "rules"
    uses_masking = False

    def classify(self, text: str, terms: QuestionTerms) -> tuple[Route, float]:
        covered = terms.covered(("entity", "concept"))
        words = {squash(t) for i, t in enumerate(terms.tokens) if i not in covered}
        has_entity = bool(terms.of_kind("entity"))
        has_label = bool(terms.of_kind("concept") or terms.of_kind("attribute"))
        if has_entity and words & TEMPORAL_RULE_CUES:
            return Route.TEMPORAL, 1.0
        if has_label and words & ATTRIBUTE_RULE_CUES:
            return Route.ATTRIBUTE, 1.0
        return Route.CONTENT, 1.0


# ---------------------------------------------------------------------------
# Embedding-based classifiers (fit on core/routing/examples.py)
# ---------------------------------------------------------------------------
def _normalise(vectors) -> np.ndarray:
    m = np.asarray(vectors, dtype=float)
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


class _EmbeddingClassifier:
    def __init__(self, embedder: Embedder, masked: bool = True) -> None:
        self.embedder = embedder
        self.uses_masking = masked
        examples = training_examples(masked)
        self.texts = [t for t, _ in examples]
        self.labels = [r for _, r in examples]
        self.vectors = _normalise(embedder.embed_documents(self.texts))

    def _embed(self, text: str) -> np.ndarray:
        return _normalise(self.embedder.embed_query(text))


class NearestExampleClassifier(_EmbeddingClassifier):
    """semantic-router style: the route whose top-k example questions are most similar."""

    def __init__(self, embedder: Embedder, masked: bool = True, top_k: int = NEAREST_TOP_K) -> None:
        super().__init__(embedder, masked)
        self.name = f"nearest-example{'' if masked else ' (unmasked)'}"
        self.top_k = top_k

    def scores(self, text: str) -> dict[Route, float]:
        sims = self.vectors @ self._embed(text)
        result = {}
        for route in Route:
            route_sims = np.sort(sims[[i for i, r in enumerate(self.labels) if r == route]])[::-1]
            result[route] = float(route_sims[: self.top_k].mean())
        return result

    def classify(self, text: str, terms: QuestionTerms) -> tuple[Route, float]:
        scores = self.scores(text)
        route = max(scores, key=scores.get)
        return route, scores[route]


class LogRegClassifier(_EmbeddingClassifier):
    """Multinomial logistic regression on sentence embeddings."""

    def __init__(self, embedder: Embedder, masked: bool = True) -> None:
        super().__init__(embedder, masked)
        self.name = f"logistic-regression{'' if masked else ' (unmasked)'}"
        self.model = LogisticRegression(max_iter=2000, C=4.0)
        self.model.fit(self.vectors, [str(r) for r in self.labels])

    def probabilities(self, text: str) -> dict[Route, float]:
        probs = self.model.predict_proba(self._embed(text).reshape(1, -1))[0]
        return {Route(c): float(p) for c, p in zip(self.model.classes_, probs)}

    def classify(self, text: str, terms: QuestionTerms) -> tuple[Route, float]:
        probs = self.probabilities(text)
        route = max(probs, key=probs.get)
        return route, probs[route]
