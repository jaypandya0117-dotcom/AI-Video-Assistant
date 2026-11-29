"""QueryRouter: question -> route + filled query spec, with a stated reason."""

from __future__ import annotations

import time

from pydantic import BaseModel

from core.graph.queries import GraphIndex
from core.graph_retriever import AttributeSpec, TemporalSpec
from core.routing.classifiers import RouteClassifier
from core.routing.examples import Route
from core.routing.slots import attribute_spec, temporal_spec
from core.routing.terms import find_terms


class RouteDecision(BaseModel):
    route: Route
    confidence: float
    classifier: str
    predicted: Route  # what the classifier said, before the feasibility check
    text_classified: str  # the (masked) text the classifier saw
    temporal: TemporalSpec | None = None
    attribute: AttributeSpec | None = None
    reason: str = ""
    latency_ms: float = 0.0


class QueryRouter:
    """Finds graph terms, classifies the question's shape, fills the branch spec.

    A graph route the question cannot support (no entity for temporal, no category
    or property for attribute) becomes content, i.e. semantic retrieval.
    """

    def __init__(
        self, classifier: RouteClassifier, index: GraphIndex | None, min_confidence: float | None = None
    ) -> None:
        self.classifier = classifier
        self.index = index
        # Optional floor: a less confident graph route becomes content (semantic).
        self.min_confidence = min_confidence

    def route(self, question: str) -> RouteDecision:
        t0 = time.perf_counter()
        terms = find_terms(question, self.index)
        text = terms.masked() if self.classifier.uses_masking else question
        predicted, confidence = self.classifier.classify(text, terms)

        route, temporal, attribute, reason = Route.CONTENT, None, None, ""
        if self.index is None:
            reason = "no graph for this video"
        elif predicted != Route.CONTENT and self.min_confidence is not None and confidence < self.min_confidence:
            reason = f"unsure ({predicted.value}, confidence {confidence:.2f}), so semantic search"
        elif predicted == Route.TEMPORAL:
            temporal = temporal_spec(terms, self.index)
            if temporal:
                route = Route.TEMPORAL
                reason = f"temporal: {temporal.relation.value} '{temporal.anchor}'" + (
                    f" (mention #{temporal.ordinal})" if temporal.ordinal else "")
            else:
                reason = "looks temporal, but names no entity from this video"
        elif predicted == Route.ATTRIBUTE:
            attribute = attribute_spec(terms, self.index)
            if attribute:
                route = Route.ATTRIBUTE
                reason = "attribute: " + " AND ".join([*attribute.concepts, *attribute.attributes])
            else:
                reason = "looks categorical, but names no category or property"
        else:
            reason = "content question"

        return RouteDecision(
            route=route, confidence=round(confidence, 3), classifier=self.classifier.name,
            predicted=predicted, text_classified=text,
            temporal=temporal if route == Route.TEMPORAL else None,
            attribute=attribute if route == Route.ATTRIBUTE else None,
            reason=reason, latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )
