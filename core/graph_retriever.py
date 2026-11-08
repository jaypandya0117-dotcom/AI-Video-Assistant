"""Graph-aware retrieval branches: temporal and attribute (Phase 3).

Each branch takes a structured query spec (filled by the query router in Phase 4)
and returns chunks plus short "graph facts" for the answer prompt. When the graph
cannot resolve a query, the branch falls back to semantic retrieval, so a graph
miss never leaves the user without an answer.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from langchain_core.documents import Document
from pydantic import BaseModel, Field

from core.graph.queries import ChunkRef, GraphIndex, OccurrenceRef
from core.graph.schema import NodeType
from core.transcript import format_timestamp

DEFAULT_K = 4
# Mentions of the same entity closer than this belong to one discussion of it.
DISCUSSION_GAP_SECONDS = 45.0
NEXT_ENTITIES_SHOWN = 6
MAX_OCCURRENCES_SHOWN = 12
MAX_ATTRIBUTE_ENTITIES = 12

Branch = Literal["temporal", "attribute", "semantic"]
SemanticSearch = Callable[[str], list[Document]]


# ---------------------------------------------------------------------------
# Query specs (the router's structured output in Phase 4)
# ---------------------------------------------------------------------------
class TemporalRelation(StrEnum):
    AFTER = "after"
    BEFORE = "before"
    AROUND = "around"  # what is said when/where X is mentioned


class TemporalSpec(BaseModel):
    anchor: str = Field(description="The entity the question is positioned around, e.g. 'CNN'.")
    relation: TemporalRelation = Field(default=TemporalRelation.AROUND)
    context: list[str] = Field(
        default_factory=list,
        description="Other entities named near the anchor, used to pick the right mention, "
        "e.g. ['RNN'] in 'after CNN was compared to RNN'.",
    )
    ordinal: int | None = Field(
        default=None,
        description="Which mention: 1 = first, 2 = second, -1 = last. None if not stated.",
    )


class AttributeSpec(BaseModel):
    concepts: list[str] = Field(default_factory=list, description="Categories, e.g. ['fruit'].")
    attributes: list[str] = Field(default_factory=list, description="Properties, e.g. ['red', 'sweet'].")


class RetrievalResult(BaseModel):
    branch: Branch
    documents: list[Document]
    facts: list[str] = Field(default_factory=list)
    fell_back: bool = False
    reason: str = ""
    # Seconds into the video the answer is anchored to (shown in the UI), if any.
    anchor_time: float | None = None

    def context_documents(self) -> list[Document]:
        """Graph facts first (as one document), then the chunks."""
        if not self.facts:
            return list(self.documents)
        facts = Document(
            page_content="Facts from the lecture's occurrence graph:\n" + "\n".join(f"- {f}" for f in self.facts),
            metadata={"kind": "graph_facts"},
        )
        return [facts, *self.documents]


def chunk_document(chunk: ChunkRef, branch: Branch) -> Document:
    return Document(
        page_content=chunk.text,
        metadata={
            "chunk_id": chunk.chunk_id, "chunk_index": chunk.index,
            "start": chunk.start, "end": chunk.end, "branch": branch,
        },
    )


def _ts(seconds: float) -> str:
    return format_timestamp(seconds)


# ---------------------------------------------------------------------------
# Temporal branch
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AnchorChoice:
    occurrence: OccurrenceRef
    candidates: list[OccurrenceRef]
    method: Literal["only", "ordinal", "co_occurrence", "embedding", "earliest"]


def choose_anchor(
    index: GraphIndex, spec: TemporalSpec, question: str, anchor_entities: set[str]
) -> AnchorChoice | None:
    """Pick the one occurrence of the anchor the question is about.

    ordinal > CO_OCCURS_WITH with the context entities > embedding similarity of the
    candidates' chunks to the question > earliest mention.
    """
    candidates = index.occurrences_of(anchor_entities)
    if not candidates:
        return None
    if spec.ordinal is not None:
        position = spec.ordinal - 1 if spec.ordinal > 0 else spec.ordinal
        if spec.ordinal == 0 or not -len(candidates) <= position < len(candidates):
            return None
        return AnchorChoice(occurrence=candidates[position], candidates=candidates, method="ordinal")
    if len(candidates) == 1:
        return AnchorChoice(occurrence=candidates[0], candidates=candidates, method="only")

    pool, method = candidates, "earliest"
    context = index.resolve_entities(spec.context) - anchor_entities
    if context:
        scores = [len(o.co_entities & context) for o in candidates]
        best = max(scores)
        if best > 0:
            pool = [o for o, s in zip(candidates, scores) if s == best]
            method = "co_occurrence"
    if len(pool) == 1:
        return AnchorChoice(occurrence=pool[0], candidates=candidates, method=method)

    texts = [" ".join(index.chunks[c].text for c in o.chunk_ids) for o in pool]
    similarities = index.rank_by_similarity(question, texts)
    if similarities is not None:
        best_i = max(range(len(pool)), key=lambda i: (similarities[i], -pool[i].start))
        return AnchorChoice(occurrence=pool[best_i], candidates=candidates, method="embedding")
    return AnchorChoice(occurrence=pool[0], candidates=candidates, method=method)


def temporal_retrieve(
    index: GraphIndex,
    spec: TemporalSpec,
    question: str,
    k: int = DEFAULT_K,
    discussion_gap: float = DISCUSSION_GAP_SECONDS,
) -> RetrievalResult | None:
    """None when the anchor (or the requested mention) is not in the graph."""
    anchor_entities = set(index.resolve_entity(spec.anchor))
    choice = choose_anchor(index, spec, question, anchor_entities)
    if choice is None:
        return None

    occ = choice.occurrence
    context = index.resolve_entities(spec.context)
    # Entities of the anchor passage itself are not "what came next/before".
    skip = anchor_entities | context
    first, last = index.discussion_span(occ, discussion_gap)
    name = occ.entity_name
    times = ", ".join(_ts(o.start) for o in choice.candidates[:MAX_OCCURRENCES_SHOWN])
    more = len(choice.candidates) - MAX_OCCURRENCES_SHOWN
    facts = [
        f"'{name}' is mentioned {len(choice.candidates)} time(s): {times}" + (f" (+{more} more)" if more > 0 else ""),
        f"The mention this question refers to: '{occ.surface}' at {_ts(occ.start)} "
        f"(chosen by {choice.method.replace('_', '-')})",
    ]
    if occ.co_entities:
        nearby = sorted(index.entity_names[e] for e in occ.co_entities)
        facts.append(f"Mentioned in the same passage: {', '.join(nearby)}")
    if first.id != last.id:
        facts.append(f"This discussion of '{name}' runs from {_ts(first.start)} to {_ts(last.end)}")

    if spec.relation == TemporalRelation.AFTER:
        pivot = last.end
        chunks = index.chunks_after(pivot, k)
        upcoming = index.occurrences_between(pivot, float("inf"), exclude=skip)
        facts.append(_sequence_fact("Mentioned next, after", name, pivot, upcoming))
    elif spec.relation == TemporalRelation.BEFORE:
        pivot = first.start
        chunks = index.chunks_before(pivot, k)
        earlier = index.occurrences_between(0.0, pivot, exclude=skip)[::-1]
        facts.append(_sequence_fact("Mentioned just before", name, pivot, earlier))
    else:
        pivot = occ.start
        chunks = index.chunks_around(pivot, k)

    return RetrievalResult(
        branch="temporal",
        documents=[chunk_document(c, "temporal") for c in chunks],
        facts=facts,
        anchor_time=occ.start,
    )


def _sequence_fact(label: str, name: str, pivot: float, occurrences: list[OccurrenceRef]) -> str:
    seen: dict[str, OccurrenceRef] = {}
    for o in occurrences:
        if o.entity_id not in seen:
            seen[o.entity_id] = o
        if len(seen) == NEXT_ENTITIES_SHOWN:
            break
    if not seen:
        return f"{label} '{name}' ({_ts(pivot)}): nothing"
    listed = ", ".join(f"{o.entity_name} ({_ts(o.start)})" for o in seen.values())
    return f"{label} '{name}' ({_ts(pivot)}), in order: {listed}"


# ---------------------------------------------------------------------------
# Attribute branch
# ---------------------------------------------------------------------------
def _term_labels(index: GraphIndex, term: str, preferred: NodeType) -> list[str]:
    """Labels for a term, in its own label type first, then the other one
    (the router may call 'red' a concept)."""
    other = NodeType.ATTRIBUTE if preferred == NodeType.CONCEPT else NodeType.CONCEPT
    return index.match_labels(term, preferred) or index.match_labels(term, other)


def attribute_retrieve(
    index: GraphIndex, spec: AttributeSpec, question: str, k: int = DEFAULT_K
) -> RetrievalResult | None:
    """Set intersection over IS_A / HAS_PROPERTY. None when no term matches any label."""
    terms = [(t, NodeType.CONCEPT) for t in spec.concepts] + [(t, NodeType.ATTRIBUTE) for t in spec.attributes]
    terms = [(t.strip(), kind) for t, kind in terms if t.strip()]
    if not terms:
        return None

    per_term: list[tuple[str, list[str], set[str]]] = []
    for term, kind in terms:
        labels = _term_labels(index, term, kind)
        per_term.append((term, labels, index.entities_with_labels(labels)))
    if not any(labels for _, labels, _ in per_term):
        return None

    facts = []
    for term, labels, _ in per_term:
        if labels:
            facts.append(f"'{term}' matched graph labels: {', '.join(index.label_name(n) for n in labels)}")
        else:
            facts.append(f"'{term}' matched no category or property in the graph")

    result = set.intersection(*(entities for *_, entities in per_term))
    relaxed = not result
    if relaxed:
        counts: dict[str, int] = {}
        for *_, entities in per_term:
            for e in entities:
                counts[e] = counts.get(e, 0) + 1
        best = max(counts.values(), default=0)
        result = {e for e, c in counts.items() if c == best}
        facts.append(
            f"No entity satisfies all {len(per_term)} conditions; "
            f"showing those that satisfy {best} of them"
        )

    def first_time(e: str) -> float:
        occs = index.occurrences_of([e])
        return occs[0].start if occs else float("inf")

    ordered = sorted(result, key=lambda e: (first_time(e), index.entity_names[e]))[:MAX_ATTRIBUTE_ENTITIES]
    conditions = " AND ".join(t for t, *_ in per_term)
    facts.append(f"Entities matching {conditions}: {', '.join(index.entity_names[e] for e in ordered) or 'none'}")
    for e in ordered:
        when = first_time(e)
        heard = f"first mentioned at {_ts(when)}" if when != float("inf") else "not located in the audio"
        detail = [f"categories: {', '.join(index.concepts_of(e))}"] if index.concepts_of(e) else []
        if index.attributes_of(e):
            detail.append(f"properties: {', '.join(index.attributes_of(e))}")
        facts.append(f"{index.entity_names[e]}: {heard}" + (f"; {'; '.join(detail)}" if detail else ""))

    chunks = _evidence_chunks(index, ordered, question, k)
    return RetrievalResult(
        branch="attribute",
        documents=[chunk_document(c, "attribute") for c in chunks],
        facts=facts,
        reason="relaxed intersection" if relaxed else "",
        anchor_time=min((t for e in ordered if (t := first_time(e)) != float("inf")), default=None),
    )


def _evidence_chunks(index: GraphIndex, entities: list[str], question: str, k: int) -> list[ChunkRef]:
    """One chunk per entity (where it is discussed most like the question), up to k."""
    picked: list[ChunkRef] = []
    for e in entities:
        chunk_ids = list(dict.fromkeys(c for o in index.occurrences_of([e]) for c in o.chunk_ids))
        if not chunk_ids:
            continue
        chunks = [index.chunks[c] for c in chunk_ids]
        scores = index.rank_by_similarity(f"{index.entity_names[e]}: {question}", [c.text for c in chunks])
        best = chunks[max(range(len(chunks)), key=lambda i: scores[i])] if scores else chunks[0]
        if best not in picked:
            picked.append(best)
        if len(picked) == k:
            break
    return sorted(picked, key=lambda c: c.start)


# ---------------------------------------------------------------------------
# Facade with semantic fallback
# ---------------------------------------------------------------------------
class GraphRetriever:
    """Runs the requested branch; falls back to semantic retrieval on a graph miss."""

    def __init__(self, index: GraphIndex, semantic: SemanticSearch, k: int = DEFAULT_K) -> None:
        self.index = index
        self.semantic = semantic
        self.k = k

    def semantic_retrieve(self, question: str, reason: str = "", fell_back: bool = False) -> RetrievalResult:
        docs = self.semantic(question)
        for d in docs:
            d.metadata.setdefault("branch", "semantic")
        return RetrievalResult(
            branch="semantic", documents=docs, fell_back=fell_back, reason=reason,
            anchor_time=docs[0].metadata.get("start") if docs else None,
        )

    def temporal(self, question: str, spec: TemporalSpec) -> RetrievalResult:
        try:
            result = temporal_retrieve(self.index, spec, question, self.k)
        except Exception as e:  # a graph bug must not break answering
            return self.semantic_retrieve(question, f"temporal branch error: {e}", fell_back=True)
        if result is None:
            what = f"mention #{spec.ordinal} of " if spec.ordinal is not None else ""
            return self.semantic_retrieve(question, f"{what}'{spec.anchor}' not found in the graph", fell_back=True)
        return result

    def attribute(self, question: str, spec: AttributeSpec) -> RetrievalResult:
        try:
            result = attribute_retrieve(self.index, spec, question, self.k)
        except Exception as e:
            return self.semantic_retrieve(question, f"attribute branch error: {e}", fell_back=True)
        if result is None:
            return self.semantic_retrieve(question, "no matching category or property in the graph", fell_back=True)
        return result
