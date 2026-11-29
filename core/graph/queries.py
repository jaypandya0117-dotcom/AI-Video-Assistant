"""Read-only lookups over one video's occurrence graph (schema v1.1).

No LLM calls. Embeddings are optional and only used as a fallback, when exact
(normalised) name/label matching finds nothing or several candidates tie.
"""

from __future__ import annotations

import bisect
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol

import networkx as nx
import numpy as np

from core.graph.schema import EdgeType, NodeType
from core.graph.text_norm import label_key, normalize_label

# Cosine thresholds for all-MiniLM-L6-v2, calibrated on a real lecture graph:
# 'backprop'~'Backpropagation' 0.60, 'math tool'~'mathematical tool' 0.93,
# 'search technique'~'search method' 0.92, but 'optimization algorithm'~
# 'optimization trap' 0.61 and 'dropout'~any entity <= 0.31.
ENTITY_SIMILARITY_THRESHOLD = 0.55
ENTITY_TIE_MARGIN = 0.03  # 'hidden neurons' -> both 'First/Second Hidden Neuron'
LABEL_SIMILARITY_THRESHOLD = 0.7
# Words that flip a property's meaning: 'linear' must never match 'non linear'.
_NEGATIONS = frozenset({"non", "not", "no", "without"})


class Embedder(Protocol):
    """The subset of LangChain's Embeddings interface used here."""

    def embed_query(self, text: str) -> list[float]: ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...


@dataclass(frozen=True)
class ChunkRef:
    id: str  # graph node id, "chunk:<chunk_id>"
    chunk_id: str  # same id as the Chroma document
    index: int
    text: str
    start: float
    end: float


@dataclass(frozen=True)
class OccurrenceRef:
    id: str
    entity_id: str
    entity_name: str
    surface: str
    start: float
    end: float
    chunk_ids: tuple[str, ...]  # graph chunk node ids, in time order
    co_entities: frozenset[str]  # CO_OCCURS_WITH targets (entity ids)


def cosine_similarities(query: Sequence[float], vectors: Sequence[Sequence[float]]) -> list[float]:
    if not vectors:
        return []
    q = np.asarray(query, dtype=float)
    m = np.asarray(vectors, dtype=float)
    denom = np.linalg.norm(m, axis=1) * (np.linalg.norm(q) or 1.0)
    denom[denom == 0] = 1.0
    return (m @ q / denom).tolist()


def _negated(label: str) -> bool:
    return not _NEGATIONS.isdisjoint(label.split())


class GraphIndex:
    """Indexes one graph for fast lookups. Build once per video, reuse per query."""

    def __init__(self, graph: nx.MultiDiGraph, embedder: Embedder | None = None) -> None:
        self.graph = graph
        self.embedder = embedder
        self._label_vectors: dict[NodeType, tuple[list[str], list[list[float]]]] = {}
        self._entity_vectors: tuple[list[str], list[list[float]]] | None = None

        self.chunks: dict[str, ChunkRef] = {}
        self.entity_names: dict[str, str] = {}
        self._entity_by_key: dict[str, set[str]] = defaultdict(set)
        self._labels: dict[NodeType, dict[str, str]] = {NodeType.CONCEPT: {}, NodeType.ATTRIBUTE: {}}
        self._entities_of_label: dict[str, set[str]] = defaultdict(set)
        self._labels_of_entity: dict[tuple[str, EdgeType], list[str]] = defaultdict(list)

        for node, d in graph.nodes(data=True):
            node_type = d["type"]
            if node_type == NodeType.CHUNK:
                self.chunks[node] = ChunkRef(node, d["chunk_id"], d["index"], d["text"], d["start"], d["end"])
            elif node_type == NodeType.CANONICAL_ENTITY:
                self.entity_names[node] = d["name"]
                for form in (d["name"], *d["aliases"]):
                    if key := label_key(form):
                        self._entity_by_key[key].add(node)
            elif node_type in self._labels:
                self._labels[node_type][node] = d["name"]

        for u, v, d in graph.edges(data=True):
            if d["type"] in (EdgeType.IS_A, EdgeType.HAS_PROPERTY):
                self._entities_of_label[v].add(u)
                self._labels_of_entity[(u, d["type"])].append(graph.nodes[v]["name"])

        occurrences: list[OccurrenceRef] = []
        for node, d in graph.nodes(data=True):
            if d["type"] != NodeType.OCCURRENCE:
                continue
            chunk_ids, co_entities = [], set()
            for _, v, e in graph.out_edges(node, data=True):
                if e["type"] == EdgeType.MENTIONED_IN:
                    chunk_ids.append(v)
                elif e["type"] == EdgeType.CO_OCCURS_WITH:
                    co_entities.add(v)
            chunk_ids.sort(key=lambda c: self.chunks[c].start)
            occurrences.append(OccurrenceRef(
                id=node, entity_id=d["entity_id"], entity_name=self.entity_names.get(d["entity_id"], "?"),
                surface=d["surface"], start=d["start"], end=d["end"],
                chunk_ids=tuple(chunk_ids), co_entities=frozenset(co_entities),
            ))
        self.occurrences: list[OccurrenceRef] = sorted(occurrences, key=lambda o: (o.start, o.id))
        self._starts = [o.start for o in self.occurrences]
        self._by_entity: dict[str, list[OccurrenceRef]] = defaultdict(list)
        for o in self.occurrences:
            self._by_entity[o.entity_id].append(o)
        self.chunks_by_time: list[ChunkRef] = sorted(self.chunks.values(), key=lambda c: (c.start, c.index))

    # ------------------------------------------------------------------ entities
    def resolve_entity(self, text: str) -> list[str]:
        """Entity ids for a name as the user typed it ('CNNs', 'backprop').

        Exact normalised match on names and aliases first; otherwise the most similar
        entity name(s) by embedding, if they clear ENTITY_SIMILARITY_THRESHOLD.
        """
        key = label_key(text)
        if not key:
            return []
        if key in self._entity_by_key:
            return sorted(self._entity_by_key[key])
        if self.embedder is None or not self.entity_names:
            return []
        if self._entity_vectors is None:
            ids = sorted(self.entity_names)
            self._entity_vectors = (ids, self.embedder.embed_documents([self.entity_names[e] for e in ids]))
        ids, vectors = self._entity_vectors
        scores = cosine_similarities(self.embedder.embed_query(text), vectors)
        best = max(scores)
        if best < ENTITY_SIMILARITY_THRESHOLD:
            return []
        return [e for e, score in zip(ids, scores) if score >= best - ENTITY_TIE_MARGIN]

    def entity_forms(self) -> dict[str, list[str]]:
        """Every entity's name and aliases (for spotting entities in a question)."""
        nodes = self.graph.nodes
        return {e: [nodes[e]["name"], *nodes[e]["aliases"]] for e in self.entity_names}

    def label_names(self, node_type: NodeType) -> dict[str, str]:
        """Concept or Attribute node id -> label."""
        return dict(self._labels[node_type])

    def resolve_entities(self, texts: Iterable[str]) -> set[str]:
        return {e for t in texts for e in self.resolve_entity(t)}

    def concepts_of(self, entity: str) -> list[str]:
        return sorted(self._labels_of_entity[(entity, EdgeType.IS_A)])

    def attributes_of(self, entity: str) -> list[str]:
        return sorted(self._labels_of_entity[(entity, EdgeType.HAS_PROPERTY)])

    # --------------------------------------------------------------- occurrences
    def occurrences_of(self, entities: Iterable[str]) -> list[OccurrenceRef]:
        """All occurrences of these entities, in time order."""
        found = [o for e in set(entities) for o in self._by_entity.get(e, [])]
        return sorted(found, key=lambda o: (o.start, o.id))

    def occurrences_between(
        self, start: float, end: float, exclude: Iterable[str] = ()
    ) -> list[OccurrenceRef]:
        """Occurrences with start in [start, end), compared by their own timestamps."""
        excluded = set(exclude)
        lo = bisect.bisect_left(self._starts, start)
        hi = bisect.bisect_left(self._starts, end)
        return [o for o in self.occurrences[lo:hi] if o.entity_id not in excluded]

    def discussion_span(self, occurrence: OccurrenceRef, max_gap: float) -> tuple[OccurrenceRef, OccurrenceRef]:
        """First and last mention of the same entity reachable from `occurrence`
        without a silence about it longer than `max_gap` seconds."""
        mentions = self._by_entity[occurrence.entity_id]
        i = next(k for k, o in enumerate(mentions) if o.id == occurrence.id)
        first = last = i
        while first > 0 and mentions[first].start - mentions[first - 1].end <= max_gap:
            first -= 1
        while last + 1 < len(mentions) and mentions[last + 1].start - mentions[last].end <= max_gap:
            last += 1
        return mentions[first], mentions[last]

    # -------------------------------------------------------------------- chunks
    def chunks_after(self, t: float, limit: int) -> list[ChunkRef]:
        """The chunk containing time t and the ones after it, in time order."""
        return [c for c in self.chunks_by_time if c.end > t][:limit]

    def chunks_before(self, t: float, limit: int) -> list[ChunkRef]:
        """The chunk containing time t and the ones before it, in time order."""
        before = [c for c in self.chunks_by_time if c.start < t]
        return before[-limit:] if limit > 0 else []

    def chunks_around(self, t: float, limit: int) -> list[ChunkRef]:
        """`limit` chunks centred on time t."""
        ordered = sorted(self.chunks_by_time, key=lambda c: (abs((c.start + c.end) / 2 - t), c.start))
        return sorted(ordered[:limit], key=lambda c: c.start)

    def rank_by_similarity(self, text: str, candidates: Sequence[str]) -> list[float] | None:
        """Cosine similarity of `text` to each candidate text, or None without an embedder."""
        if self.embedder is None or not candidates:
            return None
        return cosine_similarities(self.embedder.embed_query(text), self.embedder.embed_documents(list(candidates)))

    # -------------------------------------------------------- concepts/attributes
    def match_labels(self, term: str, node_type: NodeType) -> list[str]:
        """Concept/Attribute node ids a query term refers to.

        - exact normalised match ('fruits' -> 'fruit');
        - concepts only: the term is the head of a longer label, so 'function'
          matches 'activation function' (an activation function is a function);
        - embedding similarity >= LABEL_SIMILARITY_THRESHOLD ('search technique' ->
          'search method'), never across a negation ('linear' vs 'non linear').
        A broader label is never matched: 'optimization algorithm' does not match
        'algorithm', which would pull in every algorithm.
        """
        labels = self._labels[node_type]
        norm = normalize_label(term)
        if not norm or not labels:
            return []
        words = norm.split()
        matched: set[str] = set()
        broader: set[str] = set()
        for node, name in labels.items():
            label_words = name.split()
            if name == norm:
                matched.add(node)
            elif node_type == NodeType.CONCEPT and label_words[-len(words):] == words:
                matched.add(node)
            elif words[-len(label_words):] == label_words:
                broader.add(node)
        if self.embedder is not None:
            if node_type not in self._label_vectors:
                ids = sorted(labels)
                self._label_vectors[node_type] = (ids, self.embedder.embed_documents([labels[n] for n in ids]))
            ids, vectors = self._label_vectors[node_type]
            for node, score in zip(ids, cosine_similarities(self.embedder.embed_query(norm), vectors)):
                if (score >= LABEL_SIMILARITY_THRESHOLD and node not in broader
                        and _negated(labels[node]) == _negated(norm)):
                    matched.add(node)
        return sorted(matched)

    def label_name(self, node: str) -> str:
        return self.graph.nodes[node]["name"]

    def entities_with_labels(self, label_nodes: Iterable[str]) -> set[str]:
        """Entities linked (IS_A / HAS_PROPERTY) to any of these labels: a union."""
        return {e for node in label_nodes for e in self._entities_of_label.get(node, ())}
