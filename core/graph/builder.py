"""Build the unified typed property graph (schema v1.1) for one video.

Pure and deterministic: transcript + chunks + per-window extractions -> graph.
No LLM calls happen here (see core/graph/pipeline.py for that).
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path

import networkx as nx

from core.chunking import TimedChunk
from core.graph.alignment import MentionMatch, align_mentions
from core.graph.canonicalize import canonicalize
from core.graph.schema import (
    GRAPH_SCHEMA_VERSION,
    AttributeNode,
    CanonicalEntityNode,
    ChunkNode,
    ConceptNode,
    EdgeType,
    NodeType,
    OccurrenceNode,
    WindowExtraction,
    attribute_id,
    chunk_node_id,
    concept_id,
    entity_id,
    occurrence_id,
)
from core.graph.text_norm import squash
from core.transcript import Transcript

_EDGE_PUNCTUATION = ".,;:!?\"'()[]"


class GraphBuildError(RuntimeError):
    """Raised when a graph cannot be built from the given inputs."""


def _add_edge(graph: nx.MultiDiGraph, u: str, v: str, edge_type: EdgeType, **attrs) -> None:
    # key=edge_type keeps at most one edge of each type between two nodes.
    graph.add_edge(u, v, key=edge_type, type=edge_type, **attrs)


def is_distinctive(alias: str) -> bool:
    """Aliases safe to look for in every window: acronyms, digits, multi-word phrases.

    Single lowercase words ('attention', 'coffee') are excluded: outside the window
    where the LLM saw them used as the entity they would match ordinary speech.
    """
    alias = alias.strip()
    return (
        len(alias.split()) >= 2
        or any(ch.isdigit() for ch in alias)
        or sum(ch.isupper() for ch in alias) >= 2
    )


def _unambiguous(forms: dict[str, set[str]]) -> dict[str, set[str]]:
    """Drop phrases claimed by two different entities (ambiguous, so not guessed)."""
    owners: dict[str, set[str]] = defaultdict(set)
    for key, phrases in forms.items():
        for phrase in phrases:
            owners[squash(phrase)].add(key)
    return {key: {p for p in phrases if len(owners[squash(p)]) == 1} for key, phrases in forms.items()}


def _window_forms(
    extraction: WindowExtraction,
    window_index: int,
    instance_key: dict[tuple[int, int], str],
    propagated: dict[str, set[str]],
) -> dict[str, set[str]]:
    """Phrases to look for in one window, per canonical entity.

    Phrases the LLM listed for this window come first. Distinctive aliases of every
    entity (from any window) are added unless this window already gives that phrase
    to a different entity, so an acronym defined early is still found later.
    """
    listed: dict[str, set[str]] = defaultdict(set)
    for e, entity in enumerate(extraction.entities):
        key = instance_key.get((window_index, e))
        if key is not None:
            listed[key].update(f for f in (entity.name, *entity.mentions) if f.strip())
    listed = _unambiguous(listed)

    listed_owner = {squash(p): key for key, phrases in listed.items() for p in phrases}
    forms: dict[str, set[str]] = defaultdict(set, {k: set(v) for k, v in listed.items()})
    for key, phrases in propagated.items():
        for phrase in phrases:
            if listed_owner.get(squash(phrase), key) == key:
                forms[key].add(phrase)
    return forms


def _non_overlapping(matches: list[MentionMatch]) -> list[MentionMatch]:
    """Overlapping windows can match the same words twice: keep longest, then earliest."""
    taken: set[int] = set()
    kept: list[MentionMatch] = []
    for m in sorted(matches, key=lambda m: (-(m.word_end - m.word_start), m.word_start)):
        span = range(m.word_start, m.word_end)
        if taken.isdisjoint(span):
            taken.update(span)
            kept.append(m)
    return sorted(kept, key=lambda m: m.word_start)


def build_graph(
    transcript: Transcript,
    chunks: Sequence[TimedChunk],
    windows: Sequence[TimedChunk],
    extractions: Sequence[WindowExtraction],
    metadata: dict | None = None,
) -> nx.MultiDiGraph:
    if transcript.timing != "word":
        raise GraphBuildError(
            "The occurrence graph needs word-level timestamps (Whisper); "
            f"this transcript has '{transcript.timing}' timing."
        )
    if len(windows) != len(extractions):
        raise GraphBuildError(f"{len(windows)} windows but {len(extractions)} extractions")

    words = transcript.all_words()
    graph = nx.MultiDiGraph(
        schema_version=GRAPH_SCHEMA_VERSION,
        video_id=transcript.video_id,
        source=transcript.source,
        **(metadata or {}),
    )

    # Chunk nodes
    for chunk in chunks:
        node = ChunkNode(
            chunk_id=chunk.chunk_id, index=chunk.index, text=chunk.text, start=chunk.start,
            end=chunk.end, word_start=chunk.word_start, word_end=chunk.word_end,
        )
        graph.add_node(chunk_node_id(chunk.chunk_id), type=NodeType.CHUNK, **node.model_dump())

    # CanonicalEntity, Concept, Attribute nodes + IS_A / HAS_PROPERTY
    canon = canonicalize(extractions)
    for key, entity in canon.entities.items():
        eid = entity_id(key)
        graph.add_node(
            eid, type=NodeType.CANONICAL_ENTITY,
            **CanonicalEntityNode(name=entity.name, aliases=entity.aliases).model_dump(),
        )
        for label in entity.concepts:
            cid = concept_id(label)
            if cid not in graph:
                graph.add_node(cid, type=NodeType.CONCEPT, **ConceptNode(name=label).model_dump())
            _add_edge(graph, eid, cid, EdgeType.IS_A)
        for label in entity.attributes:
            aid = attribute_id(label)
            if aid not in graph:
                graph.add_node(aid, type=NodeType.ATTRIBUTE, **AttributeNode(name=label).model_dump())
            _add_edge(graph, eid, aid, EdgeType.HAS_PROPERTY)

    # Occurrences: align each window's phrases to the words of that window
    propagated = _unambiguous({
        key: {a for a in entity.aliases if is_distinctive(a)} for key, entity in canon.entities.items()
    })
    matches: list[MentionMatch] = []
    for w, (window, extraction) in enumerate(zip(windows, extractions)):
        if window.word_start is None or window.word_end is None:
            continue
        forms = _window_forms(extraction, w, canon.instance_key, propagated)
        matches.extend(align_mentions(words, window.word_start, window.word_end, forms))
    occurrences = _non_overlapping(matches)

    chunk_ranges = [
        (chunk_node_id(c.chunk_id), c.word_start, c.word_end)
        for c in chunks if c.word_start is not None and c.word_end is not None
    ]
    occurrences_by_chunk: dict[str, list[str]] = defaultdict(list)
    occurrence_ids: list[str] = []

    for m in occurrences:
        oid = occurrence_id(m.word_start)
        eid = entity_id(m.entity_key)
        surface = " ".join(w.text for w in words[m.word_start:m.word_end]).strip(_EDGE_PUNCTUATION)
        node = OccurrenceNode(
            entity_id=eid, surface=surface, start=words[m.word_start].start,
            end=words[m.word_end - 1].end, word_start=m.word_start, word_end=m.word_end,
        )
        graph.add_node(oid, type=NodeType.OCCURRENCE, **node.model_dump())
        occurrence_ids.append(oid)
        _add_edge(graph, oid, eid, EdgeType.INSTANCE_OF)
        for cid, c_start, c_end in chunk_ranges:
            if c_start < m.word_end and m.word_start < c_end:
                _add_edge(graph, oid, cid, EdgeType.MENTIONED_IN)
                occurrences_by_chunk[cid].append(oid)

    # FOLLOWED_BY: one chain over all occurrences in time order
    for prev, nxt in zip(occurrence_ids, occurrence_ids[1:]):
        gap = round(graph.nodes[nxt]["start"] - graph.nodes[prev]["start"], 3)
        _add_edge(graph, prev, nxt, EdgeType.FOLLOWED_BY, gap=gap)

    # CO_OCCURS_WITH: occurrence <-> every other entity mentioned in the same chunk
    co_occurs: dict[tuple[str, str], list[str]] = defaultdict(list)
    for cid, oids in occurrences_by_chunk.items():
        entities_here = {graph.nodes[o]["entity_id"] for o in oids}
        for oid in oids:
            own = graph.nodes[oid]["entity_id"]
            for other in sorted(entities_here - {own}):
                co_occurs[(oid, other)].append(cid)
    for (oid, other), chunk_ids in co_occurs.items():
        _add_edge(graph, oid, other, EdgeType.CO_OCCURS_WITH, chunks=chunk_ids)

    return graph


def save_graph(graph: nx.MultiDiGraph, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = nx.node_link_data(graph, edges="edges")
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")


def load_graph(path: str | Path) -> nx.MultiDiGraph:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return nx.node_link_graph(data, directed=True, multigraph=True, edges="edges")


def graph_stats(graph: nx.MultiDiGraph, top: int = 15) -> dict:
    """Counts per node/edge type and the most-mentioned entities."""
    node_types = Counter(str(d["type"]) for _, d in graph.nodes(data=True))
    edge_types = Counter(str(d["type"]) for *_, d in graph.edges(data=True))
    mentions: Counter[str] = Counter(
        d["entity_id"] for _, d in graph.nodes(data=True) if d["type"] == NodeType.OCCURRENCE
    )
    entities = [n for n, d in graph.nodes(data=True) if d["type"] == NodeType.CANONICAL_ENTITY]
    return {
        "nodes": dict(node_types),
        "edges": dict(edge_types),
        "entities_without_occurrences": sum(1 for e in entities if mentions[e] == 0),
        "top_entities": [(graph.nodes[e]["name"], n) for e, n in mentions.most_common(top)],
    }
