import pytest

import core.graph.pipeline as pipeline
from core.chunking import chunk_transcript
from core.graph.builder import GraphBuildError, build_graph, graph_stats, load_graph, save_graph
from core.graph.schema import EdgeType, ExtractedEntity, NodeType, WindowExtraction
from tests.helpers import LECTURE_SENTENCES, make_coarse_transcript, make_transcript

LECTURE_EXTRACTION = WindowExtraction(entities=[
    ExtractedEntity(name="Convolutional Neural Network",
                    mentions=["convolutional neural networks", "CNN"],
                    concepts=["neural network architecture"], attributes=["good for images"]),
    ExtractedEntity(name="Recurrent Neural Network",
                    mentions=["recurrent neural networks", "RNN"],
                    concepts=["neural network architecture"], attributes=["good for sequences"]),
    ExtractedEntity(name="Neural Network", mentions=["neural networks"]),
    ExtractedEntity(name="Backpropagation Through Time", mentions=["backpropagation through time"],
                    concepts=["training algorithm"]),
    ExtractedEntity(name="LSTM", mentions=["LSTM"], concepts=["neural network architecture"]),
    ExtractedEntity(name="Attention", mentions=["attention", "Attention"]),
    ExtractedEntity(name="Transformer", mentions=["Transformers"]),
])

FRUIT_SENTENCES = [
    "Apples are red and sweet.",
    "Strawberries are also red and sweet.",
    "Lemons are yellow and sour.",
    "A tomato is red but not sweet, and botanically it is a fruit too.",
]
FRUIT_EXTRACTION = WindowExtraction(entities=[
    ExtractedEntity(name="Apple", mentions=["Apples"], concepts=["fruit"], attributes=["red", "sweet"]),
    ExtractedEntity(name="Strawberry", mentions=["Strawberries"], concepts=["fruit"],
                    attributes=["red", "sweet"]),
    ExtractedEntity(name="Lemon", mentions=["Lemons"], concepts=["fruits"], attributes=["yellow", "sour"]),
    ExtractedEntity(name="Tomato", mentions=["tomato"], concepts=["fruit"], attributes=["red"]),
])


class FakeExtractor:
    model_name = "fake"

    def __init__(self, extraction: WindowExtraction):
        self.extraction = extraction
        self.calls = 0

    def extract(self, text: str) -> WindowExtraction:
        self.calls += 1
        return self.extraction


def _build(sentences, extraction, chunk_size=200, chunk_overlap=40):
    t = make_transcript(sentences)
    chunks = chunk_transcript(t, chunk_size, chunk_overlap)
    windows = chunk_transcript(t, 4000, 200)
    return t, build_graph(t, chunks, windows, [extraction] * len(windows))


def _nodes(g, node_type):
    return {n: d for n, d in g.nodes(data=True) if d["type"] == node_type}


def _edges(g, edge_type):
    return [(u, v, d) for u, v, d in g.edges(data=True) if d["type"] == edge_type]


def _occurrences_of(g, name):
    eid = next(n for n, d in _nodes(g, NodeType.CANONICAL_ENTITY).items() if d["name"] == name)
    return sorted((d for d in _nodes(g, NodeType.OCCURRENCE).values() if d["entity_id"] == eid),
                  key=lambda d: d["start"])


@pytest.fixture
def lecture():
    return _build(LECTURE_SENTENCES, LECTURE_EXTRACTION)


def test_one_occurrence_per_spoken_mention(lecture):
    _, g = lecture
    assert [o["surface"] for o in _occurrences_of(g, "Convolutional Neural Network")] == [
        "convolutional neural networks", "CNN", "CNN", "CNN"]
    assert len(_occurrences_of(g, "Recurrent Neural Network")) == 6
    # Nested inside longer mentions only, so never an occurrence of its own.
    assert _occurrences_of(g, "Neural Network") == []


def test_occurrence_timestamps_are_word_level(lecture):
    t, g = lecture
    words = t.all_words()
    for occ in _nodes(g, NodeType.OCCURRENCE).values():
        assert occ["start"] == words[occ["word_start"]].start
        assert occ["end"] == words[occ["word_end"] - 1].end
    # Two CNN mentions in different sentences get different times, not the chunk's.
    cnn = _occurrences_of(g, "Convolutional Neural Network")
    assert len({o["start"] for o in cnn}) == len(cnn)


def test_instance_of_and_mentioned_in(lecture):
    _, g = lecture
    occurrences = _nodes(g, NodeType.OCCURRENCE)
    instance_of = {u: v for u, v, _ in _edges(g, EdgeType.INSTANCE_OF)}
    assert set(instance_of) == set(occurrences)
    assert all(instance_of[o] == d["entity_id"] for o, d in occurrences.items())

    for u, v, _ in _edges(g, EdgeType.MENTIONED_IN):
        occ, chunk = g.nodes[u], g.nodes[v]
        assert chunk["type"] == NodeType.CHUNK
        assert chunk["word_start"] < occ["word_end"] and occ["word_start"] < chunk["word_end"]
    assert {u for u, _, _ in _edges(g, EdgeType.MENTIONED_IN)} == set(occurrences)


def test_mention_in_chunk_overlap_links_to_both_chunks():
    t, g = _build(LECTURE_SENTENCES, LECTURE_EXTRACTION, chunk_size=120, chunk_overlap=60)
    per_occurrence = {}
    for u, v, _ in _edges(g, EdgeType.MENTIONED_IN):
        per_occurrence.setdefault(u, []).append(v)
    assert any(len(chunks) == 2 for chunks in per_occurrence.values())
    # ...but each spoken mention is still a single Occurrence node.
    assert len(_nodes(g, NodeType.OCCURRENCE)) == len(per_occurrence)


def test_followed_by_is_one_chain_in_time_order(lecture):
    _, g = lecture
    occurrences = _nodes(g, NodeType.OCCURRENCE)
    chain = _edges(g, EdgeType.FOLLOWED_BY)
    assert len(chain) == len(occurrences) - 1
    for u, v, d in chain:
        assert g.nodes[u]["start"] < g.nodes[v]["start"]
        assert d["gap"] == pytest.approx(g.nodes[v]["start"] - g.nodes[u]["start"], abs=1e-3)


def test_co_occurs_with_links_other_entities_in_same_chunk(lecture):
    _, g = lecture
    edges = _edges(g, EdgeType.CO_OCCURS_WITH)
    assert all(g.nodes[u]["entity_id"] != v for u, v, _ in edges)  # never its own entity

    # "After comparing CNN and RNN we move on to attention." -> that CNN occurrence
    # co-occurs with the RNN entity.
    cnn_after = next(o for o, d in _nodes(g, NodeType.OCCURRENCE).items()
                     if d["surface"] == "CNN" and 25 < d["start"] < 45)
    targets = {v for u, v, _ in edges if u == cnn_after}
    assert "ent:recurrentneuralnetwork" in targets


def test_is_a_and_has_property(lecture):
    _, g = lecture
    is_a = {(u, v) for u, v, _ in _edges(g, EdgeType.IS_A)}
    assert ("ent:convolutionalneuralnetwork", "concept:neural_network_architecture") in is_a
    assert ("ent:lstm", "concept:neural_network_architecture") in is_a
    has = {(u, v) for u, v, _ in _edges(g, EdgeType.HAS_PROPERTY)}
    assert ("ent:recurrentneuralnetwork", "attr:good_for_sequence") in has


def test_fruit_set_intersection():
    _, g = _build(FRUIT_SENTENCES, FRUIT_EXTRACTION)

    def entities_with(edge_type, target):
        return {u for u, v, d in g.edges(data=True) if d["type"] == edge_type and v == target}

    result = (entities_with(EdgeType.IS_A, "concept:fruit")
              & entities_with(EdgeType.HAS_PROPERTY, "attr:red")
              & entities_with(EdgeType.HAS_PROPERTY, "attr:sweet"))
    assert {g.nodes[e]["name"] for e in result} == {"Apple", "Strawberry"}
    # "fruits" and "fruit" are one Concept node.
    assert len(_nodes(g, NodeType.CONCEPT)) == 1


def test_save_and_load_round_trip(lecture, tmp_path):
    _, g = lecture
    path = tmp_path / "graph.json"
    save_graph(g, path)
    loaded = load_graph(path)
    assert loaded.graph["schema_version"] == "1.1"
    assert sorted(loaded.nodes) == sorted(g.nodes)
    assert loaded.number_of_edges() == g.number_of_edges()
    assert graph_stats(loaded) == graph_stats(g)


def test_distinctive_alias_found_in_windows_that_did_not_list_it():
    sentences = [
        "Retrieval augmented generation, or RAG, adds documents to the prompt.",
        "Attention matters here.",
        "Later we improve RAG with a reranker.",
        "Please pay attention to the reranker.",
    ]
    t = make_transcript(sentences)
    windows = [  # window 0 = first two sentences, window 1 = last two
        w.model_copy(update={"word_start": s, "word_end": e})
        for w, (s, e) in zip(chunk_transcript(t, 4000, 0) * 2, [(0, 14), (14, len(t.all_words()))])
    ]
    first = WindowExtraction(entities=[
        ExtractedEntity(name="Retrieval-Augmented Generation", mentions=["Retrieval augmented generation", "RAG"]),
        ExtractedEntity(name="Attention", mentions=["Attention"]),
    ])
    second = WindowExtraction(entities=[ExtractedEntity(name="Reranker", mentions=["reranker"])])
    g = build_graph(t, chunk_transcript(t, 200, 0), windows, [first, second])

    rag = [o["surface"] for o in _occurrences_of(g, "Retrieval-Augmented Generation")]
    assert rag == ["Retrieval augmented generation", "RAG", "RAG"]  # acronym carried into window 1
    # A plain lowercase word is not carried over: "pay attention" is not the entity.
    assert [o["surface"] for o in _occurrences_of(g, "Attention")] == ["Attention"]


def test_coarse_transcript_is_rejected():
    t = make_coarse_transcript(["some speech"])
    with pytest.raises(GraphBuildError):
        build_graph(t, [], [], [])


def test_pipeline_caches_extraction(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "GRAPH_CACHE_DIR", tmp_path)
    t = make_transcript(LECTURE_SENTENCES)
    extractor = FakeExtractor(LECTURE_EXTRACTION)

    g1 = pipeline.build_video_graph(t, extractor=extractor)
    assert extractor.calls == len(pipeline.extraction_windows(t))
    # A different chunk size reuses the cached extraction: no new LLM calls.
    g2 = pipeline.build_video_graph(t, chunk_size=300, chunk_overlap=0, extractor=extractor)
    assert extractor.calls == len(pipeline.extraction_windows(t))
    assert graph_stats(g1)["top_entities"] == graph_stats(g2)["top_entities"]
    assert pipeline.graph_path(t, 300, 0).exists()
