import zlib

import pytest
from langchain_core.documents import Document

from core.chunking import chunk_transcript
from core.graph.builder import build_graph
from core.graph.queries import GraphIndex
from core.graph.schema import ExtractedEntity, NodeType, WindowExtraction
from core.graph.text_norm import normalize_label
from core.graph_retriever import (
    AttributeSpec,
    GraphRetriever,
    TemporalRelation,
    TemporalSpec,
    attribute_retrieve,
    temporal_retrieve,
)
from tests.helpers import LECTURE_SENTENCES, make_transcript
from tests.test_graph_builder import FRUIT_EXTRACTION, FRUIT_SENTENCES, LECTURE_EXTRACTION

CNN = "ent:convolutionalneuralnetwork"
RNN = "ent:recurrentneuralnetwork"


class BagOfWordsEmbedder:
    """Deterministic stand-in for a sentence embedder: hashed bag of words."""

    dim = 512

    def _vector(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for word in normalize_label(text).split():
            v[zlib.crc32(normalize_label(word).encode()) % self.dim] += 1.0
        return v

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]


def _graph(sentences, extraction, chunk_size=200, chunk_overlap=40):
    t = make_transcript(sentences)
    windows = chunk_transcript(t, 4000, 200)
    return build_graph(t, chunk_transcript(t, chunk_size, chunk_overlap), windows, [extraction] * len(windows))


@pytest.fixture
def lecture() -> GraphIndex:
    return GraphIndex(_graph(LECTURE_SENTENCES, LECTURE_EXTRACTION), BagOfWordsEmbedder())


@pytest.fixture
def fruit() -> GraphIndex:
    return GraphIndex(_graph(FRUIT_SENTENCES, FRUIT_EXTRACTION, chunk_size=40, chunk_overlap=0), BagOfWordsEmbedder())


def _fact(result, prefix):
    return next(f for f in result.facts if f.startswith(prefix))


# ------------------------------------------------------------------ lookups
def test_resolve_entity_exact_then_embedding():
    graph = _graph(LECTURE_SENTENCES, LECTURE_EXTRACTION)
    plain = GraphIndex(graph)
    assert plain.resolve_entity("CNNs") == [CNN]
    assert plain.resolve_entity("recurrent neural network") == [RNN]
    assert plain.resolve_entity("network convolutional neural") == []
    assert plain.resolve_entity("quantum computing") == []

    embedded = GraphIndex(graph, BagOfWordsEmbedder())
    assert embedded.resolve_entity("network convolutional neural") == [CNN]
    assert embedded.resolve_entity("quantum computing") == []


def test_occurrences_between_uses_occurrence_timestamps(lecture):
    occs = lecture.occurrences_of([RNN])
    middle = lecture.occurrences_between(occs[1].start, occs[2].start)
    assert middle[0].id == occs[1].id
    assert all(occs[1].start <= o.start < occs[2].start for o in middle)
    assert all(o.entity_id != RNN for o in lecture.occurrences_between(0, 1e9, exclude=[RNN]))


def test_discussion_span_groups_close_mentions(lecture):
    occs = lecture.occurrences_of([RNN])
    first, last = lecture.discussion_span(occs[2], max_gap=1e9)
    assert (first.id, last.id) == (occs[0].id, occs[-1].id)
    first, last = lecture.discussion_span(occs[2], max_gap=0.0)
    assert first.id == last.id == occs[2].id


# --------------------------------------------------------------- temporal
def test_after_comparing_cnn_to_rnn_picks_that_mention():
    """CNN is mentioned 4 times; 3 of those passages also mention RNN. The question's
    wording picks the 'After comparing CNN and RNN' passage, and 'what comes next' is
    read from the occurrence timestamps."""
    index = GraphIndex(_graph(LECTURE_SENTENCES, LECTURE_EXTRACTION), BagOfWordsEmbedder())
    spec = TemporalSpec(anchor="CNN", relation=TemporalRelation.AFTER, context=["RNN"])
    result = temporal_retrieve(index, spec, "What comes after comparing CNN and RNN?", discussion_gap=5.0)

    assert result is not None and result.branch == "temporal"
    chosen = next(o for o in index.occurrences_of([CNN]) if o.start == result.anchor_time)
    assert "After comparing CNN and RNN" in index.chunks[chosen.chunk_ids[0]].text
    assert "chosen by embedding" in _fact(result, "The mention this question refers to")
    nxt = _fact(result, "Mentioned next")
    assert nxt.index("Attention") < nxt.index("Transformer")
    assert "Convolutional" not in nxt.split("in order:")[1]
    # Context chunks start at the pivot and go forward in time.
    starts = [d.metadata["start"] for d in result.documents]
    assert starts == sorted(starts) and result.documents[0].metadata["end"] > chosen.end


def test_co_occurrence_disambiguates_without_embeddings():
    sentences = [
        "First we define a CNN on its own.",
        "Then we talk about the weather for a while.",
        "Later the CNN is compared to an RNN.",
        "Then dropout is introduced.",
    ]
    extraction = WindowExtraction(entities=[
        ExtractedEntity(name="CNN", mentions=["CNN"]),
        ExtractedEntity(name="RNN", mentions=["RNN"]),
        ExtractedEntity(name="Dropout", mentions=["dropout"]),
    ])
    index = GraphIndex(_graph(sentences, extraction, chunk_size=60, chunk_overlap=0))  # no embedder
    spec = TemporalSpec(anchor="CNN", relation="after", context=["RNN"])
    result = temporal_retrieve(index, spec, "what came after CNN was compared to RNN", discussion_gap=1.0)
    assert "chosen by co-occurrence" in _fact(result, "The mention this question refers to")
    assert result.anchor_time == index.occurrences_of(["ent:cnn"])[1].start
    assert "Dropout" in _fact(result, "Mentioned next")


def test_ordinal_picks_nth_mention(lecture):
    rnn = lecture.occurrences_of([RNN])
    second = temporal_retrieve(lecture, TemporalSpec(anchor="RNN", ordinal=2), "second RNN")
    last = temporal_retrieve(lecture, TemporalSpec(anchor="RNN", ordinal=-1), "last RNN")
    assert second.anchor_time == rnn[1].start
    assert last.anchor_time == rnn[-1].start
    assert temporal_retrieve(lecture, TemporalSpec(anchor="RNN", ordinal=99), "x") is None


def test_before_lists_preceding_entities_nearest_first(lecture):
    result = temporal_retrieve(lecture, TemporalSpec(anchor="Transformers", relation="before"), "what came before transformers")
    before = _fact(result, "Mentioned just before")
    assert before.split("in order: ")[1].startswith("Attention")
    assert all(d.metadata["start"] < result.anchor_time for d in result.documents)


def test_around_returns_the_chunk_with_the_mention(lecture):
    result = temporal_retrieve(lecture, TemporalSpec(anchor="LSTM"), "when are LSTMs mentioned")
    assert any("LSTM" in d.page_content for d in result.documents)
    assert len(result.documents) <= 4


def test_unknown_anchor_is_none(lecture):
    assert temporal_retrieve(lecture, TemporalSpec(anchor="GAN"), "after GANs?") is None


# -------------------------------------------------------------- attribute
def test_red_sweet_fruit_intersection(fruit):
    result = attribute_retrieve(fruit, AttributeSpec(concepts=["fruits"], attributes=["Red", "sweet"]), "red sweet fruits")
    assert result.branch == "attribute" and result.reason == ""
    assert _fact(result, "Entities matching").endswith(": Apple, Strawberry")
    texts = " ".join(d.page_content for d in result.documents)
    assert "Apples" in texts and "Strawberries" in texts and "Lemons" not in texts


def test_empty_intersection_is_relaxed_and_says_so(fruit):
    result = attribute_retrieve(fruit, AttributeSpec(concepts=["fruit"], attributes=["yellow", "sweet"]), "q")
    assert result.reason == "relaxed intersection"
    assert "satisfy 2 of them" in _fact(result, "No entity satisfies all")
    assert _fact(result, "Entities matching").endswith(": Apple, Strawberry, Lemon")


def test_unmatched_term_is_reported_not_ignored(fruit):
    result = attribute_retrieve(fruit, AttributeSpec(concepts=["fruit"], attributes=["crunchy"]), "q")
    assert "'crunchy' matched no category or property in the graph" in result.facts
    assert result.reason == "relaxed intersection"


def test_no_matching_label_is_none(fruit):
    assert attribute_retrieve(fruit, AttributeSpec(concepts=["vegetable"]), "q") is None
    assert attribute_retrieve(fruit, AttributeSpec(), "q") is None


def test_concept_head_noun_and_term_in_wrong_slot(lecture, fruit):
    # 'architecture' is the head of 'neural network architecture'.
    result = attribute_retrieve(lecture, AttributeSpec(concepts=["architectures"]), "q")
    assert {"Convolutional Neural Network", "LSTM"} <= set(_fact(result, "Entities matching").split(": ")[1].split(", "))
    # The router put a property under concepts: still found.
    result = attribute_retrieve(fruit, AttributeSpec(concepts=["fruit", "sour"]), "q")
    assert _fact(result, "Entities matching").endswith(": Lemon")


def test_label_similarity_never_crosses_negation():
    sentences = ["ReLU is non-linear.", "The identity is linear.", "Sigmoid is smooth."]
    extraction = WindowExtraction(entities=[
        ExtractedEntity(name="ReLU", mentions=["ReLU"], attributes=["non-linear"]),
        ExtractedEntity(name="Identity", mentions=["identity"], attributes=["linear"]),
        ExtractedEntity(name="Sigmoid", mentions=["Sigmoid"], attributes=["smooth curve"]),
    ])
    index = GraphIndex(_graph(sentences, extraction), BagOfWordsEmbedder())
    names = lambda nodes: [index.label_name(n) for n in nodes]  # noqa: E731
    assert names(index.match_labels("linear", NodeType.ATTRIBUTE)) == ["linear"]
    assert names(index.match_labels("non linear", NodeType.ATTRIBUTE)) == ["non linear"]
    assert names(index.match_labels("smooth", NodeType.ATTRIBUTE)) == ["smooth curve"]  # by similarity
    assert GraphIndex(index.graph).match_labels("smooth", NodeType.ATTRIBUTE) == []  # not without embeddings


# --------------------------------------------------------------- facade
def _semantic(question: str) -> list[Document]:
    return [Document(page_content=f"semantic hit for {question}", metadata={"start": 1.0, "end": 2.0})]


def test_retriever_falls_back_to_semantic(lecture):
    retriever = GraphRetriever(lecture, _semantic)
    result = retriever.temporal("what came after GANs?", TemporalSpec(anchor="GAN", relation="after"))
    assert (result.branch, result.fell_back) == ("semantic", True)
    assert "'GAN' not found" in result.reason
    assert result.documents[0].metadata["branch"] == "semantic"

    result = retriever.attribute("all vegetables", AttributeSpec(concepts=["vegetable"]))
    assert (result.branch, result.fell_back) == ("semantic", True)


def test_retriever_falls_back_on_graph_error(lecture, monkeypatch):
    def boom(*args, **kwargs):
        raise KeyError("broken graph")

    monkeypatch.setattr("core.graph_retriever.temporal_retrieve", boom)
    result = GraphRetriever(lecture, _semantic).temporal("q", TemporalSpec(anchor="CNN"))
    assert result.fell_back and "temporal branch error" in result.reason


def test_context_documents_put_graph_facts_first(lecture):
    result = GraphRetriever(lecture, _semantic).temporal("after attention?", TemporalSpec(anchor="attention", relation="after"))
    docs = result.context_documents()
    assert docs[0].metadata["kind"] == "graph_facts"
    assert docs[0].page_content.startswith("Facts from the lecture's occurrence graph:")
    assert docs[1:] == result.documents


def test_broader_label_is_not_matched():
    sentences = ["Gradient descent is an optimization algorithm.", "Quicksort is a sorting algorithm.",
                 "Merge sort is another algorithm."]
    extraction = WindowExtraction(entities=[
        ExtractedEntity(name="Gradient Descent", mentions=["Gradient descent"], concepts=["optimization algorithm"]),
        ExtractedEntity(name="Quicksort", mentions=["Quicksort"], concepts=["sorting algorithm"]),
        ExtractedEntity(name="Merge Sort", mentions=["Merge sort"], concepts=["algorithm"]),
    ])
    index = GraphIndex(_graph(sentences, extraction), BagOfWordsEmbedder())
    names = [index.label_name(n) for n in index.match_labels("optimization algorithm", NodeType.CONCEPT)]
    assert names == ["optimization algorithm"]  # not 'algorithm', not 'sorting algorithm'
    # ...but the general term covers its subtypes.
    names = [index.label_name(n) for n in index.match_labels("algorithm", NodeType.CONCEPT)]
    assert names == ["algorithm", "optimization algorithm", "sorting algorithm"]


def test_context_entities_are_not_listed_as_what_came_next(lecture):
    spec = TemporalSpec(anchor="CNN", relation="after", context=["RNN"])
    result = temporal_retrieve(lecture, spec, "What comes after comparing CNN and RNN?", discussion_gap=5.0)
    nxt = _fact(result, "Mentioned next").split("in order: ")[1]
    assert "Recurrent" not in nxt and nxt.startswith("Attention")
