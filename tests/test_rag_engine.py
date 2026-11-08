import pytest
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

import core.rag_engine as rag
from core.graph.builder import GraphBuildError
from core.routing.examples import Route
from tests.helpers import LECTURE_SENTENCES, make_transcript
from tests.test_graph_builder import LECTURE_EXTRACTION
from tests.test_graph_queries import BagOfWordsEmbedder, _graph
from tests.test_router import FixedClassifier


class FakeRetriever:
    def invoke(self, question: str) -> list[Document]:
        return [Document(page_content="semantic chunk", metadata={"start": 3.0, "end": 9.0})]


@pytest.fixture
def offline(monkeypatch):
    """Replace Chroma, the LLM, the graph build and the classifier with fakes.
    The fake LLM echoes its prompt, so tests can see the context it was given."""
    monkeypatch.setattr(rag, "build_vector_store_from_transcript", lambda *a, **k: object())
    monkeypatch.setattr(rag, "get_retriever", lambda *a, **k: FakeRetriever())
    monkeypatch.setattr(rag, "get_embeddings", lambda: BagOfWordsEmbedder())
    monkeypatch.setattr(rag, "get_llm", lambda: RunnableLambda(lambda prompt: prompt.to_string()))
    monkeypatch.setattr(rag, "build_video_graph", lambda *a, **k: _graph(LECTURE_SENTENCES, LECTURE_EXTRACTION))

    def use_classifier(route):
        monkeypatch.setattr(rag, "LogRegClassifier", lambda *a, **k: FixedClassifier(route))

    return use_classifier


def test_temporal_question_uses_graph_facts(offline):
    offline(Route.TEMPORAL)
    qa = rag.build_rag_chain(make_transcript(LECTURE_SENTENCES))
    assert isinstance(qa, rag.RoutedRAG) and qa.graph_available

    response = rag.answer_question(qa, "What was discussed after comparing CNN and RNN?")
    assert response.route == "temporal" and not response.fell_back
    assert "Facts from the lecture's occurrence graph" in response.answer  # in the prompt context
    assert "Mentioned next" in response.answer
    assert response.anchor_time is not None and response.sources
    assert rag.describe_route(response).startswith("temporal · temporal: after 'Convolutional Neural Network'")


def test_content_question_uses_semantic_retrieval(offline):
    offline(Route.CONTENT)
    response = rag.build_rag_chain(make_transcript(LECTURE_SENTENCES)).invoke("What is a CNN?")
    assert response.route == "semantic" and "semantic chunk" in response.answer
    assert "Facts from" not in response.answer


def test_graph_miss_falls_back_with_reason(offline):
    offline(Route.TEMPORAL)
    response = rag.build_rag_chain(make_transcript(LECTURE_SENTENCES)).invoke("What came after the GAN demo?")
    # No graph entity in the question -> the router itself sends it to semantic search.
    assert response.route == "semantic" and "names no entity" in response.reason


def test_graph_build_failure_keeps_qa_working(offline, monkeypatch):
    offline(Route.TEMPORAL)

    def quota_error(*args, **kwargs):
        raise GraphBuildError("429 RESOURCE_EXHAUSTED")

    monkeypatch.setattr(rag, "build_video_graph", quota_error)
    qa = rag.build_rag_chain(make_transcript(LECTURE_SENTENCES))
    assert not qa.graph_available and "429" in qa.graph_note
    response = qa.invoke("What came after CNN?")
    assert response.route == "semantic" and response.reason == "no occurrence graph for this video"


def test_plain_chain_answers_are_wrapped():
    response = rag.answer_question(RunnableLambda(lambda q: f"echo {q}"), "hi")
    assert (response.answer, response.route) == ("echo hi", "semantic")
