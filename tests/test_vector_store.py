"""Uses the real embedding model (downloaded once by HuggingFace), no LLM calls."""

import pytest
from langchain_core.documents import Document

import core.vector_store as vs
from core.chunking import chunk_transcript
from core.rag_engine import format_docs
from tests.helpers import LECTURE_SENTENCES, make_transcript


@pytest.fixture
def isolated_db(tmp_path, monkeypatch):
    monkeypatch.setattr(vs, "CHROMA_DIR", str(tmp_path / "db"))


def _count(store) -> int:
    return store._collection.count()


def test_rebuilding_same_video_does_not_duplicate(isolated_db):
    transcript = make_transcript(LECTURE_SENTENCES)
    expected = len(chunk_transcript(transcript))

    first = vs.build_vector_store_from_transcript(transcript)
    assert _count(first) == expected

    second = vs.build_vector_store_from_transcript(transcript)
    assert _count(second) == expected


def test_videos_are_isolated(isolated_db):
    lecture = make_transcript(LECTURE_SENTENCES, source="test://lecture")
    other = make_transcript(
        ["Photosynthesis converts light into chemical energy in plants.",
         "Chlorophyll absorbs mostly red and blue light."],
        source="test://biology",
    )
    vs.build_vector_store_from_transcript(lecture)
    bio_store = vs.build_vector_store_from_transcript(other)

    docs = vs.get_retriever(bio_store, k=4).invoke("How does an RNN handle sequences?")
    assert docs, "retriever returned nothing"
    assert all(d.metadata["video_id"] == other.video_id for d in docs)


def test_chunk_metadata_has_time_span(isolated_db):
    transcript = make_transcript(LECTURE_SENTENCES)
    store = vs.build_vector_store_from_transcript(transcript)
    docs = vs.get_retriever(store, k=2).invoke("backpropagation through time")

    for d in docs:
        meta = d.metadata
        assert meta["start"] < meta["end"]
        assert meta["chunk_id"].startswith(transcript.video_id)
        assert meta["word_end"] > meta["word_start"]
    assert "backpropagation" in docs[0].page_content.lower()


def test_format_docs_prefixes_time_span():
    timed = Document(page_content="RNNs use hidden state.", metadata={"start": 65.2, "end": 80.0})
    plain = Document(page_content="No timing here.", metadata={})
    assert format_docs([timed, plain]) == "[01:05–01:20] RNNs use hidden state.\n\nNo timing here."
