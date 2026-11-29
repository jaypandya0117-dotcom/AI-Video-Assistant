import pytest

from core.chunking import chunk_transcript
from core.transcript import format_timestamp
from tests.helpers import LECTURE_SENTENCES, make_coarse_transcript, make_transcript


@pytest.fixture
def transcript():
    return make_transcript(LECTURE_SENTENCES)


def test_chunks_cover_every_word_in_order(transcript):
    chunks = chunk_transcript(transcript, chunk_size=200, chunk_overlap=40)
    words = transcript.all_words()

    assert chunks[0].word_start == 0
    assert chunks[-1].word_end == len(words)
    for prev, nxt in zip(chunks, chunks[1:]):
        # Next chunk moves forward but starts no later than where the previous ended.
        assert prev.word_start < nxt.word_start <= prev.word_end


def test_chunk_text_respects_size(transcript):
    for size in (120, 200, 500):
        for chunk in chunk_transcript(transcript, chunk_size=size, chunk_overlap=20):
            assert len(chunk.text) <= size


def test_chunk_times_come_from_words(transcript):
    words = transcript.all_words()
    for chunk in chunk_transcript(transcript, chunk_size=200, chunk_overlap=40):
        assert chunk.start == words[chunk.word_start].start
        assert chunk.end == words[chunk.word_end - 1].end
        assert chunk.text == " ".join(w.text for w in words[chunk.word_start:chunk.word_end])


def test_zero_overlap_partitions_words(transcript):
    chunks = chunk_transcript(transcript, chunk_size=200, chunk_overlap=0)
    for prev, nxt in zip(chunks, chunks[1:]):
        assert nxt.word_start == prev.word_end
    assert " ".join(c.text for c in chunks) == " ".join(w.text for w in transcript.all_words())


def test_overlap_stays_within_limit(transcript):
    words = transcript.all_words()
    overlap_limit = 40
    chunks = chunk_transcript(transcript, chunk_size=200, chunk_overlap=overlap_limit)
    for prev, nxt in zip(chunks, chunks[1:]):
        shared = words[nxt.word_start:prev.word_end]
        assert len(" ".join(w.text for w in shared)) <= overlap_limit


def test_prefers_ending_at_sentence_boundary(transcript):
    chunks = chunk_transcript(transcript, chunk_size=200, chunk_overlap=0)
    # Every sentence here is shorter than half a chunk, so all but the last chunk
    # should end exactly at the end of a sentence.
    for chunk in chunks[:-1]:
        assert chunk.text.endswith(".")


def test_word_longer_than_chunk_size_gets_its_own_chunk():
    t = make_transcript(["short words then " + "x" * 80 + " and more short words here."])
    chunks = chunk_transcript(t, chunk_size=30, chunk_overlap=5)
    assert any(c.text == "x" * 80 for c in chunks)
    assert chunks[-1].word_end == len(t.all_words())


def test_coarse_transcript_uses_segments():
    t = make_coarse_transcript(["first piece of speech.", "second piece.", "third piece here."])
    chunks = chunk_transcript(t, chunk_size=40, chunk_overlap=0)
    assert all(c.word_start is None and c.word_end is None for c in chunks)
    assert chunks[0].start == 0.0
    assert chunks[-1].end == 75.0
    assert [sid for c in chunks for sid in c.segment_ids] == [0, 1, 2]


def test_ids_are_deterministic_and_scoped_to_video(transcript):
    a = chunk_transcript(transcript)
    b = chunk_transcript(make_transcript(LECTURE_SENTENCES))
    other = chunk_transcript(make_transcript(LECTURE_SENTENCES, source="test://other"))

    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]
    assert a[0].chunk_id == f"{transcript.video_id}-c0000"
    assert {c.chunk_id for c in a}.isdisjoint({c.chunk_id for c in other})


@pytest.mark.parametrize("size, overlap", [(0, 0), (100, 100), (100, -1)])
def test_invalid_parameters_raise(transcript, size, overlap):
    with pytest.raises(ValueError):
        chunk_transcript(transcript, chunk_size=size, chunk_overlap=overlap)


@pytest.mark.parametrize(
    "seconds, expected", [(0, "00:00"), (12.9, "00:12"), (75, "01:15"), (3725, "1:02:05")]
)
def test_format_timestamp(seconds, expected):
    assert format_timestamp(seconds) == expected
