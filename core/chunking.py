"""Timestamp-aware chunking of a Transcript.

Chunks are built from Whisper words (or Sarvam segments when only coarse timing
exists), so every chunk knows its start/end time and which words it covers.
Sizes are in characters, like the RecursiveCharacterTextSplitter used before,
so chunk size/overlap experiments stay comparable.
"""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel

from core.transcript import Transcript

DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 50
# Once a chunk is at least this full, prefer ending it at a segment (sentence)
# boundary instead of mid-sentence.
MIN_FILL_FOR_SEGMENT_BREAK = 0.5


class TimedChunk(BaseModel):
    """A retrieval chunk with its time span in the video."""

    chunk_id: str
    video_id: str
    index: int
    text: str
    start: float
    end: float
    segment_ids: list[int]
    # Range into transcript.all_words(): [word_start, word_end). None for coarse timing.
    word_start: int | None = None
    word_end: int | None = None


@dataclass(frozen=True)
class _Unit:
    """Smallest piece a chunk is built from: a word, or a whole segment."""

    text: str
    start: float
    end: float
    segment_id: int
    ends_segment: bool
    word_index: int | None


def _units(transcript: Transcript) -> list[_Unit]:
    units: list[_Unit] = []
    word_index = 0
    for seg in transcript.segments:
        if transcript.timing == "word" and seg.words:
            last = len(seg.words) - 1
            for j, w in enumerate(seg.words):
                units.append(_Unit(w.text, w.start, w.end, seg.id, j == last, word_index))
                word_index += 1
        elif seg.text:
            units.append(_Unit(seg.text, seg.start, seg.end, seg.id, True, None))
    return [u for u in units if u.text]


def _pack(units: list[_Unit], chunk_size: int, chunk_overlap: int) -> list[tuple[int, int]]:
    """Greedy packing into [start, end) unit ranges of at most chunk_size characters.

    A single unit longer than chunk_size becomes its own chunk. Consecutive chunks
    share up to chunk_overlap characters of whole units.
    """
    ranges: list[tuple[int, int]] = []
    n = len(units)
    start = 0

    while start < n:
        length = 0
        end = start
        segment_break: int | None = None
        while end < n:
            add = len(units[end].text) + (1 if end > start else 0)
            if end > start and length + add > chunk_size:
                break
            length += add
            end += 1
            if units[end - 1].ends_segment and length >= MIN_FILL_FOR_SEGMENT_BREAK * chunk_size:
                segment_break = end

        if end < n and segment_break is not None:
            end = segment_break
        ranges.append((start, end))
        if end >= n:
            break

        # Step back from `end` to create the overlap, always moving forward overall.
        next_start = end
        overlap = 0
        while next_start - 1 > start:
            add = len(units[next_start - 1].text) + 1
            if overlap + add > chunk_overlap:
                break
            overlap += add
            next_start -= 1
        start = next_start

    return ranges


def chunk_transcript(
    transcript: Transcript,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[TimedChunk]:
    """Split a transcript into timed chunks. Deterministic for the same inputs."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")

    units = _units(transcript)
    video_id = transcript.video_id
    chunks: list[TimedChunk] = []

    for index, (s, e) in enumerate(_pack(units, chunk_size, chunk_overlap)):
        part = units[s:e]
        word_indices = [u.word_index for u in part if u.word_index is not None]
        segment_ids = list(dict.fromkeys(u.segment_id for u in part))
        chunks.append(
            TimedChunk(
                chunk_id=f"{video_id}-c{index:04d}",
                video_id=video_id,
                index=index,
                text=" ".join(u.text for u in part),
                start=part[0].start,
                end=part[-1].end,
                segment_ids=segment_ids,
                word_start=min(word_indices) if word_indices else None,
                word_end=max(word_indices) + 1 if word_indices else None,
            )
        )
    return chunks
