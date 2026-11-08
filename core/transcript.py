"""Timestamped transcript data model.

Shared by ASR (core/transcriber.py) and, later, timestamp-aware chunking and the
occurrence graph. All times are in seconds from the start of the video.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

# Bump when the stored structure changes; old cache files are then ignored.
SCHEMA_VERSION = 1


class Word(BaseModel):
    """One ASR word with its own timestamp (Whisper word-level alignment)."""

    text: str
    start: float
    end: float
    probability: float | None = None


class Segment(BaseModel):
    """One ASR segment (roughly a phrase or sentence)."""

    id: int
    text: str
    start: float
    end: float
    words: list[Word] = Field(default_factory=list)
    avg_logprob: float | None = None
    no_speech_prob: float | None = None


class Transcript(BaseModel):
    """A full-video transcript with segment- and (for Whisper) word-level timing.

    timing:
        "word"   -> every segment has words with their own start/end (Whisper).
        "coarse" -> segments are fixed-length audio pieces, no words (Sarvam).
    """

    schema_version: int = SCHEMA_VERSION
    source: str
    engine: Literal["whisper", "sarvam"]
    model: str
    language: str
    timing: Literal["word", "coarse"]
    duration: float
    segments: list[Segment]

    @property
    def video_id(self) -> str:
        """Stable short ID derived from the source URL/path; scopes chunks and graphs."""
        return hashlib.sha256(self.source.encode("utf-8")).hexdigest()[:12]

    @property
    def text(self) -> str:
        """Plain transcript text, which the summarizer, extractors and RAG use."""
        return " ".join(s.text for s in self.segments if s.text).strip()

    def all_words(self) -> list[Word]:
        """Every word in temporal order (empty when timing is 'coarse')."""
        return [w for s in self.segments for w in s.words]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Transcript:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


def format_timestamp(seconds: float) -> str:
    """12.5 -> '00:12', 3725 -> '1:02:05'."""
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"
