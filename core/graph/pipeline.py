"""Transcript -> occurrence graph, with cached LLM extraction.

Extraction runs on large windows (~4000 chars) independent of retrieval chunk
size, and is cached per transcript + model + prompt version. Rebuilding the graph
for another chunk size/overlap therefore needs no new LLM calls.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import networkx as nx
from pydantic import BaseModel, Field

from core.chunking import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, TimedChunk, chunk_transcript
from core.graph.builder import GraphBuildError, build_graph, save_graph
from core.graph.extraction import EXTRACTION_PROMPT_VERSION, EntityExtractor, LLMEntityExtractor
from core.graph.schema import WindowExtraction
from core.transcript import Transcript, format_timestamp

GRAPH_CACHE_DIR = Path("transcripts")
EXTRACTION_WINDOW_CHARS = 4000
EXTRACTION_WINDOW_OVERLAP = 200


class ExtractionCache(BaseModel):
    video_id: str
    model: str
    prompt_version: str
    results: dict[int, WindowExtraction] = Field(default_factory=dict)


def extraction_windows(transcript: Transcript) -> list[TimedChunk]:
    return chunk_transcript(transcript, EXTRACTION_WINDOW_CHARS, EXTRACTION_WINDOW_OVERLAP)


def extraction_cache_path(transcript: Transcript, model_name: str) -> Path:
    material = json.dumps(
        {
            "text": hashlib.sha256(transcript.text.encode("utf-8")).hexdigest(),
            "model": model_name,
            "prompt": EXTRACTION_PROMPT_VERSION,
            "window": [EXTRACTION_WINDOW_CHARS, EXTRACTION_WINDOW_OVERLAP],
        },
        sort_keys=True,
    )
    digest = hashlib.sha256(material.encode("utf-8")).hexdigest()[:10]
    return GRAPH_CACHE_DIR / f"extraction_{transcript.video_id}_{digest}.json"


def graph_path(transcript: Transcript, chunk_size: int, chunk_overlap: int) -> Path:
    return GRAPH_CACHE_DIR / f"graph_{transcript.video_id}_{chunk_size}_{chunk_overlap}.json"


def extract_windows(
    transcript: Transcript,
    windows: Sequence[TimedChunk],
    extractor: EntityExtractor,
    cache_path: Path | None,
) -> list[WindowExtraction]:
    """Run extraction per window, saving after each one so a failed run can resume."""
    cache = ExtractionCache(
        video_id=transcript.video_id, model=extractor.model_name,
        prompt_version=EXTRACTION_PROMPT_VERSION,
    )
    if cache_path is not None and cache_path.exists():
        try:
            cache = ExtractionCache.model_validate_json(cache_path.read_text(encoding="utf-8"))
        except ValueError as e:
            print(f"Ignoring unreadable extraction cache {cache_path}: {e}")

    for i, window in enumerate(windows):
        if i in cache.results:
            continue
        print(
            f"  Extracting entities: window {i + 1}/{len(windows)} "
            f"[{format_timestamp(window.start)}-{format_timestamp(window.end)}] ..."
        )
        try:
            cache.results[i] = extractor.extract(window.text)
        except Exception as e:
            raise GraphBuildError(
                f"Entity extraction failed on window {i + 1}/{len(windows)}: {e}. "
                "Finished windows are cached; re-run to resume."
            ) from e
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(cache.model_dump_json(indent=1), encoding="utf-8")

    return [cache.results[i] for i in range(len(windows))]


def build_video_graph(
    transcript: Transcript,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    extractor: EntityExtractor | None = None,
    use_cache: bool = True,
    save: bool = True,
) -> nx.MultiDiGraph:
    """Build (and save) the occurrence graph for one video.

    Chunks use the same chunk_size/overlap as the vector store, so Chunk node ids
    match the Chroma document ids.
    """
    if transcript.timing != "word":
        raise GraphBuildError(
            "The occurrence graph needs word-level timestamps (Whisper); "
            f"this transcript has '{transcript.timing}' timing."
        )

    extractor = extractor or LLMEntityExtractor()
    windows = extraction_windows(transcript)
    cache_path = extraction_cache_path(transcript, extractor.model_name) if use_cache else None

    print(f"Building occurrence graph ({len(windows)} extraction window(s)) ...")
    extractions = extract_windows(transcript, windows, extractor, cache_path)

    chunks = chunk_transcript(transcript, chunk_size, chunk_overlap)
    graph = build_graph(
        transcript, chunks, windows, extractions,
        metadata={
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "extraction_model": extractor.model_name,
            "extraction_prompt_version": EXTRACTION_PROMPT_VERSION,
        },
    )
    if save:
        path = graph_path(transcript, chunk_size, chunk_overlap)
        save_graph(graph, path)
        print(f"Saved graph: {path}")
    return graph
