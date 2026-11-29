"""Run a hand-written graph query (temporal or attribute) and show what is retrieved.

The query router (Phase 4) will fill these specs from the question automatically;
this script lets you test the branches directly.

Usage:
    python scripts/query_graph.py --source <url-or-file> "question" --temporal CNN [--relation after]
                                  [--context RNN ...] [--ordinal 2]
    python scripts/query_graph.py --graph transcripts/graph_<id>_500_50.json "question"
                                  --concept fruit --attribute red --attribute sweet

Semantic fallback here ranks the graph's chunks by embedding similarity (the same
chunks and embedding model as the Chroma store), so no vector store is needed.
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

from langchain_core.documents import Document  # noqa: E402

from core.chunking import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE  # noqa: E402
from core.graph.builder import load_graph  # noqa: E402
from core.graph.queries import GraphIndex  # noqa: E402
from core.graph_retriever import (  # noqa: E402
    AttributeSpec,
    GraphRetriever,
    TemporalRelation,
    TemporalSpec,
    chunk_document,
)
from core.transcript import format_timestamp  # noqa: E402
from core.vector_store import get_embeddings  # noqa: E402

FFMPEG_DIR = r"D:\MTech\Minor_project\ffmpeg-9.0.1-essentials_build\ffmpeg-9.0.1-essentials_build\bin"
if os.path.isdir(FFMPEG_DIR):
    os.environ["PATH"] += os.pathsep + FFMPEG_DIR


def load_index(args) -> GraphIndex:
    if args.graph:
        graph = load_graph(args.graph)
    else:
        from core.graph.pipeline import build_video_graph
        from core.transcriber import transcribe_source

        transcript = transcribe_source(args.source, "english")
        graph = build_video_graph(transcript, args.chunk_size, args.chunk_overlap)
    return GraphIndex(graph, get_embeddings())


def chunk_search(index: GraphIndex, k: int):
    chunks = index.chunks_by_time

    def search(question: str) -> list[Document]:
        scores = index.rank_by_similarity(question, [c.text for c in chunks]) or [0.0] * len(chunks)
        best = sorted(range(len(chunks)), key=lambda i: -scores[i])[:k]
        return [chunk_document(chunks[i], "semantic") for i in best]

    return search


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--source", help="YouTube URL or media file (graph built/loaded from cache)")
    where.add_argument("--graph", help="saved graph JSON")
    parser.add_argument("question")
    parser.add_argument("--temporal", metavar="ANCHOR", help="temporal query anchored on this entity")
    parser.add_argument("--relation", choices=[r.value for r in TemporalRelation], default="around")
    parser.add_argument("--context", action="append", default=[], help="entity near the anchor (repeatable)")
    parser.add_argument("--ordinal", type=int, help="1 = first mention, -1 = last")
    parser.add_argument("--concept", action="append", default=[], help="category (repeatable)")
    parser.add_argument("--attribute", action="append", default=[], help="property (repeatable)")
    parser.add_argument("-k", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    args = parser.parse_args()

    index = load_index(args)
    retriever = GraphRetriever(index, chunk_search(index, args.k), k=args.k)
    if args.temporal:
        spec = TemporalSpec(anchor=args.temporal, relation=args.relation, context=args.context, ordinal=args.ordinal)
        result = retriever.temporal(args.question, spec)
    elif args.concept or args.attribute:
        result = retriever.attribute(args.question, AttributeSpec(concepts=args.concept, attributes=args.attribute))
    else:
        result = retriever.semantic_retrieve(args.question)

    print(f"\nQ: {args.question}")
    print(f"Branch: {result.branch}" + (f"  (fell back: {result.reason})" if result.fell_back else ""))
    if result.anchor_time is not None:
        print(f"Anchor time: {format_timestamp(result.anchor_time)} ({result.anchor_time:.2f}s)")
    for fact in result.facts:
        print(f"  * {fact}")
    for doc in result.documents:
        m = doc.metadata
        print(f"\n  [{format_timestamp(m['start'])}-{format_timestamp(m['end'])}] {doc.page_content[:300]}")


if __name__ == "__main__":
    main()
