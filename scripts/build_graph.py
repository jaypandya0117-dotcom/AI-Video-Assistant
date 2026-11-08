"""Build and inspect the occurrence graph for one video.

Usage:
    python scripts/build_graph.py <youtube-url-or-file> [--chunk-size 500] [--chunk-overlap 50]
                                  [--entity "CNN"]

Transcription and entity extraction are cached in transcripts/, so re-runs are fast.
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

from core.chunking import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE  # noqa: E402
from core.graph.builder import graph_stats  # noqa: E402
from core.graph.pipeline import build_video_graph  # noqa: E402
from core.graph.schema import EdgeType, NodeType  # noqa: E402
from core.graph.text_norm import label_key  # noqa: E402
from core.transcriber import transcribe_source  # noqa: E402
from core.transcript import format_timestamp  # noqa: E402

FFMPEG_DIR = r"D:\MTech\Minor_project\ffmpeg-9.0.1-essentials_build\ffmpeg-9.0.1-essentials_build\bin"
if os.path.isdir(FFMPEG_DIR):
    os.environ["PATH"] += os.pathsep + FFMPEG_DIR


def show_entity(graph, query: str) -> None:
    key = label_key(query)
    matches = [
        n for n, d in graph.nodes(data=True)
        if d["type"] == NodeType.CANONICAL_ENTITY
        and (label_key(d["name"]) == key or key in {label_key(a) for a in d["aliases"]})
    ]
    if not matches:
        print(f"\nNo entity matching '{query}'.")
        return
    for eid in matches:
        d = graph.nodes[eid]
        print(f"\n=== {d['name']}  (aliases: {', '.join(d['aliases'])})")
        concepts = [graph.nodes[v]["name"] for _, v, e in graph.out_edges(eid, data=True) if e["type"] == EdgeType.IS_A]
        attrs = [graph.nodes[v]["name"] for _, v, e in graph.out_edges(eid, data=True) if e["type"] == EdgeType.HAS_PROPERTY]
        print(f"    IS_A: {concepts or '-'}   HAS_PROPERTY: {attrs or '-'}")
        occurrences = sorted(
            (n for n, od in graph.nodes(data=True) if od["type"] == NodeType.OCCURRENCE and od["entity_id"] == eid),
            key=lambda n: graph.nodes[n]["start"],
        )
        for oid in occurrences:
            od = graph.nodes[oid]
            co = sorted(graph.nodes[v]["name"] for _, v, e in graph.out_edges(oid, data=True) if e["type"] == EdgeType.CO_OCCURS_WITH)
            print(f"    {format_timestamp(od['start'])} ({od['start']:.2f}s) '{od['surface']}'  co-occurs with: {', '.join(co) or '-'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", help="YouTube URL or local media file")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    parser.add_argument("--entity", action="append", default=[], help="show occurrences of this entity (repeatable)")
    args = parser.parse_args()

    transcript = transcribe_source(args.source, "english")
    graph = build_video_graph(transcript, args.chunk_size, args.chunk_overlap)

    stats = graph_stats(graph)
    print(f"\nVideo {transcript.video_id}: {format_timestamp(transcript.duration)}, {len(transcript.all_words())} words")
    print("Nodes:", stats["nodes"])
    print("Edges:", stats["edges"])
    print("Entities without any aligned occurrence:", stats["entities_without_occurrences"])
    print("Most mentioned:")
    for name, count in stats["top_entities"]:
        print(f"    {count:3d}  {name}")
    for query in args.entity:
        show_entity(graph, query)


if __name__ == "__main__":
    main()
