"""Worked example: where the occurrence graph beats the baseline.

Systems (same LLM, same answer prompt; only the retrieved context differs):
  plain-rag     our pre-graph pipeline: MiniLM, cosine top-4, timestamped chunks
  tarag         baseline paper #1 approximation, no query window (see baseline_tarag.py)
  tarag-oracle  same, with the ORACLE window from the gold span (upper bound)
  graph-rag     ours: router -> temporal / attribute / semantic branch

Metric: does the retrieved context overlap the gold moment (hit), and how many of
the retrieved chunks do. Answers are generated with the configured LLM.

Usage (Groq used for the report runs):
    LLM_PROVIDER=groq LLM_MODEL=openai/gpt-oss-120b python experiments/worked_example/run.py [--no-answers]
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from langchain_core.documents import Document  # noqa: E402

from core.rag_engine import RoutedRAG, format_docs  # noqa: E402
from core.transcriber import transcribe_source  # noqa: E402
from core.transcript import format_timestamp  # noqa: E402
from experiments.baseline_tarag import TemporalAwareRAGBaseline  # noqa: E402

QUESTIONS = Path(__file__).with_name("questions.json")
RESULTS = ROOT / "experiments" / "results"


def overlaps(start: float, end: float, span: list[float]) -> bool:
    return start < span[1] and end > span[0]


def spans_of(docs: list[Document]) -> list[tuple[float, float]]:
    return [(d.metadata["start"], d.metadata["end"]) for d in docs if d.metadata.get("start") is not None]


def ts(span: tuple[float, float]) -> str:
    return f"{format_timestamp(span[0])}-{format_timestamp(span[1])}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-answers", action="store_true", help="retrieval only, no LLM calls")
    args = parser.parse_args()

    data = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    transcript = transcribe_source(data["source"], "english")
    qa = RoutedRAG(transcript)
    if not qa.graph_available:
        raise SystemExit(f"Graph not available: {qa.graph_note}")
    baseline = TemporalAwareRAGBaseline(transcript)
    llm_name = getattr(qa._answer_chain.steps[1], "model_name", None) or getattr(qa._answer_chain.steps[1], "model", "?")

    rows = []
    for q in data["questions"]:
        question, gold = q["question"], q["gold_span"]
        decision = qa.router.route(question)
        graph_result, reason = qa.retrieve(question)

        contexts: dict[str, list[Document]] = {
            "plain-rag": qa._semantic.invoke(question),
            "tarag": [Document(page_content=r.chunk.text, metadata={"start": r.chunk.start, "end": r.chunk.end})
                      for r in baseline.retrieve(question)],
            "tarag-oracle": [Document(page_content=r.chunk.text, metadata={"start": r.chunk.start, "end": r.chunk.end})
                             for r in baseline.retrieve(question, window=(gold[0], gold[1]))],
            "graph-rag": graph_result.context_documents(),
        }
        row = {**q, "route": decision.route.value, "route_reason": reason,
               "masked": decision.text_classified, "anchor_time": graph_result.anchor_time,
               "graph_facts": graph_result.facts, "systems": {}}
        for name, docs in contexts.items():
            spans = spans_of(docs)
            hits = [s for s in spans if overlaps(*s, gold)]
            entry = {"chunks": [ts(s) for s in spans], "hit": bool(hits), "hit_chunks": len(hits),
                     "n_chunks": len(spans)}
            if not args.no_answers:
                t0 = time.perf_counter()
                entry["answer"] = str(qa._answer_chain.invoke({"context": format_docs(docs), "question": question}))
                entry["answer_seconds"] = round(time.perf_counter() - t0, 2)
            row["systems"][name] = entry
        rows.append(row)

        marks = "  ".join(f"{n}:{'HIT' if e['hit'] else 'miss'}" for n, e in row["systems"].items())
        anchor = format_timestamp(row["anchor_time"]) if row["anchor_time"] is not None else "-"
        print(f"{q['id']} [{row['route']} @ {anchor}] {marks}")

    systems = list(rows[0]["systems"])
    summary = {s: sum(r["systems"][s]["hit"] for r in rows) for s in systems}
    out = {"source": data["source"], "llm": str(llm_name), "baseline_settings": {
        "embedding": "BAAI/bge-base-en-v1.5", "cross_encoder": "cross-encoder/ms-marco-MiniLM-L6-v2",
        "top_k": baseline.top_k, "rerank_m": baseline.rerank_m, "final_l": baseline.final_l,
        "window_tolerance_s": baseline.window_tolerance}, "hits": summary, "rows": rows}
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / ("worked_example_retrieval.json" if args.no_answers else "worked_example.json")
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nGold moment retrieved (out of {len(rows)}): {summary}\nSaved {path}")


if __name__ == "__main__":
    main()
