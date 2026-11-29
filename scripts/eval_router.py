"""Compare routers on a hand-labelled question set.

Usage:
    python scripts/eval_router.py --graph transcripts/graph_<id>_500_50.json
                                  --questions experiments/router_eval/nn_lecture_questions.json
                                  [--out experiments/results/router_comparison.json]

Routers: rules, nearest-example (semantic-router style) and logistic regression,
the last two with and without masking graph terms. Reports route accuracy,
per-route recall, slot accuracy on correctly routed graph questions, and latency.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pydantic import BaseModel, Field  # noqa: E402

from core.graph.builder import load_graph  # noqa: E402
from core.graph.queries import GraphIndex  # noqa: E402
from core.graph.text_norm import normalize_label  # noqa: E402
from core.routing.classifiers import LogRegClassifier, NearestExampleClassifier, RulesClassifier  # noqa: E402
from core.routing.examples import Route  # noqa: E402
from core.routing.router import QueryRouter, RouteDecision  # noqa: E402
from core.vector_store import get_embeddings  # noqa: E402


class LabelledQuestion(BaseModel):
    question: str
    route: Route
    anchor: str | None = None
    relation: str | None = None
    ordinal: int | None = None
    context: list[str] = Field(default_factory=list)
    concepts: list[str] = Field(default_factory=list)
    attributes: list[str] = Field(default_factory=list)


def slots_correct(q: LabelledQuestion, d: RouteDecision, index: GraphIndex) -> bool | None:
    """None when slots are not scored (content, or routed to the wrong branch)."""
    if q.route == Route.TEMPORAL and d.temporal:
        same_anchor = bool(set(index.resolve_entity(q.anchor)) & set(index.resolve_entity(d.temporal.anchor)))
        context_ok = index.resolve_entities(q.context) <= index.resolve_entities(d.temporal.context)
        return (same_anchor and context_ok and d.temporal.relation.value == q.relation
                and d.temporal.ordinal == q.ordinal)
    if q.route == Route.ATTRIBUTE and d.attribute:
        got = {normalize_label(t) for t in [*d.attribute.concepts, *d.attribute.attributes]}
        return {normalize_label(t) for t in [*q.concepts, *q.attributes]} <= got
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--graph", required=True)
    parser.add_argument("--questions", required=True)
    parser.add_argument("--out", default="experiments/results/router_comparison.json")
    parser.add_argument("--show-errors", action="store_true", help="print every misrouted question")
    args = parser.parse_args()

    data = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    questions = [LabelledQuestion.model_validate(q) for q in data["questions"]]
    embedder = get_embeddings()
    index = GraphIndex(load_graph(args.graph), embedder)

    classifiers = [
        RulesClassifier(),
        NearestExampleClassifier(embedder, masked=True),
        NearestExampleClassifier(embedder, masked=False),
        LogRegClassifier(embedder, masked=True),
        LogRegClassifier(embedder, masked=False),
    ]
    report = {"questions_file": args.questions, "graph": args.graph, "n": len(questions), "routers": {}}
    print(f"\n{len(questions)} questions: {dict(Counter(q.route.value for q in questions))}\n")
    header = f"{'router':32} {'acc':>5} {'temp':>5} {'attr':>5} {'cont':>5} {'slots':>6} {'ms':>6}"
    print(header + "\n" + "-" * len(header))

    for clf in classifiers:
        router = QueryRouter(clf, index)
        router.route("warm up")
        rows, slot_scores, confusion = [], [], Counter()
        for q in questions:
            d = router.route(q.question)
            ok = d.route == q.route
            slots = slots_correct(q, d, index)
            if slots is not None:
                slot_scores.append(slots)
            confusion[(q.route.value, d.route.value)] += 1
            rows.append({"question": q.question, "expected": q.route.value, "got": d.route.value,
                         "correct": ok, "slots_correct": slots, "decision": d.model_dump(mode="json")})
        recall = {
            r.value: sum(1 for x in rows if x["expected"] == r.value and x["correct"])
            / max(1, sum(1 for x in rows if x["expected"] == r.value))
            for r in Route
        }
        accuracy = sum(x["correct"] for x in rows) / len(rows)
        slot_acc = sum(slot_scores) / len(slot_scores) if slot_scores else float("nan")
        latency = sum(x["decision"]["latency_ms"] for x in rows) / len(rows)
        print(f"{clf.name:32} {accuracy:5.2f} {recall['temporal']:5.2f} {recall['attribute']:5.2f} "
              f"{recall['content']:5.2f} {slot_acc:6.2f} {latency:6.1f}")
        report["routers"][clf.name] = {
            "accuracy": accuracy, "recall": recall, "slot_accuracy": slot_acc, "slots_scored": len(slot_scores),
            "mean_latency_ms": latency,
            "confusion": {f"{a}->{b}": n for (a, b), n in sorted(confusion.items())},
            "rows": rows,
        }
        if args.show_errors:
            for x in rows:
                if not x["correct"] or x["slots_correct"] is False:
                    d = x["decision"]
                    print(f"    [{x['expected']}->{x['got']}{' slots' if x['correct'] else ''}] {x['question']}"
                          f"  | saw: {d['text_classified']!r} conf={d['confidence']} | {d['reason']}")

    print("\nacc = route accuracy; temp/attr/cont = recall per route; slots = spec correct when routed right")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
