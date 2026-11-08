"""Fill a branch's query spec from the question's graph terms and cue words."""

from __future__ import annotations

from core.graph.queries import GraphIndex
from core.graph.text_norm import squash
from core.graph_retriever import AttributeSpec, TemporalRelation, TemporalSpec
from core.routing.terms import QuestionTerms

AFTER_CUES = frozenset({
    "after", "afterwards", "afterward", "next", "then", "following", "follows", "follow",
    "followed", "subsequently", "later", "once",
})
BEFORE_CUES = frozenset({"before", "prior", "preceding", "precedes", "precede", "preceded", "earlier", "previously", "previous"})
ORDINAL_CUES = {
    "first": 1, "1st": 1, "initially": 1, "introduced": 1, "introduce": 1, "introduces": 1, "introducing": 1,
    "second": 2, "2nd": 2, "third": 3, "3rd": 3,
    "last": -1, "final": -1, "finally": -1, "lastly": -1,
}

# Words that are never a category/property when guessing them from free text.
_FILLER = frozenset("""
    a an the which what who list all any every each name names show give me tell of in on at
    to for from by with about lecture video speaker lecturer talk talks talked discussed discuss
    covered cover mentioned mention used use uses are is were was be been do does did there that
    those these this kinds kind types type examples example enumerate how many have has having
    property properties being both and or as called described appear appears things thing
""".split())


def _cue_tokens(terms: QuestionTerms) -> list[tuple[int, str]]:
    """Lower-cased plain words outside entity/category names ('first' in 'first hidden
    neuron' is part of a name, not an ordinal). Property labels do not hide cue words:
    an extracted property 'second' must not swallow 'the second mention'."""
    covered = terms.covered(("entity", "concept"))
    return [(i, squash(t)) for i, t in enumerate(terms.tokens) if i not in covered]


def temporal_spec(terms: QuestionTerms, index: GraphIndex) -> TemporalSpec | None:
    entities = terms.of_kind("entity")
    if not entities:
        return None
    cues = _cue_tokens(terms)

    relation, cue_at = TemporalRelation.AROUND, None
    for i, word in cues:
        if word in AFTER_CUES or word in BEFORE_CUES:
            relation = TemporalRelation.AFTER if word in AFTER_CUES else TemporalRelation.BEFORE
            cue_at = i
            break
    ordinal = next((ORDINAL_CUES[w] for _, w in cues if w in ORDINAL_CUES), None)

    # Anchor: the first entity after the cue word ('after [X] was compared to Y'),
    # otherwise the last one before it, otherwise the first in the question.
    anchor = entities[0]
    if cue_at is not None:
        after = [s for s in entities if s.start > cue_at]
        before = [s for s in entities if s.start < cue_at]
        anchor = after[0] if after else (before[-1] if before else anchor)

    context = list(dict.fromkeys(
        index.entity_names[s.node_id] for s in entities if s.node_id != anchor.node_id
    ))
    return TemporalSpec(anchor=index.entity_names[anchor.node_id], relation=relation, context=context, ordinal=ordinal)


def attribute_spec(terms: QuestionTerms, index: GraphIndex) -> AttributeSpec | None:
    """Categories and properties named in the question. Without an exact label, the
    leftover content words are passed on as one category (matched by embedding later)."""
    concepts = list(dict.fromkeys(index.label_name(s.node_id) for s in terms.of_kind("concept")))
    attributes = list(dict.fromkeys(index.label_name(s.node_id) for s in terms.of_kind("attribute")))
    if not concepts:
        covered = terms.covered(("concept", "attribute"))
        leftover = [t.strip("?.!,;:") for i, t in enumerate(terms.tokens) if i not in covered]
        phrase = " ".join(w for w in leftover if w and w.lower() not in _FILLER)
        if phrase:
            concepts = [phrase]
    if not concepts and not attributes:
        return None
    return AttributeSpec(concepts=concepts, attributes=attributes)
