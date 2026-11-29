"""Merge per-window entity extractions into canonical (deduplicated) entities.

Two extracted entities are the same CanonicalEntity when their names normalise to
the same key ('CNNs' == 'CNN'), or when one lists the other's name as a mention
('Convolutional Neural Network' with mention 'CNN' + an entity named 'CNN').
Mentions only bridge entities when they match some entity's name, so a generic
mention like 'model' cannot glue unrelated entities together.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from core.graph.schema import ExtractedEntity, WindowExtraction
from core.graph.text_norm import label_key, normalize_label

MAX_LABEL_WORDS = 4


@dataclass(frozen=True)
class CanonicalEntity:
    key: str
    name: str
    aliases: list[str]
    concepts: list[str]  # normalised labels
    attributes: list[str]  # normalised labels


@dataclass(frozen=True)
class Canonicalization:
    entities: dict[str, CanonicalEntity]
    # (window index, entity index in that window) -> canonical key
    instance_key: dict[tuple[int, int], str]


def _labels(values: Sequence[str], exclude: str) -> list[str]:
    labels = {normalize_label(v) for v in values}
    return sorted(
        label for label in labels
        if label and label != exclude and len(label.split()) <= MAX_LABEL_WORDS
    )


def canonicalize(extractions: Sequence[WindowExtraction]) -> Canonicalization:
    parent: dict[tuple, tuple] = {}

    def find(x: tuple) -> tuple:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: tuple, b: tuple) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    instances: list[tuple[int, int, ExtractedEntity, str]] = []
    for w, extraction in enumerate(extractions):
        for e, entity in enumerate(extraction.entities):
            key = label_key(entity.name)
            if key:
                instances.append((w, e, entity, key))
    name_keys = {key for *_, key in instances}

    for w, e, entity, key in instances:
        node = ("instance", w, e)
        union(node, ("key", key))
        for mention in entity.mentions:
            mention_key = label_key(mention)
            if mention_key and mention_key != key and mention_key in name_keys:
                union(node, ("key", mention_key))

    groups: dict[tuple, list[tuple[int, int, ExtractedEntity]]] = defaultdict(list)
    for w, e, entity, _ in instances:
        groups[find(("instance", w, e))].append((w, e, entity))

    entities: dict[str, CanonicalEntity] = {}
    instance_key: dict[tuple[int, int], str] = {}
    for members in groups.values():
        names = Counter(entity.name.strip() for _, _, entity in members)
        name = max(names, key=lambda n: (names[n], len(n), n))
        key = label_key(name)
        own_label = normalize_label(name)
        entities[key] = CanonicalEntity(
            key=key,
            name=name,
            aliases=sorted(
                {entity.name.strip() for _, _, entity in members}
                | {m.strip() for _, _, entity in members for m in entity.mentions if m.strip()}
            ),
            concepts=_labels([c for _, _, ent in members for c in ent.concepts], own_label),
            attributes=_labels([a for _, _, ent in members for a in ent.attributes], own_label),
        )
        for w, e, _ in members:
            instance_key[(w, e)] = key

    return Canonicalization(entities=entities, instance_key=instance_key)
