"""Generic example questions per route, used to fit the routing classifiers.

Templates are video-independent: {E} = an entity, {C} = a category (plural),
{A} = a property. Rendered masked (entities -> 'X', categories -> 'Y', the same
way a live question is masked) or filled with sample terms for the no-masking ablation.
They must never be copied from an evaluation set.
"""

from __future__ import annotations

import itertools
import re
from enum import StrEnum


class Route(StrEnum):
    TEMPORAL = "temporal"  # positional/temporal -> occurrence graph
    ATTRIBUTE = "attribute"  # categorical -> IS_A / HAS_PROPERTY intersection
    CONTENT = "content"  # everything else -> semantic retrieval


PLACEHOLDER = "X"  # an entity from the graph
CATEGORY_PLACEHOLDER = "Y"  # a Concept label from the graph

TEMPLATES: dict[Route, list[str]] = {
    Route.TEMPORAL: [
        "What was discussed after {E}?",
        "What did the lecturer talk about right after {E}?",
        "What comes next after {E}?",
        "What is the next topic after {E}?",
        "Which topic follows {E}?",
        "After {E} was explained, what came next?",
        "What did they explain after comparing {E} and {E}?",
        "What was covered before {E}?",
        "What topic precedes {E}?",
        "What was the previous topic before {E}?",
        "Before talking about {E}, what was explained?",
        "What happens in the video right before {E}?",
        "When is {E} first mentioned?",
        "When does the speaker introduce {E}?",
        "When is {E} first introduced?",
        "At what point is {E} discussed?",
        "Where in the video is {E} explained?",
        "When is {E} mentioned for the second time?",
        "What was said the last time {E} came up?",
        "What does the lecturer say when {E} is brought up again?",
        "What was the first thing said about {E}?",
        "How many times is {E} mentioned?",
        "At what timestamp does the lecture get to {E}?",
        "What was discussed between {E} and {E}?",
        "What did the speaker move on to once {E} was done?",
    ],
    Route.ATTRIBUTE: [
        "Which {C} are mentioned?",
        "Which {C} are {A}?",
        "List all the {C} discussed.",
        "What {C} does the lecture cover?",
        "Name all {A} {C}.",
        "Which {C} are described as {A}?",
        "What are all the {A} {C} in the video?",
        "Which {C} are both {A} and {A}?",
        "What kinds of {C} are talked about?",
        "What types of {C} appear in the lecture?",
        "Give me every {C} that is {A}.",
        "Which of the {C} are {A}?",
        "List the {C} that the speaker calls {A}.",
        "What {A} {C} were mentioned?",
        "Enumerate the {C} in this lecture.",
        "Which things in the video are {A}?",
        "How many {C} are mentioned?",
        "Are there any {A} {C} mentioned?",
        "Which {C} have the property of being {A}?",
        "Show all {C} from the lecture.",
        "What examples of {C} are given?",
        "Which {C} does the speaker use as examples?",
    ],
    Route.CONTENT: [
        "What is {E}?",
        "Explain {E}.",
        "How does {E} work?",
        "Why is {E} important?",
        "What is the difference between {E} and {E}?",
        "Which is better, {E} or {E}?",
        "When should we use {E}?",
        "Give an example of {E}.",
        "How is {E} calculated?",
        "Why does {E} fail in some cases?",
        "What problem does {E} solve?",
        "What is the main idea of the lecture?",
        "Summarize the explanation of {E}.",
        "What analogy is used for {E}?",
        "How are {E} and {E} related?",
        "What are the advantages of {E}?",
        "Can you explain the intuition behind {E}?",
        "What does the lecturer conclude about {E}?",
        "What formula is used for {E}?",
        "Why does the speaker say {E} is like {E}?",
        "What happens if {E} is too large?",
        "What is the purpose of {E} in training?",
    ],
}

# Sample terms for the unmasked rendering (several domains, never an eval video's).
SAMPLE_ENTITIES = [
    "binary search", "the TCP handshake", "photosynthesis", "recursion", "the French Revolution",
    "supply and demand", "a hash table", "dropout", "the Krebs cycle", "Newton's second law",
    "quicksort", "inflation", "attention", "mitosis", "the Fourier transform",
]
SAMPLE_CATEGORIES = [
    "sorting algorithms", "data structures", "fruits", "activation functions", "protocols",
    "economic policies", "organelles", "loss functions",
]
SAMPLE_ATTRIBUTES = ["fast", "stable", "red", "non-linear", "cheap", "reliable", "sweet", "differentiable"]

_SLOT = re.compile(r"\{([ECA])\}")


def render(template: str, masked: bool, offset: int = 0) -> str:
    """Fill one template. Properties are never masked (live questions keep them too)."""
    pools = {
        "E": itertools.islice(itertools.cycle(SAMPLE_ENTITIES), offset, None),
        "C": itertools.islice(itertools.cycle(SAMPLE_CATEGORIES), offset, None),
        "A": itertools.islice(itertools.cycle(SAMPLE_ATTRIBUTES), offset, None),
    }

    def fill(match: re.Match) -> str:
        slot = match.group(1)
        if masked and slot == "E":
            return PLACEHOLDER
        if masked and slot == "C":
            return CATEGORY_PLACEHOLDER
        return next(pools[slot])

    return _SLOT.sub(fill, template)


def training_examples(masked: bool) -> list[tuple[str, Route]]:
    """(question, route) pairs. Unmasked templates are rendered with 2 fillings each."""
    pairs: list[tuple[str, Route]] = []
    for route, templates in TEMPLATES.items():
        for i, template in enumerate(templates):
            fillings = [render(template, True)] if masked else [render(template, False, i), render(template, False, i + 7)]
            pairs.extend((text, route) for text in dict.fromkeys(fillings))
    return pairs
