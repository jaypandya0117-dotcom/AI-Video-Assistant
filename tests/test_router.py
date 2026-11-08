import pytest

from core.graph.queries import GraphIndex
from core.graph.schema import ExtractedEntity, WindowExtraction
from core.graph_retriever import TemporalRelation
from core.routing.classifiers import LogRegClassifier, NearestExampleClassifier, RulesClassifier
from core.routing.examples import TEMPLATES, Route, render, training_examples
from core.routing.router import QueryRouter
from core.routing.slots import attribute_spec, temporal_spec
from core.routing.terms import find_terms
from tests.helpers import LECTURE_SENTENCES
from tests.test_graph_builder import FRUIT_EXTRACTION, FRUIT_SENTENCES, LECTURE_EXTRACTION
from tests.test_graph_queries import BagOfWordsEmbedder, _graph


@pytest.fixture(scope="module")
def lecture() -> GraphIndex:
    extraction = LECTURE_EXTRACTION.model_copy(update={"entities": [
        *LECTURE_EXTRACTION.entities,
        ExtractedEntity(name="First Hidden Neuron", mentions=["first hidden neuron"], concepts=["neuron"]),
    ]})
    return GraphIndex(_graph(LECTURE_SENTENCES, extraction))


@pytest.fixture(scope="module")
def fruit() -> GraphIndex:
    return GraphIndex(_graph(FRUIT_SENTENCES, FRUIT_EXTRACTION))


class FixedClassifier:
    """Stub that always predicts the same route."""

    uses_masking = True

    def __init__(self, route: Route, confidence: float = 0.9) -> None:
        self.name = f"fixed-{route}"
        self.route, self.confidence = route, confidence

    def classify(self, text, terms):
        return self.route, self.confidence


# ------------------------------------------------------------------ examples
def test_templates_render_masked_and_filled():
    assert render("Which {C} are {A}?", masked=True) == "Which Y are fast?"
    assert render("What was discussed after {E}?", masked=True) == "What was discussed after X?"
    assert "{" not in render("What did they explain after comparing {E} and {E}?", masked=False)
    masked = training_examples(masked=True)
    assert {r for _, r in masked} == set(Route)
    assert len(masked) == sum(len(t) for t in TEMPLATES.values())


# --------------------------------------------------------------------- terms
def test_find_terms_and_mask(lecture):
    terms = find_terms("What came after the CNNs were compared to recurrent neural networks?", lecture)
    assert [s.node_id for s in terms.of_kind("entity")] == [
        "ent:convolutionalneuralnetwork", "ent:recurrentneuralnetwork"]
    assert terms.masked() == "What came after X were compared to X?"


def test_plural_category_masks_as_y(fruit):
    assert find_terms("Which fruits are red?", fruit).masked() == "Which Y are red?"
    assert find_terms("When are apples mentioned?", fruit).masked() == "When are X mentioned?"


def test_no_graph_means_no_terms():
    assert find_terms("What came after CNN?", None).spans == []


# --------------------------------------------------------------------- slots
def test_temporal_spec_anchor_context_relation(lecture):
    spec = temporal_spec(find_terms("What was discussed after comparing CNN and RNN?", lecture), lecture)
    assert spec.anchor == "Convolutional Neural Network"
    assert spec.relation == TemporalRelation.AFTER
    assert spec.context == ["Recurrent Neural Network"]
    assert spec.ordinal is None

    spec = temporal_spec(find_terms("Before talking about LSTM, what was covered?", lecture), lecture)
    assert (spec.anchor, spec.relation) == ("LSTM", TemporalRelation.BEFORE)


def test_ordinals_ignore_words_inside_entity_names(lecture):
    spec = temporal_spec(find_terms("What happens after the second mention of RNN?", lecture), lecture)
    assert (spec.anchor, spec.ordinal) == ("Recurrent Neural Network", 2)
    spec = temporal_spec(find_terms("When is the first hidden neuron discussed?", lecture), lecture)
    assert (spec.anchor, spec.ordinal) == ("First Hidden Neuron", None)
    spec = temporal_spec(find_terms("What was said the last time attention came up?", lecture), lecture)
    assert spec.ordinal == -1


def test_temporal_spec_needs_an_entity(lecture):
    assert temporal_spec(find_terms("What came after the break?", lecture), lecture) is None


def test_attribute_spec_from_labels_and_leftover_words(fruit):
    spec = attribute_spec(find_terms("Which fruits are red and sweet?", fruit), fruit)
    assert (spec.concepts, spec.attributes) == (["fruit"], ["red", "sweet"])
    # No exact label: the content words are passed on as one category.
    spec = attribute_spec(find_terms("Which citrus varieties are mentioned?", fruit), fruit)
    assert spec.concepts == ["citrus varieties"]


# --------------------------------------------------------------- classifiers
def test_rules_classifier(lecture, fruit):
    rules = RulesClassifier()
    assert rules.classify("", find_terms("What came after CNN?", lecture))[0] == Route.TEMPORAL
    assert rules.classify("", find_terms("Which fruits are sweet?", fruit))[0] == Route.ATTRIBUTE
    assert rules.classify("", find_terms("What is a CNN?", lecture))[0] == Route.CONTENT


@pytest.mark.parametrize("cls", [NearestExampleClassifier, LogRegClassifier])
def test_embedding_classifiers_fit_and_score(cls, lecture):
    clf = cls(BagOfWordsEmbedder(), masked=True)
    route, confidence = clf.classify("What was discussed after X?", find_terms("", lecture))
    assert route == Route.TEMPORAL and 0.0 <= confidence <= 1.0 + 1e-9
    assert clf.classify("Which Y are fast?", find_terms("", lecture))[0] == Route.ATTRIBUTE


# -------------------------------------------------------------------- router
def test_router_fills_spec_and_reason(lecture):
    decision = QueryRouter(FixedClassifier(Route.TEMPORAL), lecture).route("What came after CNN?")
    assert decision.route == Route.TEMPORAL
    assert decision.temporal.anchor == "Convolutional Neural Network"
    assert decision.text_classified == "What came after X?"
    assert "after 'Convolutional Neural Network'" in decision.reason


def test_infeasible_graph_route_becomes_content(lecture):
    decision = QueryRouter(FixedClassifier(Route.TEMPORAL), lecture).route("What came after lunch?")
    assert (decision.predicted, decision.route) == (Route.TEMPORAL, Route.CONTENT)
    assert decision.temporal is None and "names no entity" in decision.reason


def test_confidence_floor_and_missing_graph(lecture):
    unsure = QueryRouter(FixedClassifier(Route.TEMPORAL, 0.4), lecture, min_confidence=0.5).route("After CNN?")
    assert unsure.route == Route.CONTENT and "unsure" in unsure.reason
    no_graph = QueryRouter(FixedClassifier(Route.TEMPORAL), None).route("What came after CNN?")
    assert no_graph.route == Route.CONTENT and no_graph.reason == "no graph for this video"


def test_router_works_with_fake_attribute_graph():
    extraction = WindowExtraction(entities=[
        ExtractedEntity(name="ReLU", mentions=["ReLU"], concepts=["activation function"], attributes=["non-linear"]),
    ])
    index = GraphIndex(_graph(["ReLU is a non-linear activation function."], extraction))
    decision = QueryRouter(FixedClassifier(Route.ATTRIBUTE), index).route("Which activation functions are non-linear?")
    assert decision.route == Route.ATTRIBUTE
    assert (decision.attribute.concepts, decision.attribute.attributes) == (["activation function"], ["non linear"])


def test_property_label_does_not_hide_an_ordinal():
    extraction = WindowExtraction(entities=[
        ExtractedEntity(name="RNN", mentions=["RNN"]),
        ExtractedEntity(name="Example", mentions=["example"], attributes=["second"]),
    ])
    index = GraphIndex(_graph(["An RNN here.", "A second example.", "The RNN again."], extraction))
    spec = temporal_spec(find_terms("What happens after the second mention of RNN?", index), index)
    assert (spec.anchor, spec.ordinal) == ("RNN", 2)
