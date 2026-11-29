from core.graph.alignment import align_mentions
from core.graph.canonicalize import canonicalize
from core.graph.schema import ExtractedEntity, WindowExtraction
from core.graph.text_norm import label_key, normalize_label, squash
from tests.helpers import make_transcript


def _words(sentence: str):
    return make_transcript([sentence]).all_words()


def _spans(words, matches):
    return [(m.entity_key, " ".join(w.text for w in words[m.word_start:m.word_end])) for m in matches]


def test_normalisation():
    assert squash("TF-IDF,") == "tfidf"
    assert normalize_label("Neural Networks") == "neural network"
    assert normalize_label("Strawberries") == "strawberry"
    assert normalize_label("bias") == "bias"
    assert label_key("Convolutional Neural Networks") == label_key("convolutional neural network")


def test_matches_ignore_case_punctuation_and_hyphens():
    words = _words("Ranking used tfidf, then TF IDF again, and finally BM25.")
    matches = align_mentions(words, 0, len(words), {"tfidf": ["TF-IDF"], "bm25": ["bm25"]})
    assert _spans(words, matches) == [
        ("tfidf", "tfidf,"), ("tfidf", "TF IDF"), ("bm25", "BM25."),
    ]


def test_plural_and_multiword_mentions():
    words = _words("We compare CNNs with convolutional neural networks and one strawberries example.")
    matches = align_mentions(
        words, 0, len(words),
        {"cnn": ["CNN", "convolutional neural network"], "strawberry": ["strawberry"]},
    )
    assert _spans(words, matches) == [
        ("cnn", "CNNs"), ("cnn", "convolutional neural networks"), ("strawberry", "strawberries"),
    ]


def test_longest_match_wins_over_nested_mention():
    words = _words("A convolutional neural network is a kind of neural network.")
    matches = align_mentions(
        words, 0, len(words),
        {"cnn": ["convolutional neural network"], "nn": ["neural network"]},
    )
    assert _spans(words, matches) == [
        ("cnn", "convolutional neural network"), ("nn", "neural network."),
    ]


def test_only_searches_inside_window_and_returns_global_indices():
    words = make_transcript(["RNN one.", "RNN two.", "RNN three."]).all_words()
    matches = align_mentions(words, 2, 4, {"rnn": ["RNN"]})
    assert [m.word_start for m in matches] == [2]


def test_partial_word_is_not_a_match():
    words = _words("The cannon fired.")
    assert align_mentions(words, 0, len(words), {"cnn": ["CNN"], "can": ["can"]}) == []


def test_canonicalize_merges_abbreviation_across_windows():
    w1 = WindowExtraction(entities=[ExtractedEntity(
        name="Convolutional Neural Network", mentions=["convolutional neural networks", "CNN"],
        concepts=["Neural Network Architectures"], attributes=["good for images"])])
    w2 = WindowExtraction(entities=[
        ExtractedEntity(name="CNN", mentions=["CNN", "CNNs"], attributes=["uses filters"]),
        ExtractedEntity(name="Model", mentions=["model"]),
    ])
    canon = canonicalize([w1, w2])

    assert canon.instance_key[(0, 0)] == canon.instance_key[(1, 0)]
    cnn = canon.entities[canon.instance_key[(0, 0)]]
    assert cnn.name in {"Convolutional Neural Network", "CNN"}
    assert {"CNN", "CNNs", "convolutional neural networks"} <= set(cnn.aliases)
    assert cnn.concepts == ["neural network architecture"]
    assert cnn.attributes == ["good for image", "uses filter"]
    assert canon.instance_key[(1, 1)] != canon.instance_key[(0, 0)]


def test_generic_mention_does_not_merge_entities():
    w = WindowExtraction(entities=[
        ExtractedEntity(name="Transformer", mentions=["Transformer", "model"]),
        ExtractedEntity(name="LSTM", mentions=["LSTM", "model"]),
    ])
    canon = canonicalize([w])
    assert canon.instance_key[(0, 0)] != canon.instance_key[(0, 1)]
