"""Build small synthetic transcripts for tests (no audio, no ASR)."""

from core.transcript import Segment, Transcript, Word


def make_transcript(
    sentences: list[str],
    source: str = "test://video",
    word_seconds: float = 0.4,
    pause_seconds: float = 0.5,
) -> Transcript:
    """Each sentence becomes one segment; each word gets consecutive timestamps."""
    segments: list[Segment] = []
    t = 0.0
    for i, sentence in enumerate(sentences):
        words = []
        for token in sentence.split():
            words.append(Word(text=token, start=round(t, 3), end=round(t + word_seconds, 3)))
            t += word_seconds
        segments.append(
            Segment(id=i, text=sentence, start=words[0].start, end=words[-1].end, words=words)
        )
        t += pause_seconds
    return Transcript(
        source=source,
        engine="whisper",
        model="test",
        language="en",
        timing="word",
        duration=round(t, 3),
        segments=segments,
    )


def make_coarse_transcript(texts: list[str], source: str = "test://coarse") -> Transcript:
    """Sarvam-style transcript: 25s segments, no words."""
    segments = [
        Segment(id=i, text=text, start=i * 25.0, end=(i + 1) * 25.0) for i, text in enumerate(texts)
    ]
    return Transcript(
        source=source,
        engine="sarvam",
        model="test",
        language="en",
        timing="coarse",
        duration=len(texts) * 25.0,
        segments=segments,
    )


LECTURE_SENTENCES = [
    "Today we compare convolutional neural networks with recurrent neural networks.",
    "A CNN applies learned filters over local regions of an image.",
    "Pooling layers reduce the spatial size and keep the strongest activations.",
    "An RNN instead processes a sequence one step at a time.",
    "It keeps a hidden state that carries information from earlier steps.",
    "Training an RNN uses backpropagation through time.",
    "Long sequences cause vanishing gradients in a plain RNN.",
    "LSTM cells add gates that decide what to remember and what to forget.",
    "After comparing CNN and RNN we move on to attention.",
    "Attention lets the model look at every position of the input directly.",
    "Transformers are built entirely from attention and feed forward layers.",
    "So the CNN is good for images and the RNN for sequences.",
]
