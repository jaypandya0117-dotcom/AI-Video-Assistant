"""LLM entity extraction over transcript windows (structured output)."""

from __future__ import annotations

from typing import Protocol

from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate

from core.graph.schema import WindowExtraction
from core.llm import get_chat_model

# Bump when the prompt or output model changes; cached extractions are then redone.
EXTRACTION_PROMPT_VERSION = "v1"
MAX_EXTRACTION_ATTEMPTS = 3

SYSTEM_PROMPT = """You build a knowledge index of a lecture from its transcript.
Given one segment of the transcript, list the entities it talks about.

Entities are specific things the lecturer discusses: technical terms, algorithms,
models, methods, data structures, tools, datasets, named people, and concrete
example items (for example 'apple' in a lecture about fruit). Skip generic words
(thing, example, people, video, today) and pronouns.

For each entity give:
- name: its full canonical name. Expand an abbreviation only when the segment
  makes the expansion clear.
- mentions: every distinct phrase in the segment that refers to it, copied exactly
  as written (abbreviations, plurals, full forms). Each mention must appear verbatim
  in the segment.
- concepts: categories it belongs to (IS-A), as stated or clearly implied.
  Singular, lowercase, 1-3 words.
- attributes: properties the lecturer gives it in this segment. Lowercase,
  1-3 words, adjectives or short phrases.

Use only information from the segment. The transcript comes from speech
recognition, so expect missing punctuation and occasional misheard words."""


class EntityExtractor(Protocol):
    model_name: str

    def extract(self, text: str) -> WindowExtraction: ...


class LLMEntityExtractor:
    """Calls the configured chat model with structured output."""

    def __init__(self, llm: BaseChatModel | None = None) -> None:
        llm = llm or get_chat_model(temperature=0.0)
        self.model_name: str = getattr(llm, "model", None) or getattr(llm, "model_name", "unknown")
        prompt = ChatPromptTemplate.from_messages(
            [("system", SYSTEM_PROMPT), ("human", "Transcript segment:\n\n{text}")]
        )
        self._chain = prompt | llm.with_structured_output(WindowExtraction)
        self._prompt, self._llm = prompt, llm
        self._fallback = None

    def _invoke_fallback(self, text: str):
        """Some models occasionally answer in prose instead of calling the output
        tool (seen with gpt-oss on Groq). JSON-schema mode constrains the output."""
        if self._fallback is None:
            self._fallback = self._prompt | self._llm.with_structured_output(WindowExtraction, method="json_schema")
        return self._fallback.invoke({"text": text})

    def extract(self, text: str) -> WindowExtraction:
        # Malformed structured output is intermittent: alternate tool calling and
        # JSON-schema mode for a few attempts before giving up.
        first_error: Exception | None = None
        for attempt in range(MAX_EXTRACTION_ATTEMPTS):
            try:
                result = (self._chain.invoke({"text": text}) if attempt % 2 == 0
                          else self._invoke_fallback(text))
                break
            except Exception as e:
                first_error = first_error or e
        else:
            raise first_error
        if result is None:
            return WindowExtraction()
        if isinstance(result, WindowExtraction):
            return result
        return WindowExtraction.model_validate(result)
