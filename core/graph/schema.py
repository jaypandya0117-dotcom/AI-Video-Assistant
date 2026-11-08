"""Graph schema v1.1 (locked, see CLAUDE.md) and the LLM extraction output models."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field

GRAPH_SCHEMA_VERSION = "1.1"


class NodeType(StrEnum):
    OCCURRENCE = "Occurrence"
    CANONICAL_ENTITY = "CanonicalEntity"
    CONCEPT = "Concept"
    ATTRIBUTE = "Attribute"
    CHUNK = "Chunk"


class EdgeType(StrEnum):
    INSTANCE_OF = "INSTANCE_OF"  # Occurrence -> CanonicalEntity
    MENTIONED_IN = "MENTIONED_IN"  # Occurrence -> Chunk
    FOLLOWED_BY = "FOLLOWED_BY"  # Occurrence -> next Occurrence in time
    # Occurrence <-> CanonicalEntity in the same chunk. Symmetric: stored once as
    # Occurrence -> CanonicalEntity and read in both directions.
    CO_OCCURS_WITH = "CO_OCCURS_WITH"
    IS_A = "IS_A"  # CanonicalEntity -> Concept
    HAS_PROPERTY = "HAS_PROPERTY"  # CanonicalEntity -> Attribute


# ---------------------------------------------------------------------------
# Node payloads (stored as node attributes, plus `type`)
# ---------------------------------------------------------------------------
class OccurrenceNode(BaseModel):
    entity_id: str
    surface: str  # the words as spoken, e.g. "CNNs"
    start: float  # seconds, from the first word's own Whisper timestamp
    end: float
    word_start: int  # range into transcript.all_words(): [word_start, word_end)
    word_end: int


class CanonicalEntityNode(BaseModel):
    name: str
    aliases: list[str]


class ConceptNode(BaseModel):
    name: str


class AttributeNode(BaseModel):
    name: str


class ChunkNode(BaseModel):
    chunk_id: str
    index: int
    text: str
    start: float
    end: float
    word_start: int | None
    word_end: int | None


def occurrence_id(word_start: int) -> str:
    return f"occ:{word_start}"


def entity_id(key: str) -> str:
    return f"ent:{key}"


def concept_id(label: str) -> str:
    return f"concept:{label.replace(' ', '_')}"


def attribute_id(label: str) -> str:
    return f"attr:{label.replace(' ', '_')}"


def chunk_node_id(chunk_id: str) -> str:
    return f"chunk:{chunk_id}"


# ---------------------------------------------------------------------------
# LLM extraction output (one per transcript window)
# ---------------------------------------------------------------------------
class ExtractedEntity(BaseModel):
    name: str = Field(
        description="Full canonical name of the entity, expanding an abbreviation when "
        "the text makes it clear, e.g. 'Convolutional Neural Network'."
    )
    mentions: list[str] = Field(
        default_factory=list,
        description="Every distinct way this entity is referred to in the text, copied "
        "verbatim (abbreviations, plurals, full forms), e.g. ['CNN', 'CNNs', "
        "'convolutional neural network']. No pronouns.",
    )
    concepts: list[str] = Field(
        default_factory=list,
        description="0-3 categories the entity belongs to, as stated or clearly implied "
        "in the text: singular, lowercase, 1-3 words, e.g. 'neural network architecture', "
        "'ranking function', 'fruit'.",
    )
    attributes: list[str] = Field(
        default_factory=list,
        description="0-5 properties the lecturer attributes to the entity in this text: "
        "lowercase, 1-3 words, e.g. 'red', 'sweet', 'keyword based', 'fast'.",
    )


class WindowExtraction(BaseModel):
    entities: list[ExtractedEntity] = Field(
        default_factory=list,
        description="Specific things the lecture talks about in this text.",
    )
