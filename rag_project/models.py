"""Shared data models used across the RAG pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Document:
    """A loaded source document."""

    text: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class Chunk:
    """A searchable text chunk with source metadata."""

    id: str
    text: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk returned by vector search."""

    text: str
    metadata: dict[str, Any]
    distance: float | None


@dataclass(frozen=True)
class RagAnswer:
    """Final answer and supporting sources."""

    answer: str
    sources: list[RetrievedChunk]
