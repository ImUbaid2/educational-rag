"""Text chunking for turning documents into embedding-ready pieces."""

from __future__ import annotations

import hashlib
from typing import Iterable

import tiktoken

from rag_project.models import Chunk, Document


def chunk_document(document: Document, chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    """Split a document into overlapping token chunks."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be zero or smaller than chunk_size.")

    encoding = tiktoken.get_encoding("cl100k_base")
    tokens = encoding.encode(document.text)
    chunks: list[Chunk] = []
    start = 0
    index = 0

    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        text = encoding.decode(tokens[start:end]).strip()
        if text:
            chunk_id = _chunk_id(document.metadata["source"], index, text)
            chunks.append(
                Chunk(
                    id=chunk_id,
                    text=text,
                    metadata={**document.metadata, "chunk_index": index},
                )
            )
        index += 1
        start += chunk_size - chunk_overlap

    return chunks


def chunk_documents(
    documents: Iterable[Document],
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    """Split many documents into chunks."""

    all_chunks: list[Chunk] = []
    for document in documents:
        all_chunks.extend(chunk_document(document, chunk_size, chunk_overlap))
    return all_chunks


def _chunk_id(source: str, index: int, text: str) -> str:
    digest = hashlib.sha256(f"{source}:{index}:{text}".encode("utf-8")).hexdigest()[:16]
    return f"{path_safe(source)}-{index}-{digest}"


def path_safe(value: str) -> str:
    """Create a short stable identifier prefix from a file path."""

    return hashlib.sha1(value.encode("utf-8")).hexdigest()[:10]
