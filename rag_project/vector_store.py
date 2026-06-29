"""ChromaDB storage and retrieval helpers."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings

from rag_project.models import Chunk, RetrievedChunk


logger = logging.getLogger(__name__)


class VectorStore:
    """Small wrapper around a persistent ChromaDB collection."""

    def __init__(self, persist_dir: str, collection_name: str) -> None:
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(name=collection_name)

    def add_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """Store text chunks and their embeddings."""

        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings.")
        if not chunks:
            logger.info("No chunks to store.")
            return

        logger.info("Adding %s chunks to ChromaDB", len(chunks))
        self.collection.upsert(
            ids=[chunk.id for chunk in chunks],
            documents=[chunk.text for chunk in chunks],
            metadatas=[_clean_metadata(chunk.metadata) for chunk in chunks],
            embeddings=embeddings,
        )

    def query(
        self,
        query_embedding: list[float],
        top_k: int,
        source: str | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve the most relevant chunks for a query embedding."""

        query_args: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": top_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if source:
            query_args["where"] = {"source": source}
        result = self.collection.query(**query_args)

        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        return [
            RetrievedChunk(text=text, metadata=metadata or {}, distance=distance)
            for text, metadata, distance in zip(documents, metadatas, distances)
        ]

    def count(self) -> int:
        """Return the number of chunks stored in the collection."""

        return self.collection.count()

    def source_summary(self) -> list[dict[str, Any]]:
        """Return a compact summary of indexed source files."""

        result = self.collection.get(include=["metadatas"])
        summary: dict[str, dict[str, Any]] = {}

        for metadata in result.get("metadatas", []):
            if not metadata:
                continue
            source = str(metadata.get("source", "unknown"))
            item = summary.setdefault(
                source,
                {
                    "file_name": str(metadata.get("file_name", source)),
                    "file_type": str(metadata.get("file_type", "unknown")),
                    "chunks": 0,
                    "source": source,
                },
            )
            item["chunks"] += 1

        return sorted(summary.values(), key=lambda item: str(item["file_name"]).lower())


def _clean_metadata(metadata: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """Chroma metadata values must be simple scalar types."""

    clean: dict[str, str | int | float | bool] = {}
    for key, value in metadata.items():
        if isinstance(value, (str, int, float, bool)):
            clean[key] = value
        else:
            clean[key] = str(value)
    return clean
