"""Command-line document ingestion entry point."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from rag_project.chunking import chunk_documents
from rag_project.config import Settings, configure_logging, load_settings
from rag_project.document_loader import SUPPORTED_EXTENSIONS, load_document
from rag_project.embeddings import EmbeddingService
from rag_project.vector_store import VectorStore


logger = logging.getLogger(__name__)


def collect_paths(inputs: list[str]) -> list[Path]:
    """Expand files and folders into supported document paths."""

    paths: list[Path] = []
    for value in inputs:
        path = Path(value)
        if path.is_dir():
            paths.extend(
                item for item in path.rglob("*") if item.is_file() and item.suffix.lower() in SUPPORTED_EXTENSIONS
            )
        elif path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            paths.append(path)
        else:
            logger.warning("Skipping unsupported or missing path: %s", value)
    return sorted(set(paths))


def ingest_paths(inputs: list[str], settings: Settings | None = None) -> int:
    """Load, chunk, embed, and store documents."""

    settings = settings or load_settings(require_api_key=True)
    configure_logging(settings.log_level)

    paths = collect_paths(inputs)
    if not paths:
        raise RuntimeError("No supported documents found to ingest.")

    documents = [load_document(path) for path in paths]
    chunks = chunk_documents(documents, settings.chunk_size, settings.chunk_overlap)

    embedding_service = EmbeddingService(settings.mistral_api_key, settings.embedding_model)
    embeddings = embedding_service.embed_texts([chunk.text for chunk in chunks])

    vector_store = VectorStore(settings.chroma_persist_dir, settings.chroma_collection)
    vector_store.add_chunks(chunks, embeddings)

    logger.info("Ingestion complete. Collection now contains %s chunks.", vector_store.count())
    return len(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest documents into the RAG vector store.")
    parser.add_argument("paths", nargs="+", help="Files or folders to ingest.")
    args = parser.parse_args()
    count = ingest_paths(args.paths)
    print(f"Indexed {count} chunks.")


if __name__ == "__main__":
    main()
