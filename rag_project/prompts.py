"""Prompt construction for grounded RAG answers."""

from __future__ import annotations

from rag_project.models import RetrievedChunk


SYSTEM_PROMPT = """You are a careful RAG assistant.
Answer only from the provided context.
If the context does not contain the answer, say that the document context does not include enough information.
Always keep the answer clear and cite source file names when useful."""


def build_user_prompt(question: str, context_chunks: list[RetrievedChunk]) -> str:
    """Build a user prompt that includes retrieved document context."""

    context = "\n\n".join(
        f"Source: {chunk.metadata.get('file_name', 'unknown')} | "
        f"Chunk: {chunk.metadata.get('chunk_index', 'unknown')}\n{chunk.text}"
        for chunk in context_chunks
    )

    return f"""Context:
{context}

Question:
{question}

Answer:"""
