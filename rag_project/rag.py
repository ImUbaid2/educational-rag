"""High-level RAG orchestration."""

from __future__ import annotations

import logging

from mistralai import Mistral

from rag_project.config import Settings
from rag_project.embeddings import EmbeddingService
from rag_project.errors import ProviderApiError
from rag_project.models import RagAnswer
from rag_project.prompts import SYSTEM_PROMPT, build_user_prompt
from rag_project.vector_store import VectorStore


logger = logging.getLogger(__name__)


class RagPipeline:
    """Coordinates retrieval, prompt construction, and answer generation."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.embeddings = EmbeddingService(settings.mistral_api_key, settings.embedding_model)
        self.vector_store = VectorStore(settings.chroma_persist_dir, settings.chroma_collection)
        self.client = Mistral(api_key=settings.mistral_api_key)

    def answer(self, question: str, source: str | None = None) -> RagAnswer:
        """Answer a question using retrieved document context."""

        if not question.strip():
            raise ValueError("Question cannot be empty.")

        logger.info("Answering question: %s", question)
        query_embedding = self.embeddings.embed_texts([question])[0]
        sources = self.vector_store.query(query_embedding, self.settings.top_k, source=source)

        if not sources:
            if source:
                return RagAnswer(
                    answer="No matching chunks were found for the selected document.",
                    sources=[],
                )
            return RagAnswer(
                answer="No documents have been indexed yet. Ingest documents before asking questions.",
                sources=[],
            )

        try:
            response = self.client.chat.complete(
                model=self.settings.chat_model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_user_prompt(question, sources)},
                ],
                temperature=0.2,
            )
        except Exception as exc:
            raise ProviderApiError(_friendly_mistral_error(exc, self.settings.chat_model)) from exc
        answer_text = response.choices[0].message.content or ""
        return RagAnswer(answer=answer_text.strip(), sources=sources)


def _friendly_mistral_error(exc: Exception, model: str) -> str:
    """Convert a provider exception into a beginner-friendly message."""

    message = str(exc)
    if "401" in message or "Unauthorized" in message:
        return (
            "Mistral rejected the API key with 401 Unauthorized. "
            "Check MISTRAL_API_KEY in your .env file, save the file, and restart Streamlit."
        )
    if "429" in message or "rate" in message.lower():
        return "Mistral rate limit reached. Wait a moment, then try again."
    if "model" in message.lower():
        return f"Mistral rejected the selected chat model '{model}'. Choose another model."
    return f"Mistral API request failed: {message}"
