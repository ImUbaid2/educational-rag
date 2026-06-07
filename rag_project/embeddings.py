"""Mistral embedding client wrapper."""

from __future__ import annotations

import logging

from mistralai import Mistral

from rag_project.errors import ProviderApiError


logger = logging.getLogger(__name__)


class EmbeddingService:
    """Creates vector embeddings for text using Mistral."""

    def __init__(self, api_key: str, model: str) -> None:
        self.client = Mistral(api_key=api_key)
        self.model = model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts."""

        if not texts:
            return []

        logger.info("Creating embeddings for %s chunks", len(texts))
        try:
            response = self.client.embeddings.create(model=self.model, inputs=texts)
        except Exception as exc:
            raise ProviderApiError(_friendly_mistral_error(exc)) from exc
        return [item.embedding for item in response.data]


def _friendly_mistral_error(exc: Exception) -> str:
    """Convert a provider exception into a beginner-friendly message."""

    message = str(exc)
    if "401" in message or "Unauthorized" in message:
        return (
            "Mistral rejected the API key with 401 Unauthorized. "
            "Check MISTRAL_API_KEY in your .env file, save the file, and restart Streamlit."
        )
    if "429" in message or "rate" in message.lower():
        return "Mistral rate limit reached. Wait a moment, then try again with fewer or smaller documents."
    if "model" in message.lower():
        return f"Mistral rejected the selected model '{message}'. Choose a supported model in the UI."
    return f"Mistral API request failed: {message}"
