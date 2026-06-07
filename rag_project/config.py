"""Application configuration loaded from environment variables."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

from dotenv import load_dotenv


load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Runtime settings for ingestion, retrieval, and generation."""

    mistral_api_key: str
    chroma_collection: str = "pdf_rag_demo"
    chroma_persist_dir: str = "storage/chroma"
    top_k: int = 5
    chunk_size: int = 800
    chunk_overlap: int = 120
    embedding_model: str = "mistral-embed"
    chat_model: str = "mistral-small-latest"
    log_level: str = "INFO"


def _int_from_env(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer. Received: {value}") from exc


def load_settings(require_api_key: bool = True) -> Settings:
    """Load settings from `.env` and process environment variables."""

    api_key = os.getenv("MISTRAL_API_KEY", "").strip()
    if require_api_key and not api_key:
        raise RuntimeError("MISTRAL_API_KEY not found. Create a .env file from .env.example.")

    return Settings(
        mistral_api_key=api_key,
        chroma_collection=os.getenv("CHROMA_COLLECTION", "pdf_rag_demo"),
        chroma_persist_dir=os.getenv("CHROMA_PERSIST_DIR", "storage/chroma"),
        top_k=_int_from_env("TOP_K", 5),
        chunk_size=_int_from_env("CHUNK_SIZE", 800),
        chunk_overlap=_int_from_env("CHUNK_OVERLAP", 120),
        embedding_model=os.getenv("MISTRAL_EMBEDDING_MODEL", "mistral-embed"),
        chat_model=os.getenv("MISTRAL_CHAT_MODEL", "mistral-small-latest"),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
    )


def configure_logging(level: str = "INFO") -> None:
    """Configure consistent console and file logging."""

    os.makedirs("logs", exist_ok=True)
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler("logs/app.log", encoding="utf-8"),
        ],
    )
