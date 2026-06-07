"""Document loading utilities for common educational RAG file types."""

from __future__ import annotations

import csv
import logging
from pathlib import Path

import fitz
import pandas as pd
from docx import Document as DocxDocument

from rag_project.models import Document


logger = logging.getLogger(__name__)


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".csv"}


def load_document(path: str | Path) -> Document:
    """Load a supported document and return plain text plus metadata."""

    source_path = Path(path)
    if not source_path.exists():
        raise FileNotFoundError(f"Document not found: {source_path}")

    extension = source_path.suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported file type '{extension}'. Supported types: {supported}")

    logger.info("Loading document: %s", source_path)

    if extension == ".pdf":
        text = _load_pdf(source_path)
    elif extension == ".docx":
        text = _load_docx(source_path)
    elif extension in {".txt", ".md"}:
        text = source_path.read_text(encoding="utf-8")
    else:
        text = _load_csv(source_path)

    cleaned_text = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    if not cleaned_text:
        raise ValueError(f"No readable text found in {source_path}")

    return Document(
        text=cleaned_text,
        metadata={
            "source": str(source_path),
            "file_name": source_path.name,
            "file_type": extension.lstrip("."),
        },
    )


def _load_pdf(path: Path) -> str:
    parts: list[str] = []
    with fitz.open(path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            page_text = page.get_text("text")
            if page_text.strip():
                parts.append(f"[Page {page_number}]\n{page_text}")
    return "\n\n".join(parts)


def _load_docx(path: Path) -> str:
    doc = DocxDocument(path)
    return "\n".join(paragraph.text for paragraph in doc.paragraphs if paragraph.text.strip())


def _load_csv(path: Path) -> str:
    try:
        frame = pd.read_csv(path)
        return frame.to_csv(index=False)
    except Exception:
        logger.warning("Pandas failed to parse CSV. Falling back to basic CSV reader.", exc_info=True)
        with path.open(newline="", encoding="utf-8") as csv_file:
            rows = csv.reader(csv_file)
            return "\n".join(" | ".join(row) for row in rows)
