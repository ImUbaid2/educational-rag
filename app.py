"""CLI and Streamlit entry point for the educational RAG application."""

from __future__ import annotations

from dataclasses import replace
from html import escape
import tempfile
from pathlib import Path
from typing import Any

import streamlit as st
from streamlit.runtime import exists as streamlit_runtime_exists

from ingest import ingest_paths
from rag_project.config import Settings, configure_logging, load_settings
from rag_project.errors import ProviderApiError
from rag_project.rag import RagPipeline
from rag_project.vector_store import VectorStore


EMBEDDING_MODELS = {
    "Mistral Embed": "mistral-embed",
}

CHAT_MODELS = {
    "Fast and low cost": "mistral-small-latest",
    "Balanced reasoning": "mistral-medium-latest",
    "Most capable": "mistral-large-latest",
}

EXAMPLE_QUESTIONS = [
    "Summarize this document.",
    "What are the main findings?",
    "List the action items.",
    "What risks or limitations are mentioned?",
    "Compare the most important sections.",
]


def run_cli() -> None:
    """Run a simple terminal chat loop."""

    settings = load_settings(require_api_key=True)
    configure_logging(settings.log_level)
    pipeline = RagPipeline(settings)

    print("RAG Assistant")
    print("Type a question and press Enter. Type 'exit' to quit.")
    while True:
        sources = pipeline.vector_store.source_summary()
        if sources:
            print("\nIndexed documents:")
            for index, source in enumerate(sources, start=1):
                print(f"{index}. {source['file_name']} ({source['chunks']} chunks)")
        else:
            print("\nNo documents have been indexed yet. Ingest documents before asking questions.")

        question = input("\nQuestion: ").strip()
        if question.lower() in {"exit", "quit"}:
            break

        selected_source = _select_cli_source(sources)
        result = pipeline.answer(question, source=selected_source)
        print(f"\nAnswer:\n{result.answer}")
        if result.sources:
            print("\nSources:")
            for source in result.sources:
                file_name = source.metadata.get("file_name", "unknown")
                chunk_index = source.metadata.get("chunk_index", "unknown")
                print(f"- {file_name}, chunk {chunk_index}")


def run_streamlit() -> None:
    """Run the Streamlit web interface."""

    st.set_page_config(page_title="Knowledge Base RAG Assistant", layout="wide")
    _apply_streamlit_style()

    try:
        base_settings = load_settings(require_api_key=True)
        configure_logging(base_settings.log_level)
    except Exception as exc:
        st.error(str(exc))
        st.stop()

    _initialize_state(base_settings)
    runtime_settings = replace(
        base_settings,
        embedding_model=st.session_state.embedding_model,
        chat_model=st.session_state.chat_model,
        top_k=st.session_state.top_k,
    )
    vector_store = VectorStore(runtime_settings.chroma_persist_dir, runtime_settings.chroma_collection)

    _render_header(runtime_settings, vector_store.count())

    knowledge_tab, embedding_tab, chat_tab, ask_tab = st.tabs(
        ["Knowledge Base", "Embedding Model", "Chat Model", "Ask Documents"]
    )

    with knowledge_tab:
        _render_knowledge_base(runtime_settings, vector_store)

    with embedding_tab:
        _render_embedding_settings(base_settings.embedding_model)

    with chat_tab:
        _render_chat_settings(base_settings.chat_model)

    with ask_tab:
        _render_question_answering(runtime_settings, vector_store)


def _initialize_state(settings: Settings) -> None:
    """Initialize Streamlit session state for UI-controlled settings."""

    st.session_state.setdefault("embedding_model", settings.embedding_model)
    st.session_state.setdefault("chat_model", settings.chat_model)
    st.session_state.setdefault("top_k", settings.top_k)
    st.session_state.setdefault("embedding_choice", _label_for_model(EMBEDDING_MODELS, settings.embedding_model))
    st.session_state.setdefault("chat_choice", _label_for_model(CHAT_MODELS, settings.chat_model))
    st.session_state.setdefault("custom_embedding_model", settings.embedding_model)
    st.session_state.setdefault("custom_chat_model", settings.chat_model)


def _apply_streamlit_style() -> None:
    """Add a polished but lightweight visual layer to Streamlit."""

    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(20, 184, 166, 0.16), transparent 28rem),
                linear-gradient(180deg, #f8fafc 0%, #eef2f7 100%);
        }
        div[data-testid="stSidebar"] {
            display: none;
        }
        .main .block-container {
            max-width: 1180px;
            padding-top: 2rem;
        }
        .hero {
            background: linear-gradient(135deg, #0f172a 0%, #164e63 58%, #0f766e 100%);
            border-radius: 16px;
            color: white;
            padding: 30px;
            margin-bottom: 22px;
            box-shadow: 0 18px 45px rgba(15, 23, 42, 0.20);
        }
        .hero h1 {
            font-size: 2.25rem;
            line-height: 1.15;
            margin: 0 0 10px;
            letter-spacing: 0;
        }
        .hero p {
            color: #dbeafe;
            font-size: 1rem;
            margin: 0;
            max-width: 780px;
        }
        .metric-card {
            background: rgba(255, 255, 255, 0.94);
            border: 1px solid #d8e0ea;
            border-radius: 12px;
            padding: 18px;
            min-height: 106px;
            box-shadow: 0 10px 30px rgba(15, 23, 42, 0.07);
        }
        .metric-label {
            color: #64748b;
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .metric-value {
            color: #0f172a;
            font-size: 1.24rem;
            font-weight: 700;
            margin-top: 7px;
            overflow-wrap: anywhere;
        }
        .hint-box {
            background: #ecfeff;
            border: 1px solid #a5f3fc;
            border-radius: 12px;
            color: #164e63;
            padding: 14px 16px;
        }
        .step-box {
            background: rgba(255, 255, 255, 0.92);
            border: 1px solid #d8e0ea;
            border-radius: 12px;
            padding: 16px;
            margin-bottom: 10px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_header(settings: Settings, chunk_count: int) -> None:
    """Render the page header and key project stats."""

    st.markdown(
        """
        <div class="hero">
            <h1>Knowledge Base RAG Assistant</h1>
            <p>Upload documents, build embeddings, choose your Mistral models, and ask grounded questions from one tabbed workspace.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_a, col_b, col_c, col_d = st.columns(4)
    _metric_card(col_a, "Knowledge chunks", str(chunk_count))
    _metric_card(col_b, "Collection", settings.chroma_collection)
    _metric_card(col_c, "Embedding", settings.embedding_model)
    _metric_card(col_d, "Chat", settings.chat_model)


def _metric_card(column: Any, label: str, value: str) -> None:
    """Render a small HTML metric card."""

    column.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{escape(label)}</div>
            <div class="metric-value">{escape(value)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_knowledge_base(settings: Settings, vector_store: VectorStore) -> None:
    """Render document upload and knowledge base status."""

    st.subheader("Create Knowledge Base")
    st.write("Upload documents here, then create embeddings to add them to your searchable knowledge base.")

    uploaded_files = st.file_uploader(
        "Upload PDF, DOCX, TXT, MD, or CSV files",
        type=["pdf", "docx", "txt", "md", "csv"],
        accept_multiple_files=True,
    )

    col_a, col_b = st.columns([1, 2])
    with col_a:
        create_clicked = st.button("Create Embeddings", type="primary", disabled=not uploaded_files)
    with col_b:
        st.markdown(
            '<div class="hint-box">The selected embedding model is used for new uploads. If you change the embedding model later, re-ingest the documents for consistent vector search.</div>',
            unsafe_allow_html=True,
        )

    if create_clicked:
        with st.spinner("Building knowledge base..."):
            try:
                temp_paths: list[str] = []
                with tempfile.TemporaryDirectory() as temp_dir:
                    for uploaded_file in uploaded_files or []:
                        path = Path(temp_dir) / uploaded_file.name
                        path.write_bytes(uploaded_file.getbuffer())
                        temp_paths.append(str(path))
                    count = ingest_paths(temp_paths, settings=settings)
            except ProviderApiError as exc:
                st.error(str(exc))
                st.info("After editing .env, stop Streamlit with Ctrl+C and start it again with `streamlit run app.py`.")
                return
            except Exception as exc:
                st.error(f"Could not create embeddings: {exc}")
                return
            st.success(f"Knowledge base updated with {count} chunks.")
            st.rerun()

    st.divider()
    st.subheader("Knowledge Base Contents")
    sources = vector_store.source_summary()
    if not sources:
        st.info("No documents indexed yet. Upload documents and click Create Embeddings.")
        return

    st.dataframe(
        sources,
        column_config={
            "file_name": "File",
            "file_type": "Type",
            "chunks": "Chunks",
            "source": "Source path",
        },
        hide_index=True,
        use_container_width=True,
    )


def _render_embedding_settings(default_model: str) -> None:
    """Render embedding model controls."""

    st.subheader("Embedding Model")
    st.write("Embeddings convert document chunks into vectors so ChromaDB can search them by meaning.")

    choices = list(EMBEDDING_MODELS) + ["Custom model"]
    selected = st.radio(
        "Select embedding model",
        choices,
        horizontal=True,
        key="embedding_choice",
    )

    if selected == "Custom model":
        custom_model = st.text_input(
            "Custom embedding model id",
            key="custom_embedding_model",
            help="Use this when Mistral adds another embedding model that your account supports.",
        )
        st.session_state.embedding_model = custom_model.strip() or default_model
    else:
        st.session_state.embedding_model = EMBEDDING_MODELS[selected]
        st.session_state.custom_embedding_model = st.session_state.embedding_model

    st.markdown(
        f"""
        <div class="step-box">
            <strong>Current embedding model:</strong> {escape(st.session_state.embedding_model)}<br>
            <strong>Default from .env:</strong> {escape(default_model)}
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("Changing this affects new embeddings. Existing vectors should be rebuilt with the same model.")


def _render_chat_settings(default_model: str) -> None:
    """Render chat model and retrieval controls."""

    st.subheader("Chat Model")
    st.write("The chat model reads retrieved context and writes the final answer.")

    choices = list(CHAT_MODELS) + ["Custom model"]
    selected = st.selectbox("Select chat model", choices, key="chat_choice")

    if selected == "Custom model":
        custom_model = st.text_input(
            "Custom chat model id",
            key="custom_chat_model",
            help="Paste another Mistral chat model id if your account supports it.",
        )
        st.session_state.chat_model = custom_model.strip() or default_model
    else:
        st.session_state.chat_model = CHAT_MODELS[selected]
        st.session_state.custom_chat_model = st.session_state.chat_model

    st.slider(
        "Number of source chunks to retrieve",
        min_value=1,
        max_value=10,
        key="top_k",
        help="Higher values provide more context but can make answers slower.",
    )

    st.markdown(
        f"""
        <div class="step-box">
            <strong>Current chat model:</strong> {escape(st.session_state.chat_model)}<br>
            <strong>Default from .env:</strong> {escape(default_model)}<br>
            <strong>Retrieved chunks:</strong> {st.session_state.top_k}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_question_answering(settings: Settings, vector_store: VectorStore) -> None:
    """Render the question-answering interface."""

    st.subheader("Ask Documents")
    st.write("Choose the document first, then ask a question. Retrieval is limited to that document.")

    sources = vector_store.source_summary()
    if not sources:
        st.info("No documents indexed yet. Upload documents in the Knowledge Base tab first.")
        return

    source_options = {
        _source_option_label(index, source): str(source["source"])
        for index, source in enumerate(sources, start=1)
    }
    selected_source_label = st.selectbox("Which document is this question about?", list(source_options))
    selected_source = source_options[selected_source_label]

    selected_example = st.selectbox("Example questions", ["Write my own question"] + EXAMPLE_QUESTIONS)
    default_question = "" if selected_example == "Write my own question" else selected_example
    question = st.text_area("Question", value=default_question, height=120)

    ask_clicked = st.button("Ask Selected Document", type="primary", disabled=not question.strip())
    if not ask_clicked:
        return

    with st.spinner("Retrieving context and generating an answer..."):
        try:
            pipeline = RagPipeline(settings)
            result = pipeline.answer(question, source=selected_source)
        except ProviderApiError as exc:
            st.error(str(exc))
            st.info("After editing .env, stop Streamlit with Ctrl+C and start it again with `streamlit run app.py`.")
            return
        except Exception as exc:
            st.error(f"Could not answer the question: {exc}")
            return

    st.subheader("Answer")
    st.write(result.answer)

    if not result.sources:
        return

    st.subheader("Sources")
    for index, source in enumerate(result.sources, start=1):
        file_name = source.metadata.get("file_name", "unknown")
        chunk_index = source.metadata.get("chunk_index", "unknown")
        distance = "unknown" if source.distance is None else f"{source.distance:.4f}"
        with st.expander(f"{index}. {file_name} - chunk {chunk_index} - distance {distance}"):
            st.write(source.text)


def _source_option_label(index: int, source: dict[str, Any]) -> str:
    """Build a readable numbered source option for the UI."""

    file_name = str(source.get("file_name", "unknown"))
    chunks = source.get("chunks", 0)
    return f"{index}. {file_name} ({chunks} chunks)"


def _select_cli_source(sources: list[dict[str, Any]]) -> str | None:
    """Ask the CLI user which indexed document the question targets."""

    if not sources:
        return None
    while True:
        selected = input("Document number for this question: ").strip()
        try:
            index = int(selected)
        except ValueError:
            print("Enter one of the document numbers shown above.")
            continue
        if 1 <= index <= len(sources):
            return str(sources[index - 1]["source"])
        print("Enter one of the document numbers shown above.")


def _label_for_model(options: dict[str, str], model: str) -> str:
    """Return the UI label for a model id, or Custom model."""

    for label, value in options.items():
        if value == model:
            return label
    return "Custom model"


if __name__ == "__main__":
    if streamlit_runtime_exists():
        run_streamlit()
    else:
        run_cli()
