# Educational RAG Project With Mistral

This is a beginner-friendly Retrieval-Augmented Generation (RAG) project. It shows how to load documents, split them into chunks, create embeddings, store those embeddings in ChromaDB, retrieve relevant context, and ask a Mistral model to answer with sources.

Mistral is used as the model provider. The default models are:

- Embeddings: `mistral-embed`
- Chat: `mistral-small-latest`

Mistral offers free-tier access depending on your account and current provider limits. Check your Mistral dashboard for the latest limits before using large documents.

## What Is RAG?

RAG means Retrieval-Augmented Generation.

A normal chatbot answers from model knowledge only. A RAG app first searches your own documents, then sends the most relevant document chunks to the model. This makes answers more grounded and easier to verify.

## How This Project Works

1. Load PDF, DOCX, TXT, Markdown, or CSV documents.
2. Split each document into overlapping chunks.
3. Create embeddings with Mistral.
4. Store vectors and metadata in ChromaDB.
5. Retrieve the most relevant chunks for a user question.
6. Build a prompt with the retrieved context.
7. Generate an answer using a Mistral chat model.

## Architecture Diagram

```text
Documents
    |
    v
Document Loader
    |
    v
Chunking
    |
    v
Mistral Embedding API
    |
    v
ChromaDB Vector Store
    |
    v
Retriever
    |
    v
Prompt Builder
    |
    v
Mistral Chat Model
    |
    v
Answer + Sources
```

## Folder Structure

```text
rag_project/
|-- app.py
|-- ingest.py
|-- requirements.txt
|-- README.md
|-- .env.example
|-- setup.sh
|-- setup.bat
|-- PRD.txt
|-- logs/
|   `-- .gitkeep
|-- sample_documents/
|   `-- README.md
|-- storage/
|   `-- .gitkeep
`-- rag_project/
    |-- __init__.py
    |-- chunking.py
    |-- config.py
    |-- document_loader.py
    |-- embeddings.py
    |-- models.py
    |-- prompts.py
    |-- rag.py
    `-- vector_store.py
```

## Component Guide

- `app.py`: Runs the CLI app and Streamlit web app.
- `ingest.py`: Loads documents, chunks them, embeds them, and stores them.
- `rag_project/config.py`: Loads `.env` settings and configures logging.
- `rag_project/document_loader.py`: Extracts text from PDF, DOCX, TXT, MD, and CSV files.
- `rag_project/chunking.py`: Splits text into token-based chunks.
- `rag_project/embeddings.py`: Creates embeddings with Mistral.
- `rag_project/vector_store.py`: Stores and searches vectors with ChromaDB.
- `rag_project/prompts.py`: Builds the prompt sent to the chat model.
- `rag_project/rag.py`: Runs the full question-answering pipeline.
- `rag_project/models.py`: Contains simple shared dataclasses.
- `sample_documents/`: Put your test documents here.
- `storage/`: ChromaDB stores local vector data here.
- `logs/`: Runtime logs are written here.

## Step-By-Step Setup

### Required Python Version

Use Python 3.12 for this project.

Python 3.14 is too new for some native packages used by ChromaDB and tokenization libraries. If you use Python 3.14, dependency installation can fail while building `tiktoken` or `tokenizers`.

### 1. Create A Mistral API Key

Create an API key from the Mistral dashboard:

```text
https://console.mistral.ai/
```

Keep the key private. Do not commit it to Git.

### 2. Create A Virtual Environment

Windows:

```bash
py -3.12 -m venv .venv
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
.venv\Scripts\Activate.ps1
```

Mac/Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Create The `.env` File

Windows:

```bash
copy .env.example .env
```

Mac/Linux:

```bash
cp .env.example .env
```

### 5. Put Your API Key In `.env`

Open `.env` and set:

```env
MISTRAL_API_KEY=your_mistral_api_key_here
CHROMA_COLLECTION=pdf_rag_demo
CHROMA_PERSIST_DIR=storage/chroma
TOP_K=5
CHUNK_SIZE=800
CHUNK_OVERLAP=120
MISTRAL_EMBEDDING_MODEL=mistral-embed
MISTRAL_CHAT_MODEL=mistral-small-latest
LOG_LEVEL=INFO
```

### 6. Add Documents

Put one or more files into `sample_documents/`.

Supported file types:

- PDF
- DOCX
- TXT
- Markdown
- CSV

### 7. Use The Streamlit UI

```bash
streamlit run app.py
```

The UI is organized into four top tabs:

- `Knowledge Base`: Upload documents and click `Create Embeddings`.
- `Embedding Model`: Select the embedding model used for new document vectors.
- `Chat Model`: Select the answer-generation model and retrieval count.
- `Ask Documents`: Ask questions and inspect source chunks.

This is the easiest workflow for beginners.

### 8. Or Ingest Documents From The Terminal

```bash
python ingest.py sample_documents
```

This command loads files from `sample_documents/`, creates chunks, creates embeddings, and stores vectors in ChromaDB.

### 9. Ask Questions In CLI Mode

```bash
python app.py
```

Type a question, then press Enter.

## Optional Setup Scripts

Windows:

```bat
setup.bat
```

Mac/Linux:

```bash
chmod +x setup.sh
./setup.sh
```

The setup scripts create a virtual environment, install dependencies, create required folders, create `.env` if needed, and warn you if `MISTRAL_API_KEY` is empty.

## Environment Variables

- `MISTRAL_API_KEY`: Your Mistral API key. Required.
- `CHROMA_COLLECTION`: Name of the ChromaDB collection.
- `CHROMA_PERSIST_DIR`: Folder where ChromaDB stores vectors.
- `TOP_K`: Number of chunks retrieved for each question.
- `CHUNK_SIZE`: Chunk size in tokens.
- `CHUNK_OVERLAP`: Overlap between chunks in tokens.
- `MISTRAL_EMBEDDING_MODEL`: Mistral embedding model.
- `MISTRAL_CHAT_MODEL`: Mistral chat model.
- `LOG_LEVEL`: Logging level, such as `INFO` or `DEBUG`.

## Example Workflow

1. Run `streamlit run app.py`.
2. Open the `Embedding Model` tab and confirm the embedding model.
3. Open the `Chat Model` tab and select the chat model.
4. Open the `Knowledge Base` tab.
5. Upload `annual_report.pdf`.
6. Click `Create Embeddings`.
7. Open the `Ask Documents` tab.
8. Ask: `What are the main findings?`
9. ChromaDB retrieves relevant chunks.
10. Mistral generates an answer from the retrieved context.
11. The app shows the answer and source chunks.

## Sample Questions

- Summarize this document.
- What are the main findings?
- What limitations are discussed?
- Compare sections 2 and 4.
- What are the key recommendations?
- Which dates or deadlines are mentioned?
- Who are the main people or organizations involved?
- What risks does the document describe?
- What assumptions does the document make?
- List the action items in bullet points.

## Troubleshooting

### Missing API Key

Error:

```text
MISTRAL_API_KEY not found
```

Solution: create `.env` from `.env.example` and add your Mistral API key.

### Mistral 401 Unauthorized

Error:

```text
SDKError: API error occurred: Status 401 {"detail":"Unauthorized"}
```

Solution:

1. Open `.env`.
2. Make sure the key is set exactly like this:

```env
MISTRAL_API_KEY=your_real_mistral_api_key
```

3. Do not wrap the key in quotes.
4. Do not leave spaces around `=`.
5. Save `.env`.
6. Stop Streamlit with `Ctrl+C`.
7. Start it again:

```bash
streamlit run app.py
```

If the error continues, create a new API key in the Mistral console and replace the old value.

### ChromaDB Errors

If ChromaDB fails during development, delete the generated `storage/chroma/` folder and run ingestion again.

### PDF Parsing Issues

Some PDFs are scanned images and do not contain selectable text. This project does not include OCR. Use a text-based PDF or run OCR before ingestion.

### API Rate Limits

Large documents create many embedding calls. Try fewer documents, smaller files, or wait and retry.

### Import Errors

Activate the virtual environment and reinstall dependencies:

```bash
pip install -r requirements.txt
```

### Python 3.14 Build Error

Error:

```text
the configured Python interpreter version (3.14) is newer than PyO3's maximum supported version
Failed building wheel for tiktoken tokenizers
```

Solution on Windows:

```powershell
deactivate
Remove-Item -Recurse -Force .venv
py -3.12 -m venv .venv
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Future Improvements

- Qwen chat model support through a model router API
- Hybrid search with keyword and vector retrieval
- Re-ranking retrieved chunks
- Multi-query retrieval
- Agentic RAG workflows
- Web search integration
- Local embedding and chat models
- OCR for scanned PDFs
- Evaluation with RAGAS
- Docker deployment

## Learning Path For New Developers

Read the files in this order:

1. `ingest.py`
2. `rag_project/document_loader.py`
3. `rag_project/chunking.py`
4. `rag_project/embeddings.py`
5. `rag_project/vector_store.py`
6. `rag_project/rag.py`
7. `app.py`

This order follows the real data flow from document ingestion to final answer generation.
