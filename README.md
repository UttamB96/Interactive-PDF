# PDF Question-Answering System with RAG

A complete RAG (Retrieval-Augmented Generation) pipeline for querying multiple PDF documents using local Dolphin-Llama3:8b via Ollama.

## Features

- ✅ Multi-PDF support
- ✅ Smart text chunking with overlap
- ✅ Semantic search using ChromaDB
- ✅ Text preprocessing (header/footer removal)
- ✅ Embeddings via latterworks/ollama-encoding
- ✅ Interactive Q&A session
- ✅ Source citation with page numbers

## Installation

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Ensure Ollama is running with dolphin-llama3:8b locally:

```bash
ollama serve
ollama pull dolphin-llama3:8b
```

## Note:

You would need a Hugging Face auth token with Inference and Endpoint privileges to use the dolphin-llama3 embedding model in the `embedder.py` file.

## Usage

```bash
python main.py document1.pdf document2.pdf document3.pdf
```

Then ask questions interactively:

```
🤔 Your question: What are the main findings?
💭 Thinking...

📝 Answer:
[AI response here]

Sources:
- document1.pdf (pages: 3, 5, 7)
- document2.pdf (pages: 12)
```

Type `quit` to exit.

## Architecture

- **pdf_extractor.py**: Extract and clean text from PDFs
- **chunker.py**: Split documents into semantic chunks with overlap
- **embedder.py**: Generate embeddings using HuggingFace model
- **vector_store.py**: Manage ChromaDB for semantic search
- **llm_client.py**: Interface with Ollama API
- **main.py**: Orchestrate the complete pipeline

## Configuration

Edit `main.py` to adjust:

- `chunk_size=500`: Words per chunk
- `overlap=50`: Overlap between chunks
- `n_context=5`: Number of chunks to retrieve per query
- `ollama_model="dolphin-llama"`: Model name

## Notes

- First run downloads the embedding model (~500MB)
- Vector DB is recreated each session
- 4K context window optimized chunking
