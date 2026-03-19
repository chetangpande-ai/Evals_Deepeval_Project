# RAG POC with LangChain, Groq, DeepEval

## Overview
A modular Retrieval-Augmented Generation (RAG) pipeline using LangChain (Groq LLM), Chroma vector DB, and DeepEval for evaluation.

## Structure
- `llm/` — Groq LLM wrapper
- `rag/` — RAG pipeline (document loading, chunking, embedding, retrieval)
- `evaluation/` — DeepEval metrics and evaluation logic
- `tests/` — Test cases for evaluation
- `config/` — Environment variable management
- `main.py` — CLI entry point

## Setup
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Set environment variables (or use `.env`):
   - `GROQ_API_KEY` (required)
   - `OPENAI_API_KEY` (required)
   - Optional: `DOC_FILE_PATH`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `EVAL_THRESHOLD`, `CHROMA_DB_DIR`

## Usage
1. Place your document in `sample.txt` or set `DOC_FILE_PATH`.
2. Run the pipeline:
   ```bash
   python main.py
   ```
3. Output includes:
   - Question
   - Model answer
   - Expected output
   - Metric scores
   - Pass/Fail

## Extensibility
- Ready for prompt testing, CI/CD, and multi-LLM support.

## License
MIT
