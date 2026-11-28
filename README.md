# Healthcare Multimodal RAG & Evaluation Pipeline

A clean, modular Python reference implementation for **Healthcare Document Intelligence** using **Retrieval-Augmented Generation (RAG)**, multi-vector retrieval, reranking, and systematic evaluation inspired by **Ragas** metrics (*context relevancy*, *context recall*, *faithfulness*, and *answer relevancy*).

> **Note:** Includes synthetic sample clinical notes & lab reports and a zero-dependency local demo mode so recruiters and engineers can run the full pipeline and test suite without external API keys.

## Architecture

```text
Medical Documents (Clinical Notes, Lab Reports, Discharge Summaries)
        │
        ▼
[1] Document Parser & Large-Context Chunker  (src/rag_pipeline/chunker.py)
        │
        ▼
[2] Multi-Vector Index & Semantic Retriever  (src/rag_pipeline/retriever.py)
        │
        ▼
[3] Cross-Feature Reranker & Grounded Generator (src/rag_pipeline/pipeline.py)
        │
        ▼
[4] Ragas-Style Evaluation Suite              (src/rag_pipeline/evaluator.py)
```

## Project Structure

```text
healthcare-multimodal-rag-eval/
├── data/
│   └── sample_clinical_notes.json   # Synthetic clinical notes & lab summary records
├── src/
│   └── rag_pipeline/
│       ├── __init__.py
│       ├── chunker.py               # Section-aware & large-context overlapping chunker
│       ├── retriever.py             # TF-IDF / cosine semantic retriever + reranker
│       ├── evaluator.py             # Context relevancy, recall, faithfulness & answer relevancy
│       └── pipeline.py              # End-to-end RAG orchestration
├── tests/
│   └── test_pipeline.py             # Unit tests for chunking, retrieval, and evaluation
├── main.py                          # Runnable CLI demo
├── requirements.txt                 # Optional production dependencies (Milvus, LangChain, Ragas)
└── README.md
```

## Quick Start (Zero External Dependencies)

Run the end-to-end demo:

```bash
python main.py
```

Run the unit test suite:

```bash
python -m unittest discover -s tests -v
```

## Production Stack Mapping

In production deployments, each module maps directly to:
- **Parsing & Chunking**: `Unstructured` for PDFs, tables, and semi-structured medical records
- **Embeddings & Vector Store**: OpenAI `text-embedding-3-large` + `Milvus` multi-vector collections
- **LLM & Reranking**: `Gemini 2.5 Pro` / `DeepSeek` with cross-encoder reranking
- **Evaluation**: `Ragas` continuous evaluation gates in CI/CD

## Author

**Pratiksha Unale** — Data Scientist · GenAI & Agentic AI  
[Portfolio](https://pratiksha95-create.github.io/pratiksha-unale-portfolio/) · `pratikshaunale74@gmail.com`
