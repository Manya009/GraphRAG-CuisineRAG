# CuisineGraphRAG 🍛

A modular Retrieval-Augmented Generation system for South Asian cuisine knowledge, with an optional GraphRAG retrieval layer for richer, multi-hop context.

---

## Overview

CuisineRAG answers questions about South Asian cuisine by retrieving relevant chunks from a curated corpus and generating grounded responses with a local LLM. The system supports two retrieval modes that can be run and compared side-by-side:

- **Vanilla RAG** — hybrid BM25 + dense retrieval with RRF fusion and cross-encoder reranking
- **GraphRAG** — entity-aware knowledge graph traversal combined with dense retrieval and cross-encoder reranking

---

## Project Structure

```
CuisineRAG/
├── chunking.py               # SectionAwareChunker and SemanticChunker
├── embeddings.py             # MiniLMEmbedding and QwenEmbedding
├── vectore_store.py          # FAISSVectorDB
├── ranking_n_retrieval.py    # Hybrid BM25 + dense Retriever (combo1, combo2)
├── llm_n_prompt.py           # QwenLLM and PromptTemplate
├── rag_pipeline.py           # Vanilla RAGPipeline
├── graph_builder.py          # Entity extraction and knowledge graph construction
├── graph_retriever.py        # GraphRAG retrieval (BFS expansion + score fusion)
├── graph_rag_pipeline.py     # GraphRAGPipeline (drop-in counterpart to RAGPipeline)
├── main_notebook.ipynb       # Main notebook: index, query, evaluate
├── data/
│   ├── corpus/
│   │   ├── wikipedia_south_asian.json
│   │   ├── wikibook_cookbook.json
│   │   └── blog_80cuisines.json
│   ├── chunks_index.json     # Generated after first indexing run
│   ├── cuisine_graph.pkl     # Generated after first GraphRAG indexing run
│   └── latest_benchmark.json
├── inputs_and_outputs/
│   ├── input.json            # Place your query file here
│   └── output.json           # Results written here
├── faiss_index.bin           # Generated after first indexing run
├── faiss_docs.json           # Generated after first indexing run
└── requirements.txt
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
pip install gradio
```

### 2. Open the main notebook

```bash
jupyter notebook main_notebook.ipynb
```

Run all cells top to bottom. The notebook will:

1. Install requirements
2. Build or load the FAISS index from disk
3. Accept a query JSON file and write an output JSON file
4. Optionally launch a Gradio UI for interactive querying

### 3. Place your input file

Put your query file in the `inputs_and_outputs/` folder. The expected format is:

```json
{
  "queries": [
    { "query_id": 1, "query": "What spices are used in biryani?" },
    { "query_id": 2, "query": "How is dosa batter prepared?" }
  ]
}
```

### 4. Run and collect output

```python
run_json_input_output("inputs_and_outputs/input.json", "inputs_and_outputs/output.json")
```

Output format:

```json
{
  "results": [
    {
      "query_id": "1",
      "query": "What spices are used in biryani?",
      "response": "...",
      "retrieved_context": [
        { "doc_id": "42", "text": "..." }
      ]
    }
  ]
}
```

---

## Configuration

At the top of the main notebook, change these variables to test different combinations:

| Variable | Options | Default |
|---|---|---|
| `CHUNKER` | `"section"`, `"semantic"` | `"section"` |
| `EMBEDDING` | `"minilm"`, `"qwen"` | `"minilm"` |
| `VECTORDB` | `"faiss"` | `"faiss"` |
| `RETRIEVAL` | `"combo1"`, `"combo2"` | `"combo2"` |

**combo1** — Hybrid BM25 + dense → RRF fusion. Fast, good quality, suitable for development.

**combo2** — Hybrid BM25 + dense → RRF fusion → cross-encoder reranking. Best quality, used in production.

Device is detected automatically: CUDA → MPS → CPU.

---

## Retrieval Modes

### Vanilla RAG

```
Query
  │
  ├─ BM25 search (sparse, keyword-based)
  ├─ Dense search (FAISS cosine similarity)
  │
  └─ RRF fusion → Cross-encoder rerank → Top-5 chunks → LLM
```

### GraphRAG

```
Query
  │
  ├─ Entity extraction (NER over 6 entity types)
  ├─ Node matching in knowledge graph (exact + substring)
  ├─ BFS expansion (2 hops, score decays by 0.5 per hop × edge weight)
  ├─ Dense search (FAISS, always runs as fallback)
  │
  └─ Score fusion (60% graph + 40% dense) → Cross-encoder rerank → Top-5 chunks → LLM
```

To use GraphRAG, use `graph_rag_pipeline.py` instead of `rag_pipeline.py`. The interface is identical.

```python
from graph_rag_pipeline import GraphRAGPipeline

pipeline = GraphRAGPipeline(chunker, embedder, vectordb, prompt_builder, llm)

# First run — builds graph from scratch
pipeline.index_data(FILEPATHS)

# Subsequent runs — loads from disk
pipeline.load_indexes("faiss_index.bin", "faiss_docs.json", "data/cuisine_graph.pkl")

answer, docs = pipeline.query("Which spices from the Indus Valley are still used today?")
```

The knowledge graph is saved to `data/cuisine_graph.pkl` after the first run and reloaded on all subsequent runs.

---

## Knowledge Graph

`graph_builder.py` constructs a NetworkX undirected graph from the chunked corpus.

**Nodes** represent entities. Each node stores:
- `label` — entity type: DISH, INGREDIENT, SPICE, TECHNIQUE, REGION, or CUISINE
- `mentions` — how many chunks mention this entity
- `chunk_ids` — list of all chunk IDs that mention it

**Edges** represent co-occurrence within a chunk. Each edge stores:
- `weight` — number of chunks where both entities appear together
- `chunk_ids` — list of those chunk IDs

After indexing, a human-readable summary is written to `data/cuisine_graph_summary.json` showing the top-50 entities by mention count.

---

## Evaluation

Run the evaluation cell at the bottom of `main_notebook.ipynb`:

```python
from evaluation import evaluate_rag_pipeline

eval_df = evaluate_rag_pipeline(
    output_path='inputs_and_outputs/output.json',
    benchmark_path='data/latest_benchmark.json'
)
```

This prints per-query scores and aggregate metrics to the cell output.

---

## Gradio UI

An alternative to the JSON workflow. Run the Gradio cell in `main_notebook.ipynb`:

1. Upload your input JSON file via the file picker
2. Click **Run RAG Pipeline**
3. View formatted results in the interface
4. Download the output JSON

---

## Models Used

| Component | Model |
|---|---|
| Embedding (minilm) | `sentence-transformers/all-MiniLM-L6-v2` — 384-dim |
| Embedding (qwen) | `Qwen/Qwen2.5-0.5B-Instruct` — 1024-dim |
| LLM | `Qwen/Qwen2.5-0.5B-Instruct` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |

All models are loaded locally — no API keys required.

---

## Corpus

The knowledge base is built from three JSON files in `data/corpus/`:

- `wikipedia_south_asian.json` — Wikipedia articles on South Asian food
- `wikibook_cookbook.json` — Wikibooks cookbook entries
- `blog_80cuisines.json` — Blog posts covering 80 cuisines

Total: ~9,888 chunks after section-aware chunking with 800-token chunk size and 120-token overlap.

---

## Requirements

```
torch
transformers
sentence-transformers
faiss-cpu
chromadb
numpy
langchain-core
langchain-text-splitters
rank-bm25
bert-score
scikit-learn
tqdm
nltk
sacrebleu
networkx
gradio
```
