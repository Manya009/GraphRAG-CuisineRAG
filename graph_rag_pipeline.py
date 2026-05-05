"""
graph_rag_pipeline.py
=====================
Drop-in GraphRAG counterpart to RAGPipeline.

Differences from vanilla RAG
-----------------------------
* After indexing, builds (or loads) a NetworkX knowledge graph.
* Uses GraphRetriever instead of the hybrid BM25+dense Retriever.
* Everything else (embedder, vectordb, prompt, LLM) is identical,
  so comparisons are apple-to-apple.

Usage
-----
    from graph_rag_pipeline import GraphRAGPipeline
    pipeline = GraphRAGPipeline(chunker, embedder, vectordb, prompt_builder, llm)
    pipeline.index_data(filepaths)
    answer, docs = pipeline.query("What spices are used in biryani?")
"""

import json
import os

from chunking import export_chunks_json
from graph_builder import GraphBuilder
from graph_retriever import GraphRetriever


class GraphRAGPipeline:

    def __init__(self, chunker, embedder, vectordb, prompt_builder, llm,
                 hops: int = 2, top_n: int = 5, candidate_pool: int = 30):

        self.chunker        = chunker
        self.embedder       = embedder
        self.vectordb       = vectordb
        self.prompt_builder = prompt_builder
        self.llm            = llm

        self.hops           = hops
        self.top_n          = top_n
        self.candidate_pool = candidate_pool

        self.chunks    = []
        self.retriever = None          # set after indexing

        self._graph_builder = GraphBuilder()

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------

    def index_data(
        self,
        filepaths,
        faiss_index_bin: str  = "faiss_index.bin",
        faiss_docs_json: str  = "faiss_docs.json",
        graph_pkl: str        = "data/cuisine_graph.pkl",
        chunks_json: str      = "data/chunks_index.json",
    ):
        """Load corpora, chunk, embed, build vector-DB and knowledge graph."""

        if isinstance(filepaths, str):
            filepaths = [filepaths]

        # ---- 1. Load corpora ----
        corpus = []
        for fp in filepaths:
            with open(fp, "r", encoding="utf-8") as f:
                data = json.load(f)
            corpus.extend(data)
            print(f"Loaded {len(data):,} docs from {fp}")

        if not corpus:
            raise ValueError("All corpora are empty!")

        # ---- 2. Chunk ----
        print(f"Chunking {len(corpus):,} documents...")
        self.chunks = self.chunker.chunk(corpus)

        # ---- 3. Embed + store ----
        texts      = [doc.page_content for doc in self.chunks]
        embeddings = self.embedder.embed_documents(texts)
        self.vectordb.add_documents(embeddings, self.chunks)
        print(f"Vector DB built — {len(self.chunks):,} chunks")

        # ---- 4. Build knowledge graph ----
        print("Building knowledge graph...")
        os.makedirs(os.path.dirname(graph_pkl) if os.path.dirname(graph_pkl) else ".", exist_ok=True)
        self._graph_builder.build(self.chunks)
        self._graph_builder.save(graph_pkl)
        self._graph_builder.export_summary_json(graph_pkl.replace(".pkl", "_summary.json"))

        # ---- 5. Export chunk index ----
        export_chunks_json(self.chunks, chunks_json)

        # ---- 6. Wire retriever ----
        self._wire_retriever()

    # ------------------------------------------------------------------
    # Load pre-built indexes (skip re-indexing on subsequent runs)
    # ------------------------------------------------------------------

    def load_indexes(
        self,
        faiss_index_bin: str = "faiss_index.bin",
        faiss_docs_json: str = "faiss_docs.json",
        graph_pkl: str       = "data/cuisine_graph.pkl",
        reranker_model: str  = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ):
        self.vectordb.load(faiss_index_bin, faiss_docs_json)
        self.chunks = self.vectordb.documents
        self._graph_builder.load(graph_pkl)
        self._wire_retriever(reranker_model)
        print("GraphRAG indexes loaded.")

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def query(self, question: str):
        query_embedding = self.embedder.embed_query(question)
        retrieved_docs  = self.retriever.retrieve(question, query_embedding)
        prompt          = self.prompt_builder.build_prompt(question, retrieved_docs)
        answer          = self.llm.generate(prompt)
        return answer, retrieved_docs

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _wire_retriever(self, reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder
        print("Loading cross-encoder for GraphRAG reranker...")
        reranker = CrossEncoder(reranker_model)

        self.retriever = GraphRetriever(
            graph_builder  = self._graph_builder,
            vectordb       = self.vectordb,
            documents      = self.chunks,
            reranker       = reranker,
            hops           = self.hops,
            top_n          = self.top_n,
            candidate_pool = self.candidate_pool,
        )