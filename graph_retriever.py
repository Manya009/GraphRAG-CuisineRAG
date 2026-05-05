"""
graph_retriever.py
==================
Retrieves chunks using the knowledge graph.

Strategy (GraphRAG retrieval):
  1. Extract entities from the query using the same NER as graph_builder.
  2. Match query entities to graph nodes (exact + fuzzy).
  3. Expand to K-hop neighbours, ranked by edge weight × node mentions.
  4. Collect chunk_ids from all matched + expanded nodes.
  5. Score chunks: graph_score (entity coverage) + dense_score (cosine sim).
  6. Re-rank with cross-encoder and return top_n.

This gives richer multi-hop context compared to plain vector similarity.
"""

import numpy as np
from langchain_core.documents import Document

from graph_builder import extract_entities, GraphBuilder


class GraphRetriever:

    def __init__(
        self,
        graph_builder: GraphBuilder,
        vectordb,
        documents: list[Document],
        reranker=None,
        hops: int = 2,
        top_n: int = 5,
        candidate_pool: int = 30,
    ):
        self.gb         = graph_builder
        self.graph      = graph_builder.graph
        self.vectordb   = vectordb
        self.documents  = documents
        self.reranker   = reranker
        self.hops       = hops
        self.top_n      = top_n
        self.candidate_pool = candidate_pool

        # Build chunk lookup: chunk_id (str) → Document
        self._chunk_lookup: dict[str, Document] = {}
        for doc in documents:
            cid = str(doc.metadata.get("chunk_id", id(doc)))
            self._chunk_lookup[cid] = doc

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def retrieve(self, query: str, query_embedding: np.ndarray) -> list[Document]:
        """Main GraphRAG retrieval pipeline."""

        # Step 1 — query entity extraction
        query_entities = extract_entities(query)
        query_names    = [name for name, _ in query_entities]

        # Step 2 — graph-guided candidate collection
        graph_chunk_scores: dict[str, float] = {}

        if query_names:
            matched_nodes = self._match_nodes(query_names)
            expanded      = self._expand_nodes(matched_nodes)

            for node_name, score in expanded.items():
                node_data = self.graph.nodes.get(node_name, {})
                for cid in node_data.get("chunk_ids", []):
                    graph_chunk_scores[cid] = graph_chunk_scores.get(cid, 0.0) + score

        # Step 3 — dense retrieval (always run for robustness)
        dense_docs = self.vectordb.search(query_embedding, self.candidate_pool)
        dense_chunk_ids = [
            str(d.metadata.get("chunk_id", id(d))) for d in dense_docs
        ]

        # Step 4 — combine scores
        # normalise graph scores to [0, 1]
        max_g = max(graph_chunk_scores.values(), default=1.0)
        norm_graph = {k: v / max_g for k, v in graph_chunk_scores.items()}

        # dense score = 1 - rank/pool (positional)
        dense_scores: dict[str, float] = {}
        for rank, cid in enumerate(dense_chunk_ids):
            dense_scores[cid] = 1.0 - rank / len(dense_chunk_ids)

        all_ids = set(norm_graph) | set(dense_scores)
        combined: dict[str, float] = {}
        for cid in all_ids:
            g = norm_graph.get(cid, 0.0)
            d = dense_scores.get(cid, 0.0)
            # weighted sum — graph score gets higher weight (this is GraphRAG!)
            combined[cid] = 0.6 * g + 0.4 * d

        # Step 5 — collect candidate Documents
        ranked_ids  = sorted(combined, key=combined.__getitem__, reverse=True)
        candidates  = []
        for cid in ranked_ids[:self.candidate_pool]:
            doc = self._chunk_lookup.get(cid)
            if doc is not None:
                candidates.append(doc)

        # Step 6 — cross-encoder rerank if available
        if self.reranker and candidates:
            pairs  = [[query, doc.page_content] for doc in candidates]
            scores = self.reranker.predict(pairs)
            ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
            return [doc for doc, _ in ranked[: self.top_n]]

        return candidates[: self.top_n]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _match_nodes(self, query_names: list[str]) -> dict[str, float]:
        """
        Match query entity names to graph nodes.
        Returns {node_name: match_score}.
        match_score = 1.0 (exact) or 0.6 (substring).
        """
        matched: dict[str, float] = {}
        graph_nodes_lower = {n.lower(): n for n in self.graph.nodes}

        for qname in query_names:
            q = qname.lower()
            # exact match
            if q in graph_nodes_lower:
                matched[graph_nodes_lower[q]] = 1.0
            else:
                # substring / partial match
                for gn_lower, gn in graph_nodes_lower.items():
                    if q in gn_lower or gn_lower in q:
                        matched[gn] = max(matched.get(gn, 0.0), 0.6)

        return matched

    def _expand_nodes(self, seed_nodes: dict[str, float]) -> dict[str, float]:
        """
        BFS expansion up to self.hops hops.
        Score decays by 0.5 per hop, multiplied by edge weight.
        """
        visited: dict[str, float] = dict(seed_nodes)
        frontier = list(seed_nodes.keys())

        for hop in range(1, self.hops + 1):
            decay    = 0.5 ** hop
            next_frontier = []
            for node in frontier:
                if node not in self.graph:
                    continue
                for neighbor, edge_data in self.graph[node].items():
                    edge_w = edge_data.get("weight", 1)
                    score  = decay * edge_w
                    if neighbor not in visited or visited[neighbor] < score:
                        visited[neighbor] = score
                        next_frontier.append(neighbor)
            frontier = next_frontier

        return visited