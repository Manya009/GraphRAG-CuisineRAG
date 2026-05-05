"""
graph_builder.py
================
Builds a NetworkX knowledge graph from chunked documents.

Entity types recognised for South Asian cuisine:
  DISH, INGREDIENT, SPICE, TECHNIQUE, REGION, CUISINE

Nodes  : entities  (name, type, mentions)
Edges  : co-occurrence within a chunk  (weight = frequency)

Usage
-----
    from graph_builder import GraphBuilder
    gb = GraphBuilder()
    graph = gb.build(chunks)          # chunks = list[Document]
    gb.save("data/cuisine_graph.pkl")
    gb.load("data/cuisine_graph.pkl")
"""

import re
import pickle
import json
from collections import defaultdict
from pathlib import Path

import networkx as nx
from langchain_core.documents import Document

# ---------------------------------------------------------------------------
# Lightweight rule-based NER for cuisine domain
# ---------------------------------------------------------------------------

# South-Asian-specific seed vocabulary  (extend freely)
DISHES = {
    "biryani", "curry", "dal", "dhal", "daal", "roti", "naan", "paratha",
    "chapati", "samosa", "pakora", "chutney", "raita", "korma", "tikka",
    "kebab", "kabab", "pulao", "pilaf", "halwa", "kheer", "lassi", "chai",
    "dosa", "idli", "uttapam", "rasam", "sambhar", "sambar", "appam",
    "biryani", "paya", "nihari", "haleem", "saag", "palak", "aloo",
    "paneer", "chana", "rajma", "kadhi", "bhindi", "baingan", "momo",
    "thali", "khichdi", "poha", "upma", "vada", "bonda", "dhokla",
    "modak", "jalebi", "gulab jamun", "rasgulla", "barfi", "ladoo",
    "pani puri", "bhel puri", "chaat", "kachori", "dhansak", "pho",
    "ema datshi", "sinki", "masyaura", "gundruk", "chatamari",
    "hoppers", "kottu", "string hoppers", "pol sambol", "seeni sambol",
    "garudhiya", "mas riha", "bis keemiya", "fihunu mas",
    "plov", "mantu", "bolani", "ashak", "qorma",
    "momos", "sekuwa", "bara", "sel roti",
}

INGREDIENTS = {
    "rice", "wheat", "flour", "ghee", "oil", "butter", "yogurt", "curd",
    "milk", "cream", "coconut", "coconut milk", "tamarind", "lemon",
    "tomato", "onion", "garlic", "ginger", "potato", "spinach", "mustard",
    "mustard oil", "sesame", "sesame oil", "vinegar", "sugar", "jaggery",
    "lentil", "lentils", "chickpea", "chickpeas", "kidney beans",
    "black beans", "urad dal", "moong dal", "chana dal", "toor dal",
    "fish", "chicken", "lamb", "mutton", "beef", "shrimp", "prawn",
    "egg", "paneer", "tofu", "cashew", "almond", "raisin", "saffron",
    "rose water", "kewra", "dried fruit", "nuts",
}

SPICES = {
    "cumin", "coriander", "turmeric", "chilli", "chili", "pepper",
    "cardamom", "cinnamon", "clove", "cloves", "nutmeg", "mace",
    "fenugreek", "mustard seed", "fennel", "anise", "star anise",
    "bay leaf", "curry leaf", "curry leaves", "asafoetida", "hing",
    "garam masala", "chaat masala", "amchoor", "sumac", "saffron",
    "paprika", "cayenne", "black pepper", "white pepper", "long pepper",
    "nigella", "ajwain", "carom", "dried mango powder", "kokum",
}

TECHNIQUES = {
    "frying", "deep frying", "shallow frying", "sautéing", "sauteing",
    "tempering", "tadka", "tarka", "roasting", "grilling", "tandoor",
    "tandoori", "steaming", "boiling", "simmering", "braising", "smoking",
    "fermenting", "fermentation", "marinating", "sun-drying", "sun drying",
    "pickling", "slow cooking", "pressure cooking", "stir-frying",
    "dry roasting", "grinding", "pounding",
}

REGIONS = {
    "india", "indian", "pakistan", "pakistani", "bangladesh", "bangladeshi",
    "sri lanka", "sri lankan", "nepal", "nepali", "nepalese", "bhutan",
    "bhutanese", "maldives", "maldivian", "afghanistan", "afghan",
    "punjab", "punjabi", "gujarat", "gujarati", "rajasthan", "rajasthani",
    "bengal", "bengali", "kerala", "karnataka", "tamil", "tamil nadu",
    "andhra", "hyderabad", "hyderabadi", "mughal", "mughlai",
    "goa", "goan", "kashmir", "kashmiri", "sindh", "sindhi",
    "north india", "south india", "south asian", "indus valley",
}

CUISINES = {
    "south asian cuisine", "indian cuisine", "pakistani cuisine",
    "bangladeshi cuisine", "sri lankan cuisine", "nepali cuisine",
    "bhutanese cuisine", "maldivian cuisine", "afghan cuisine",
    "mughal cuisine", "punjabi cuisine", "gujarati cuisine",
    "bengali cuisine", "kerala cuisine", "tamil cuisine",
    "street food", "vegetarian", "vegan",
}

# map label → vocabulary set
VOCAB: dict[str, set] = {
    "DISH":       DISHES,
    "INGREDIENT": INGREDIENTS,
    "SPICE":      SPICES,
    "TECHNIQUE":  TECHNIQUES,
    "REGION":     REGIONS,
    "CUISINE":    CUISINES,
}

# Pre-compiled per-label patterns (longest match first)
def _build_patterns(vocab: dict[str, set]) -> list[tuple[str, re.Pattern]]:
    patterns = []
    for label, terms in vocab.items():
        sorted_terms = sorted(terms, key=len, reverse=True)   # longest first
        escaped = [re.escape(t) for t in sorted_terms]
        pattern = re.compile(r"\b(" + "|".join(escaped) + r")\b", re.IGNORECASE)
        patterns.append((label, pattern))
    return patterns

_PATTERNS = _build_patterns(VOCAB)


def extract_entities(text: str) -> list[tuple[str, str]]:
    """Return list of (normalised_name, label) from text."""
    found: list[tuple[str, str]] = []
    seen: set[str] = set()
    for label, pattern in _PATTERNS:
        for m in pattern.finditer(text):
            name = m.group(1).lower().strip()
            if name not in seen:
                seen.add(name)
                found.append((name, label))
    return found


# ---------------------------------------------------------------------------
# GraphBuilder
# ---------------------------------------------------------------------------

class GraphBuilder:
    """Build and persist a NetworkX knowledge graph from Document chunks."""

    def __init__(self):
        self.graph: nx.Graph = nx.Graph()
        self._chunk_entity_map: dict[str, list[tuple[str, str]]] = {}  # chunk_id → entities

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build(self, chunks: list[Document]) -> nx.Graph:
        """
        Build graph from chunks.
        Nodes  = entities (name, type)
        Edges  = co-occurrence within same chunk (weighted)
        """
        self.graph = nx.Graph()
        self._chunk_entity_map = {}

        for chunk in chunks:
            chunk_id = str(chunk.metadata.get("chunk_id", id(chunk)))
            text     = chunk.page_content
            title    = chunk.metadata.get("title", "")
            section  = chunk.metadata.get("section", "")

            entities = extract_entities(text)
            self._chunk_entity_map[chunk_id] = entities

            # Add nodes
            for name, label in entities:
                if self.graph.has_node(name):
                    self.graph.nodes[name]["mentions"] += 1
                    if chunk_id not in self.graph.nodes[name]["chunk_ids"]:
                        self.graph.nodes[name]["chunk_ids"].append(chunk_id)
                    if title not in self.graph.nodes[name]["titles"]:
                        self.graph.nodes[name]["titles"].append(title)
                else:
                    self.graph.add_node(
                        name,
                        label=label,
                        mentions=1,
                        chunk_ids=[chunk_id],
                        titles=[title],
                        sections=[section],
                    )

            # Add edges (co-occurrence)
            unique_names = list({name for name, _ in entities})
            for i in range(len(unique_names)):
                for j in range(i + 1, len(unique_names)):
                    u, v = unique_names[i], unique_names[j]
                    if self.graph.has_edge(u, v):
                        self.graph[u][v]["weight"] += 1
                        if chunk_id not in self.graph[u][v]["chunk_ids"]:
                            self.graph[u][v]["chunk_ids"].append(chunk_id)
                    else:
                        self.graph.add_edge(u, v, weight=1, chunk_ids=[chunk_id])

        print(
            f"Graph built — {self.graph.number_of_nodes():,} nodes, "
            f"{self.graph.number_of_edges():,} edges"
        )
        return self.graph

    def save(self, path: str):
        data = {
            "graph": self.graph,
            "chunk_entity_map": self._chunk_entity_map,
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)
        print(f"Graph saved → {path}")

    def load(self, path: str) -> nx.Graph:
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.graph            = data["graph"]
        self._chunk_entity_map = data["chunk_entity_map"]
        print(
            f"Graph loaded ← {path}  "
            f"({self.graph.number_of_nodes():,} nodes, "
            f"{self.graph.number_of_edges():,} edges)"
        )
        return self.graph

    def export_summary_json(self, path: str):
        """Export a human-readable JSON summary of the graph for inspection."""
        top_nodes = sorted(
            self.graph.nodes(data=True),
            key=lambda x: x[1].get("mentions", 0),
            reverse=True,
        )[:50]

        summary = {
            "stats": {
                "nodes": self.graph.number_of_nodes(),
                "edges": self.graph.number_of_edges(),
            },
            "top_entities": [
                {
                    "name": n,
                    "label": d.get("label"),
                    "mentions": d.get("mentions"),
                    "in_chunks": len(d.get("chunk_ids", [])),
                }
                for n, d in top_nodes
            ],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"Graph summary → {path}")