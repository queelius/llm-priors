"""
Graph-based RAG system for adaptive few-shot learning in Bayesian Network structure discovery
"""

import numpy as np
import pandas as pd
import networkx as nx
from typing import List, Tuple, Dict, Optional, Set
from dataclasses import dataclass
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import community as community_louvain
import pickle
from pathlib import Path


@dataclass
class BNExample:
    """Represents a Bayesian Network example for few-shot learning"""
    id: str
    domain: str
    description: str
    variables: List[str]
    edges: List[Tuple[str, str]]
    characteristics: Dict[str, float]  # e.g., density, avg_degree, clustering_coef
    performance: Dict[str, float]  # Historical performance metrics

    def to_text(self) -> str:
        """Convert to text representation for embedding"""
        return f"{self.domain}: {self.description} Variables: {', '.join(self.variables[:5])}"


class GraphRAGSystem:
    """
    Graph-based Retrieval Augmented Generation for BN structure learning

    Key concepts:
    - Nodes: BN examples from different domains
    - Edges: Similarity scores between examples
    - Communities: Clusters of similar domains
    - Hubs: Examples that connect multiple domains
    - Bridges: Examples that link different communities
    """

    def __init__(self):
        self.examples: Dict[str, BNExample] = {}
        self.similarity_graph = nx.Graph()
        self.communities = {}
        self.embeddings = {}
        self.vectorizer = TfidfVectorizer(max_features=100)

    def add_example(self, example: BNExample):
        """Add a new example to the knowledge base"""
        self.examples[example.id] = example

    def build_similarity_network(self, threshold: float = 0.3):
        """
        Build network where edges represent similarity between examples
        """
        # Create text representations
        texts = [ex.to_text() for ex in self.examples.values()]

        # Compute TF-IDF embeddings
        if len(texts) > 1:
            embeddings = self.vectorizer.fit_transform(texts).toarray()

            # Store embeddings
            for i, ex_id in enumerate(self.examples.keys()):
                self.embeddings[ex_id] = embeddings[i]

            # Compute pairwise similarities
            similarities = cosine_similarity(embeddings)

            # Build graph
            self.similarity_graph.clear()
            for ex_id in self.examples:
                self.similarity_graph.add_node(ex_id)

            # Add edges for similarities above threshold
            ex_ids = list(self.examples.keys())
            for i in range(len(ex_ids)):
                for j in range(i+1, len(ex_ids)):
                    sim = similarities[i][j]

                    # Also consider structural similarity
                    struct_sim = self._structural_similarity(
                        self.examples[ex_ids[i]],
                        self.examples[ex_ids[j]]
                    )

                    # Weighted combination
                    total_sim = 0.6 * sim + 0.4 * struct_sim

                    if total_sim > threshold:
                        self.similarity_graph.add_edge(
                            ex_ids[i], ex_ids[j],
                            weight=total_sim
                        )

    def _structural_similarity(self, ex1: BNExample, ex2: BNExample) -> float:
        """
        Compute structural similarity between two BN examples
        """
        # Compare graph characteristics
        similarities = []

        # Density similarity
        if 'density' in ex1.characteristics and 'density' in ex2.characteristics:
            density_diff = abs(ex1.characteristics['density'] - ex2.characteristics['density'])
            similarities.append(1 - min(density_diff, 1))

        # Size similarity
        size_ratio = min(len(ex1.variables), len(ex2.variables)) / max(len(ex1.variables), len(ex2.variables))
        similarities.append(size_ratio)

        # Variable name overlap (for same domain)
        if ex1.domain == ex2.domain:
            overlap = len(set(ex1.variables) & set(ex2.variables)) / len(set(ex1.variables) | set(ex2.variables))
            similarities.append(overlap)

        return np.mean(similarities) if similarities else 0.0

    def detect_communities(self):
        """
        Detect communities in the similarity network
        """
        if len(self.similarity_graph.nodes()) > 1:
            # Use Louvain algorithm for community detection
            self.communities = community_louvain.best_partition(self.similarity_graph)

            # Identify community characteristics
            community_domains = {}
            for node, comm in self.communities.items():
                if comm not in community_domains:
                    community_domains[comm] = []
                community_domains[comm].append(self.examples[node].domain)

            # Print community summary
            for comm, domains in community_domains.items():
                domain_counts = pd.Series(domains).value_counts()
                print(f"Community {comm}: {dict(domain_counts)}")

    def identify_hubs(self, top_k: int = 5) -> List[str]:
        """
        Identify hub nodes (high degree centrality)
        """
        if not self.similarity_graph.nodes():
            return []

        centrality = nx.degree_centrality(self.similarity_graph)
        sorted_nodes = sorted(centrality.items(), key=lambda x: x[1], reverse=True)
        return [node for node, _ in sorted_nodes[:top_k]]

    def identify_bridges(self) -> List[str]:
        """
        Identify bridge nodes (high betweenness centrality)
        """
        if len(self.similarity_graph.nodes()) < 3:
            return []

        betweenness = nx.betweenness_centrality(self.similarity_graph)
        # Nodes with high betweenness are bridges
        threshold = np.percentile(list(betweenness.values()), 75)
        return [node for node, cent in betweenness.items() if cent > threshold]

    def retrieve_examples(self, query_description: str,
                         query_variables: List[str],
                         n_examples: int = 3) -> List[BNExample]:
        """
        Retrieve relevant examples using graph-aware selection

        Strategy:
        1. Find most similar node
        2. Check if it's in a community - if so, sample from community
        3. Check if near a hub - include the hub
        4. Check if near a bridge - consider cross-domain examples
        """

        # Embed query
        query_text = f"{query_description} Variables: {', '.join(query_variables[:5])}"
        query_embedding = self.vectorizer.transform([query_text]).toarray()[0]

        # Find most similar examples
        similarities = {}
        for ex_id, embedding in self.embeddings.items():
            sim = cosine_similarity([query_embedding], [embedding])[0][0]
            similarities[ex_id] = sim

        if not similarities:
            return []

        # Get top similar node
        most_similar = max(similarities, key=similarities.get)
        selected = [most_similar]

        # Check community membership
        if most_similar in self.communities:
            community = self.communities[most_similar]
            community_members = [n for n, c in self.communities.items()
                               if c == community and n != most_similar]

            # Sample from community
            if community_members:
                # Sort by similarity within community
                community_members.sort(key=lambda x: similarities.get(x, 0), reverse=True)
                selected.extend(community_members[:n_examples//2])

        # Check for nearby hubs
        hubs = self.identify_hubs()
        for hub in hubs:
            if hub not in selected and self.similarity_graph.has_edge(most_similar, hub):
                selected.append(hub)
                break

        # Check for bridges (for cross-domain learning)
        bridges = self.identify_bridges()
        for bridge in bridges:
            if bridge not in selected and len(selected) < n_examples:
                # Check if bridge connects to our node's community
                if bridge in self.communities:
                    selected.append(bridge)
                    break

        # Fill remaining slots with most similar
        remaining = [k for k in similarities.keys() if k not in selected]
        remaining.sort(key=lambda x: similarities[x], reverse=True)
        selected.extend(remaining[:n_examples - len(selected)])

        return [self.examples[ex_id] for ex_id in selected[:n_examples]]

    def generate_prompt(self, query_description: str,
                        query_variables: List[str]) -> str:
        """
        Generate few-shot prompt using graph-based retrieval
        """
        examples = self.retrieve_examples(query_description, query_variables)

        prompt = "You are an expert in causal modeling. Learn from these examples:\n\n"

        for i, ex in enumerate(examples, 1):
            prompt += f"Example {i} ({ex.domain}):\n"
            prompt += f"Description: {ex.description}\n"
            prompt += f"Variables: {', '.join(ex.variables)}\n"
            prompt += f"Causal edges: {ex.edges[:10]}\n"  # Show first 10 edges

            # Add performance hint if available
            if ex.performance:
                best_method = max(ex.performance, key=ex.performance.get)
                prompt += f"(Best approach for this type: {best_method})\n"

            prompt += "\n"

        prompt += f"\nNow solve this problem:\n"
        prompt += f"Description: {query_description}\n"
        prompt += f"Variables: {', '.join(query_variables)}\n"
        prompt += "Output the causal edges as a JSON list: [[\"parent\", \"child\"], ...]\n"

        return prompt

    def update_performance(self, example_id: str, method: str, performance: float):
        """
        Update performance metrics based on results
        """
        if example_id in self.examples:
            if self.examples[example_id].performance is None:
                self.examples[example_id].performance = {}
            self.examples[example_id].performance[method] = performance

    def save(self, filepath: str):
        """Save the graph RAG system"""
        data = {
            'examples': self.examples,
            'embeddings': self.embeddings,
            'communities': self.communities,
            'graph': nx.node_link_data(self.similarity_graph)
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)

    def load(self, filepath: str):
        """Load the graph RAG system"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        self.examples = data['examples']
        self.embeddings = data['embeddings']
        self.communities = data['communities']
        self.similarity_graph = nx.node_link_graph(data['graph'])


def create_knowledge_base() -> GraphRAGSystem:
    """
    Create initial knowledge base with known BN examples
    """
    rag = GraphRAGSystem()

    # Asia network
    asia = BNExample(
        id="asia",
        domain="medical_diagnosis",
        description="Lung disease diagnosis network with smoking, tuberculosis, and cancer",
        variables=["asia", "smoke", "tub", "lung", "bronc", "either", "xray", "dysp"],
        edges=[("asia", "tub"), ("smoke", "lung"), ("smoke", "bronc"),
               ("tub", "either"), ("lung", "either"), ("either", "xray"),
               ("either", "dysp"), ("bronc", "dysp")],
        characteristics={"density": 0.143, "avg_degree": 2.0, "clustering": 0.0},
        performance={"hill_climbing": 0.8, "optimized_desc": 0.933}
    )
    rag.add_example(asia)

    # Alarm network
    alarm = BNExample(
        id="alarm",
        domain="medical_icu",
        description="ICU patient monitoring with cardiac and respiratory variables",
        variables=["Hypovolemia", "LVFailure", "StrokeVolume", "HR", "CO", "BP"],
        edges=[("Hypovolemia", "StrokeVolume"), ("LVFailure", "StrokeVolume"),
               ("StrokeVolume", "CO"), ("HR", "CO"), ("CO", "BP")],
        characteristics={"density": 0.05, "avg_degree": 2.5, "clustering": 0.1},
        performance={"hill_climbing": 0.595, "hybrid": 0.645}
    )
    rag.add_example(alarm)

    # Sachs protein network
    sachs = BNExample(
        id="sachs",
        domain="biology_signaling",
        description="Protein kinase signaling cascades in immune cells",
        variables=["PKC", "PKA", "RAF", "MEK", "ERK", "AKT", "P38", "JNK"],
        edges=[("PKC", "PKA"), ("PKC", "RAF"), ("RAF", "MEK"),
               ("MEK", "ERK"), ("ERK", "AKT")],
        characteristics={"density": 0.2, "avg_degree": 3.8, "clustering": 0.3},
        performance={"hill_climbing": 0.75, "original_desc": 0.75}
    )
    rag.add_example(sachs)

    # Insurance network
    insurance = BNExample(
        id="insurance",
        domain="finance_risk",
        description="Insurance risk assessment with claims and premiums",
        variables=["Age", "Health", "DrivingRecord", "Claims", "Premium"],
        edges=[("Age", "Health"), ("Age", "DrivingRecord"),
               ("Health", "Claims"), ("DrivingRecord", "Claims"),
               ("Claims", "Premium")],
        characteristics={"density": 0.083, "avg_degree": 2.0, "clustering": 0.0},
        performance={"original_desc": 0.818, "optimized_desc": 0.75}
    )
    rag.add_example(insurance)

    # Weather network
    weather = BNExample(
        id="weather",
        domain="meteorology",
        description="Weather prediction with pressure, temperature, and precipitation",
        variables=["Pressure", "Temperature", "Humidity", "WindSpeed", "Precipitation"],
        edges=[("Pressure", "WindSpeed"), ("Temperature", "Humidity"),
               ("Humidity", "Precipitation"), ("Pressure", "Precipitation")],
        characteristics={"density": 0.2, "avg_degree": 1.6, "clustering": 0.0},
        performance={}
    )
    rag.add_example(weather)

    # Gene regulatory network
    gene = BNExample(
        id="gene_reg",
        domain="biology_genetics",
        description="Gene regulatory network with transcription factors",
        variables=["TF1", "TF2", "Gene1", "Gene2", "Gene3", "Protein1"],
        edges=[("TF1", "Gene1"), ("TF1", "Gene2"), ("TF2", "Gene2"),
               ("Gene1", "Protein1"), ("Gene2", "Protein1")],
        characteristics={"density": 0.167, "avg_degree": 1.67, "clustering": 0.0},
        performance={}
    )
    rag.add_example(gene)

    # Economics network
    econ = BNExample(
        id="economics",
        domain="economics",
        description="Economic indicators with GDP, inflation, and employment",
        variables=["GDP", "Inflation", "Employment", "InterestRate", "Investment"],
        edges=[("GDP", "Employment"), ("Inflation", "InterestRate"),
               ("InterestRate", "Investment"), ("Investment", "GDP")],
        characteristics={"density": 0.2, "avg_degree": 1.6, "clustering": 0.25},
        performance={}
    )
    rag.add_example(econ)

    return rag