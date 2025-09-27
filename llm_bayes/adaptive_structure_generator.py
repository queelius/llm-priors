"""
Adaptive Structure Generator using Graph-based RAG for few-shot learning
"""

import json
import ollama
from typing import List, Tuple, Dict, Optional
import pandas as pd
import numpy as np
import networkx as nx
from .graph_rag_system import GraphRAGSystem, BNExample, create_knowledge_base


class AdaptiveStructureGenerator:
    """
    Structure generator that adapts its few-shot examples based on the problem domain
    using graph-based RAG
    """

    def __init__(self, ollama_host: str = "http://192.168.0.225:11434",
                 model: str = "qwen2.5vl:latest"):
        self.client = ollama.Client(host=ollama_host)
        self.model = model
        self.rag_system = create_knowledge_base()
        self.rag_system.build_similarity_network()
        self.rag_system.detect_communities()

    def generate_from_description(self,
                                 variables: List[str],
                                 domain_description: str) -> List[Tuple[str, str]]:
        """
        Generate BN structure using adaptive few-shot learning
        """
        # Get adaptive examples
        examples = self.rag_system.retrieve_examples(
            domain_description, variables, n_examples=3
        )

        # Build prompt with retrieved examples
        prompt = self._build_adaptive_prompt(variables, domain_description, examples)

        try:
            response = self.client.generate(
                model=self.model,
                prompt=prompt,
                options={"temperature": 0.1, "top_p": 0.9, "seed": 42}
            )

            # Extract JSON from response
            result = response['response'].strip()
            if "```" in result:
                result = result.split("```")[1].replace("json", "").strip()

            edges = json.loads(result)

            # Validate edges
            valid_edges = []
            for edge in edges:
                if (isinstance(edge, list) and len(edge) == 2 and
                    edge[0] in variables and edge[1] in variables and
                    edge[0] != edge[1]):
                    valid_edges.append(tuple(edge))

            # Check for cycles
            G = nx.DiGraph(valid_edges)
            if not nx.is_directed_acyclic_graph(G):
                valid_edges = self._remove_cycles(valid_edges)

            return valid_edges

        except Exception as e:
            print(f"LLM generation failed: {e}")
            return []

    def _build_adaptive_prompt(self, variables: List[str],
                               description: str,
                               examples: List[BNExample]) -> str:
        """
        Build prompt with intelligently selected examples
        """
        prompt = """You are an expert in causal modeling and Bayesian Networks.

IMPORTANT: Follow these principles:
1. Only create edges that represent direct causation
2. Ensure no cycles (must be a DAG)
3. Consider temporal ordering when applicable
4. Prefer sparse structures unless evidence suggests otherwise

Learn from these carefully selected examples:

"""

        # Add retrieved examples with explanation
        for i, ex in enumerate(examples, 1):
            prompt += f"Example {i} - {ex.domain.replace('_', ' ').title()}:\n"

            # Show why this example was selected
            if i == 1:
                prompt += f"(Most similar to your problem)\n"
            elif ex.id in self.rag_system.identify_hubs():
                prompt += f"(Hub example - connects multiple domains)\n"
            elif ex.id in self.rag_system.identify_bridges():
                prompt += f"(Bridge example - cross-domain insights)\n"

            prompt += f"Context: {ex.description}\n"
            prompt += f"Variables: {', '.join(ex.variables[:8])}\n"

            # Show a subset of most important edges
            important_edges = ex.edges[:8]
            prompt += f"Key causal relationships:\n"
            for parent, child in important_edges:
                prompt += f"  {parent} → {child}\n"

            # Add insights from this example
            if ex.characteristics:
                density = ex.characteristics.get('density', 0)
                prompt += f"Network characteristics: density={density:.2f} "
                if density < 0.1:
                    prompt += "(sparse structure)\n"
                elif density > 0.3:
                    prompt += "(dense structure)\n"
                else:
                    prompt += "(moderate density)\n"

            prompt += "\n"

        prompt += f"""
Now analyze this new problem:

Description: {description}
Variables: {', '.join(variables)}

Based on the examples above and the problem description:
1. Identify the most likely root causes (variables with no parents)
2. Identify intermediate variables that are influenced and influence others
3. Identify outcome variables (variables that are mainly effects)
4. Determine direct causal relationships

Output ONLY a JSON list of directed edges: [["parent", "child"], ...]
Each edge represents direct causation from parent to child.
"""

        return prompt

    def analyze_domain(self, description: str, variables: List[str]) -> Dict:
        """
        Analyze which domain and community this problem belongs to
        """
        # Get similar examples
        examples = self.rag_system.retrieve_examples(description, variables, n_examples=5)

        if not examples:
            return {"domain": "unknown", "confidence": 0.0}

        # Count domains
        domains = {}
        for ex in examples:
            domains[ex.domain] = domains.get(ex.domain, 0) + 1

        # Find most common domain
        primary_domain = max(domains, key=domains.get)
        confidence = domains[primary_domain] / len(examples)

        # Check communities
        communities = []
        for ex in examples:
            if ex.id in self.rag_system.communities:
                communities.append(self.rag_system.communities[ex.id])

        most_common_community = max(set(communities), key=communities.count) if communities else None

        return {
            "primary_domain": primary_domain,
            "confidence": confidence,
            "all_domains": domains,
            "community": most_common_community,
            "similar_examples": [ex.id for ex in examples]
        }

    def _remove_cycles(self, edges: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
        """Remove cycles from edge list to ensure DAG"""
        G = nx.DiGraph(edges)
        if nx.is_directed_acyclic_graph(G):
            return edges

        # Remove edges greedily
        valid_edges = []
        for edge in edges:
            test_edges = valid_edges + [edge]
            G_test = nx.DiGraph(test_edges)
            if nx.is_directed_acyclic_graph(G_test):
                valid_edges.append(edge)
        return valid_edges

    def update_knowledge(self, domain: str, description: str,
                        variables: List[str], true_edges: List[Tuple[str, str]],
                        performance: Dict[str, float]):
        """
        Add new example to knowledge base after evaluation
        """
        # Calculate characteristics
        G = nx.DiGraph(true_edges)
        n_nodes = len(variables)
        n_edges = len(true_edges)
        density = n_edges / (n_nodes * (n_nodes - 1)) if n_nodes > 1 else 0

        avg_degree = 2 * n_edges / n_nodes if n_nodes > 0 else 0

        # Create new example
        new_example = BNExample(
            id=f"{domain}_{len(self.rag_system.examples)}",
            domain=domain,
            description=description,
            variables=variables,
            edges=true_edges,
            characteristics={
                "density": density,
                "avg_degree": avg_degree,
                "clustering": nx.average_clustering(G.to_undirected()) if n_edges > 0 else 0
            },
            performance=performance
        )

        # Add to RAG system
        self.rag_system.add_example(new_example)
        self.rag_system.build_similarity_network()
        self.rag_system.detect_communities()

    def visualize_knowledge_graph(self, save_path: str = "outputs/knowledge_graph.png"):
        """
        Visualize the knowledge graph showing examples and communities
        """
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches

        G = self.rag_system.similarity_graph
        if len(G.nodes()) == 0:
            print("No knowledge graph to visualize")
            return

        plt.figure(figsize=(14, 10))

        # Get communities for coloring
        communities = self.rag_system.communities if self.rag_system.communities else {}

        # Create color map for communities
        unique_communities = set(communities.values()) if communities else {0}
        colors = plt.cm.Set3(np.linspace(0, 1, len(unique_communities)))
        community_colors = {comm: colors[i] for i, comm in enumerate(unique_communities)}

        # Node colors based on community
        node_colors = []
        for node in G.nodes():
            if node in communities:
                node_colors.append(community_colors[communities[node]])
            else:
                node_colors.append('lightgray')

        # Node sizes based on centrality
        centrality = nx.degree_centrality(G)
        node_sizes = [3000 * centrality.get(node, 0.1) + 500 for node in G.nodes()]

        # Identify special nodes
        hubs = set(self.rag_system.identify_hubs(top_k=3))
        bridges = set(self.rag_system.identify_bridges())

        # Draw network
        pos = nx.spring_layout(G, k=2, iterations=50, seed=42)

        # Draw edges
        nx.draw_networkx_edges(G, pos, alpha=0.2, width=1)

        # Draw nodes
        nx.draw_networkx_nodes(G, pos, node_color=node_colors,
                             node_size=node_sizes, alpha=0.7)

        # Highlight hubs
        hub_nodes = [n for n in G.nodes() if n in hubs]
        if hub_nodes:
            nx.draw_networkx_nodes(G, pos, nodelist=hub_nodes,
                                 node_color='red', node_size=500,
                                 node_shape='^', alpha=0.8)

        # Highlight bridges
        bridge_nodes = [n for n in G.nodes() if n in bridges]
        if bridge_nodes:
            nx.draw_networkx_nodes(G, pos, nodelist=bridge_nodes,
                                 node_color='blue', node_size=500,
                                 node_shape='s', alpha=0.8)

        # Labels
        labels = {}
        for node in G.nodes():
            ex = self.rag_system.examples[node]
            labels[node] = ex.domain.split('_')[0][:8]  # Shortened domain name

        nx.draw_networkx_labels(G, pos, labels, font_size=8)

        # Legend
        legend_elements = []
        for comm, color in community_colors.items():
            legend_elements.append(mpatches.Patch(color=color, label=f'Community {comm}'))
        legend_elements.append(mpatches.Patch(color='red', label='Hub'))
        legend_elements.append(mpatches.Patch(color='blue', label='Bridge'))

        plt.legend(handles=legend_elements, loc='best')
        plt.title("Knowledge Graph: BN Examples Network\n(Edges show similarity, Colors show communities)")
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()

        print(f"Knowledge graph saved to {save_path}")
        print(f"Total examples: {len(G.nodes())}")
        print(f"Communities detected: {len(unique_communities)}")
        print(f"Hubs: {list(hubs)}")
        print(f"Bridges: {list(bridges)}")