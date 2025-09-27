"""
Structure Generator using LLMs for Bayesian Network discovery
"""

import json
import ollama
from typing import List, Tuple, Dict, Optional
import pandas as pd
import numpy as np
from pgmpy.models import DiscreteBayesianNetwork as BayesianNetwork
from pgmpy.estimators import PC, HillClimbSearch
import networkx as nx


class StructureGenerator:
    """
    LLM-based Bayesian Network structure generator
    """

    def __init__(self, ollama_host: str = "http://192.168.0.225:11434",
                 model: str = "qwen2.5vl:latest"):
        self.client = ollama.Client(host=ollama_host)
        self.model = model

    def generate_from_description(self,
                                 variables: List[str],
                                 domain_description: str) -> List[Tuple[str, str]]:
        """
        Generate BN structure from variable names and domain description
        Uses LLM to reason about causal relationships
        """

        prompt = f"""You are an expert in causal modeling and Bayesian Networks.

Given these variables: {', '.join(variables)}

Domain context: {domain_description}

Task: Identify the most likely causal relationships between these variables.
Consider:
1. Which variables directly cause others
2. Common causes and common effects
3. Conditional independencies
4. Avoiding cycles (DAG constraint)

Output ONLY a JSON list of directed edges: [["parent", "child"], ...]
Each edge represents parent -> child causation.
No explanations, just the JSON."""

        try:
            response = self.client.generate(
                model=self.model,
                prompt=prompt,
                options={"temperature": 0.1, "seed": 42}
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
                # Remove cycles greedily
                valid_edges = self._remove_cycles(valid_edges)

            return valid_edges

        except Exception as e:
            print(f"LLM generation failed: {e}")
            return []

    def generate_from_data(self, data: pd.DataFrame,
                          method: str = "hybrid") -> List[Tuple[str, str]]:
        """
        Generate structure from data using hybrid LLM + classical approach

        Args:
            data: DataFrame with variables as columns
            method: "llm" | "classical" | "hybrid"
        """

        variables = list(data.columns)

        if method == "classical":
            return self._classical_structure_learning(data)

        # Get LLM suggestions
        data_summary = self._summarize_data(data)
        llm_edges = self._llm_data_analysis(variables, data_summary)

        if method == "llm":
            return llm_edges

        # Hybrid: use LLM as prior, refine with data
        return self._hybrid_approach(data, llm_edges)

    def _summarize_data(self, data: pd.DataFrame) -> str:
        """Create a concise data summary for LLM"""

        summary = []
        summary.append(f"Dataset with {len(data)} samples, {len(data.columns)} variables")

        # Correlation matrix for continuous variables
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 1:
            corr = data[numeric_cols].corr()
            high_corr = []
            for i in range(len(corr)):
                for j in range(i+1, len(corr)):
                    if abs(corr.iloc[i, j]) > 0.3:
                        high_corr.append(
                            f"{corr.index[i]}-{corr.columns[j]}: {corr.iloc[i,j]:.2f}"
                        )
            if high_corr:
                summary.append(f"Notable correlations: {', '.join(high_corr[:5])}")

        # Basic stats
        for col in data.columns[:10]:  # Limit to first 10 variables
            if data[col].dtype in [np.float64, np.int64]:
                summary.append(f"{col}: mean={data[col].mean():.2f}, std={data[col].std():.2f}")
            else:
                top_values = data[col].value_counts().head(3)
                summary.append(f"{col}: {dict(top_values)}")

        return "\n".join(summary)

    def _llm_data_analysis(self, variables: List[str],
                           data_summary: str) -> List[Tuple[str, str]]:
        """Use LLM to propose structure based on data patterns"""

        prompt = f"""Analyze this data to identify causal relationships:

Variables: {', '.join(variables)}

Data Summary:
{data_summary}

Based on the correlations and distributions, identify likely causal edges.
Consider that correlation doesn't imply causation, but strong correlations
might suggest direct or indirect causal paths.

Output ONLY a JSON list of directed edges: [["parent", "child"], ...]"""

        try:
            response = self.client.generate(
                model=self.model,
                prompt=prompt,
                options={"temperature": 0.1}
            )

            result = response['response'].strip()
            if "```" in result:
                result = result.split("```")[1].replace("json", "").strip()

            edges = json.loads(result)
            return [tuple(e) for e in edges if len(e) == 2]

        except Exception as e:
            print(f"LLM data analysis failed: {e}")
            return []

    def _classical_structure_learning(self, data: pd.DataFrame) -> List[Tuple[str, str]]:
        """Use classical BN structure learning algorithms"""

        try:
            # Use BIC score with hill climbing
            hc = HillClimbSearch(data)
            model = hc.estimate()
            return list(model.edges())
        except Exception as e:
            print(f"Classical learning failed: {e}")
            return []

    def _hybrid_approach(self, data: pd.DataFrame,
                        llm_edges: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
        """Combine LLM suggestions with data-driven refinement"""

        # Start with LLM edges as prior
        G = nx.DiGraph(llm_edges)

        # Score each edge using data
        refined_edges = []

        for edge in llm_edges:
            # Simple validation: check if edge improves BIC
            with_edge = DiscreteBayesianNetwork([edge])
            try:
                # This is simplified - in practice would need full model comparison
                refined_edges.append(edge)
            except:
                pass

        # Add edges suggested by data that LLM missed
        hc_edges = self._classical_structure_learning(data)
        for edge in hc_edges:
            if edge not in refined_edges:
                # Could add if it doesn't create cycle
                test_edges = refined_edges + [edge]
                G_test = nx.DiGraph(test_edges)
                if nx.is_directed_acyclic_graph(G_test):
                    refined_edges.append(edge)

        return refined_edges

    def _remove_cycles(self, edges: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
        """Remove cycles from edge list to ensure DAG"""

        G = nx.DiGraph(edges)
        if nx.is_directed_acyclic_graph(G):
            return edges

        # Find and remove back edges
        try:
            # Use topological sort to identify valid edges
            topo_order = list(nx.topological_sort(G))
            order_map = {node: i for i, node in enumerate(topo_order)}

            valid_edges = []
            for u, v in edges:
                if u in order_map and v in order_map:
                    if order_map[u] < order_map[v]:
                        valid_edges.append((u, v))
            return valid_edges
        except nx.NetworkXError:
            # If topological sort fails, remove edges greedily
            valid_edges = []
            for edge in edges:
                test_edges = valid_edges + [edge]
                G_test = nx.DiGraph(test_edges)
                if nx.is_directed_acyclic_graph(G_test):
                    valid_edges.append(edge)
            return valid_edges

    def visualize_structure(self, edges: List[Tuple[str, str]],
                           save_path: Optional[str] = None):
        """Visualize the generated structure"""

        import matplotlib.pyplot as plt

        G = nx.DiGraph(edges)

        plt.figure(figsize=(12, 8))
        pos = nx.spring_layout(G, k=2, iterations=50)

        nx.draw_networkx_nodes(G, pos, node_color='lightblue',
                             node_size=2000, alpha=0.9)
        nx.draw_networkx_labels(G, pos, font_size=10, font_weight='bold')
        nx.draw_networkx_edges(G, pos, edge_color='gray',
                             arrows=True, arrowsize=20, arrowstyle='->')

        plt.title("Generated Bayesian Network Structure")
        plt.axis('off')

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        else:
            plt.show()

        return G