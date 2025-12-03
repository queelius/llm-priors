"""
Hybrid LLM-Bayesian Network System
Actually implements what the paper describes
"""

import numpy as np
import pandas as pd
import networkx as nx
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass
import json
import time
from pathlib import Path

from pgmpy.estimators import HillClimbSearch, BIC, K2, BDeu
from pgmpy.estimators import PC
try:
    from pgmpy.estimators import GES
except ImportError:
    # Older versions might not have GES
    GES = None
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.inference import VariableElimination
import ollama


@dataclass
class HybridConfig:
    """Configuration for hybrid system"""
    llm_host: str = "http://localhost:11434"
    llm_model: str = "qwen2.5vl:latest"
    structure_learning_algorithm: str = "hill_climb"  # hill_climb, pc, ges
    scoring_method: str = "bic"  # bic, k2, bdeu
    max_iterations: int = 100
    use_llm_proposal: bool = True
    use_data_refinement: bool = True
    llm_weight: float = 0.3  # Weight for LLM edges (0.3 = favor data-driven)
    integration_mode: str = "weighted"  # "weighted" or "union"
    temperature: float = 0.7
    few_shot_examples: int = 3
    n_llm_samples: int = 1  # Number of LLM structure proposals to try


class HybridBayesianNetwork:
    """
    Actual implementation of the hybrid LLM-Bayesian Network system
    """

    def __init__(self, config: HybridConfig = None):
        self.config = config or HybridConfig()
        self.client = ollama.Client(host=self.config.llm_host)

        # Components
        self.llm_structures = []  # Multiple LLM proposals
        self.llm_structure = None  # Best LLM proposal (for compatibility)
        self.data_structure = None
        self.final_structure = None
        self.model = None

        # Metrics
        self.metrics = {
            'llm_time': 0,
            'data_time': 0,
            'refinement_time': 0,
            'total_time': 0,
            'llm_edges': 0,
            'data_edges': 0,
            'final_edges': 0
        }

    def learn_structure(self,
                       data: pd.DataFrame,
                       variable_descriptions: Dict[str, str] = None) -> DiscreteBayesianNetwork:
        """
        Main hybrid structure learning method

        Args:
            data: Observational data
            variable_descriptions: Optional descriptions of variables for LLM

        Returns:
            Learned Bayesian Network
        """
        start_time = time.time()
        variables = list(data.columns)

        print(f"\n{'='*60}")
        print("HYBRID STRUCTURE LEARNING")
        print(f"{'='*60}")
        print(f"Variables: {variables}")
        print(f"Samples: {len(data)}")
        print(f"Config: LLM={self.config.use_llm_proposal}, Data={self.config.use_data_refinement}")

        # Step 1: LLM Structure Proposal(s)
        if self.config.use_llm_proposal:
            n_samples = self.config.n_llm_samples
            print(f"\n📊 Step 1: LLM Structure Proposal ({n_samples} sample{'s' if n_samples > 1 else ''})")
            llm_start = time.time()

            self.llm_structures = []
            for i in range(n_samples):
                structure = self._llm_propose_structure(variables, variable_descriptions)
                self.llm_structures.append(structure)
                if n_samples > 1:
                    print(f"   Sample {i+1}: {len(structure.edges())} edges")

            self.metrics['llm_time'] = time.time() - llm_start
            self.llm_structure = self.llm_structures[0]  # Default to first for compatibility
            self.metrics['llm_edges'] = len(self.llm_structure.edges())
            print(f"   LLM proposed {self.metrics['llm_edges']} edges in {self.metrics['llm_time']:.2f}s")

        # Step 2: Data-Driven Structure Learning
        if self.config.use_data_refinement:
            print("\n📈 Step 2: Data-Driven Structure Learning")
            data_start = time.time()
            self.data_structure = self._data_driven_learning(data)
            self.metrics['data_time'] = time.time() - data_start
            self.metrics['data_edges'] = len(self.data_structure.edges())
            print(f"   Data found {self.metrics['data_edges']} edges in {self.metrics['data_time']:.2f}s")

        # Step 3: Hybrid Integration
        print("\n🔄 Step 3: Hybrid Integration")
        refine_start = time.time()
        self.final_structure = self._integrate_structures(data)
        self.metrics['refinement_time'] = time.time() - refine_start
        self.metrics['final_edges'] = len(self.final_structure.edges())
        print(f"   Final structure has {self.metrics['final_edges']} edges")

        # Create final model
        self.model = DiscreteBayesianNetwork(self.final_structure.edges())
        self.model.fit(data)

        self.metrics['total_time'] = time.time() - start_time
        print(f"\n✅ Total time: {self.metrics['total_time']:.2f}s")

        return self.model

    def _llm_propose_structure(self,
                              variables: List[str],
                              descriptions: Dict[str, str] = None) -> nx.DiGraph:
        """
        Use LLM to propose initial DAG structure
        """
        # Build prompt with few-shot examples
        prompt = self._build_structure_prompt(variables, descriptions)

        try:
            response = self.client.generate(
                model=self.config.llm_model,
                prompt=prompt,
                options={'temperature': self.config.temperature}
            )

            # Parse LLM response to extract edges
            edges = self._parse_llm_response(response['response'], variables)

            # Create DAG
            G = nx.DiGraph()
            G.add_nodes_from(variables)
            G.add_edges_from(edges)

            # Ensure it's a DAG (remove cycles if any)
            if not nx.is_directed_acyclic_graph(G):
                G = self._remove_cycles(G)

            return G

        except Exception as e:
            print(f"   ⚠️ LLM proposal failed: {e}")
            # Return empty graph as fallback
            G = nx.DiGraph()
            G.add_nodes_from(variables)
            return G

    def _data_driven_learning(self, data: pd.DataFrame) -> nx.DiGraph:
        """
        Classical structure learning from data.

        When multiple LLM proposals are available, runs hill climbing from each
        and keeps the best result (highest BIC score).

        # TODO: Implement tabu search - maintain list of recently visited states
        #       to avoid cycling back to them
        # TODO: Implement simulated annealing - accept worse moves with decreasing
        #       probability to escape local optima
        # TODO: Implement beam search - maintain top-k candidates instead of
        #       just the single best structure
        """
        if self.config.structure_learning_algorithm == "hill_climb":
            # Hill Climbing with specified scoring
            if self.config.scoring_method == "bic":
                scoring = BIC(data)
            elif self.config.scoring_method == "k2":
                scoring = K2(data)
            else:
                scoring = BDeu(data)

            hc = HillClimbSearch(data)
            from pgmpy.base import DAG

            best_model = None
            best_score = float('-inf')
            data_vars = set(data.columns)

            # Get starting points: LLM proposals or empty
            if self.llm_structures:
                starting_points = self.llm_structures
            else:
                starting_points = [None]  # Empty start

            # Try hill climbing from each LLM proposal
            for i, llm_struct in enumerate(starting_points):
                if llm_struct is not None and len(llm_struct.edges()) > 0:
                    start_dag = DAG()
                    start_dag.add_nodes_from(data.columns)
                    for edge in llm_struct.edges():
                        if edge[0] in data_vars and edge[1] in data_vars:
                            start_dag.add_edge(edge[0], edge[1])
                else:
                    start_dag = None

                candidate_model = hc.estimate(
                    scoring_method=scoring,
                    start_dag=start_dag,
                    max_iter=self.config.max_iterations
                )
                candidate_score = scoring.score(candidate_model)

                # Keep if better (higher score = better for BIC in pgmpy)
                if candidate_score > best_score:
                    best_model = candidate_model
                    best_score = candidate_score
                    # Update which LLM structure was best
                    if llm_struct is not None:
                        self.llm_structure = llm_struct

                if len(starting_points) > 1:
                    print(f"      Prior {i+1}: score={candidate_score:.2f}, edges={len(candidate_model.edges())}")

            G = nx.DiGraph(best_model.edges())
            G.add_nodes_from(data.columns)  # Ensure all variables included

        elif self.config.structure_learning_algorithm == "pc":
            # PC Algorithm (constraint-based)
            pc = PC(data)
            skeleton = pc.estimate()
            G = nx.DiGraph(skeleton.edges())

        elif self.config.structure_learning_algorithm == "ges":
            # Greedy Equivalence Search
            ges = GES(data)
            model = ges.estimate()
            G = nx.DiGraph(model.edges())

        else:
            raise ValueError(f"Unknown algorithm: {self.config.structure_learning_algorithm}")

        return G

    def _integrate_structures(self, data: pd.DataFrame) -> nx.DiGraph:
        """
        Integrate LLM and data-driven structures
        """
        if self.llm_structure and self.data_structure:
            # Weighted combination
            return self._weighted_combination(data)
        elif self.llm_structure:
            return self.llm_structure
        elif self.data_structure:
            return self.data_structure
        else:
            # Empty graph
            G = nx.DiGraph()
            G.add_nodes_from(data.columns)
            return G

    def _weighted_combination(self, data: pd.DataFrame) -> nx.DiGraph:
        """
        Combine LLM and data structures.

        Modes:
        - "weighted": Include edges based on llm_weight threshold
        - "union": Include all edges from both structures
        """
        variables = list(data.columns)

        llm_edges = set(self.llm_structure.edges())
        data_edges = set(self.data_structure.edges())

        if self.config.integration_mode == "union":
            # Union: include all edges from both
            final_edges = list(llm_edges | data_edges)
        else:
            # Weighted: threshold-based inclusion
            common_edges = llm_edges & data_edges
            llm_only = llm_edges - data_edges
            data_only = data_edges - llm_edges

            # Start with common edges (always included)
            final_edges = list(common_edges)

            # Add LLM-only edges if LLM weight is high
            if self.config.llm_weight > 0.5:
                final_edges.extend(llm_only)

            # Add data-only edges if data weight is high
            if (1 - self.config.llm_weight) > 0.5:
                final_edges.extend(data_only)

            # Fallback: if no edges, use data edges
            if not final_edges:
                final_edges = list(data_edges)

        # Create final DAG
        G = nx.DiGraph()
        G.add_nodes_from(variables)
        G.add_edges_from(final_edges)

        # Ensure it's a DAG
        if not nx.is_directed_acyclic_graph(G):
            G = self._remove_cycles(G)

        return G

    def _build_structure_prompt(self,
                               variables: List[str],
                               descriptions: Dict[str, str] = None) -> str:
        """
        Build prompt for LLM structure proposal
        """
        prompt = """You are an expert in Bayesian Networks and causal reasoning.
Given a set of variables, propose a directed acyclic graph (DAG) structure that represents
plausible causal relationships between them.

IMPORTANT: Use the EXACT variable names provided. Do not rename or paraphrase them.

EXAMPLES:

Variables: [smoke, cancer, xray, dysp]
DAG:
smoke -> cancer
cancer -> xray
cancer -> dysp

Variables: [rain, sprinkler, wet_grass, slippery]
DAG:
rain -> wet_grass
sprinkler -> wet_grass
wet_grass -> slippery

YOUR TASK:
"""

        prompt += f"\nVariables: {variables}\n"

        if descriptions:
            prompt += "\nVariable Descriptions:\n"
            for var, desc in descriptions.items():
                prompt += f"  {var}: {desc}\n"

        prompt += """
Propose a DAG structure using ONLY the exact variable names listed above.
List each edge on a separate line in the format "parent -> child".
Only include edges you are confident about. Ensure no cycles.

DAG:
"""

        return prompt

    def _parse_llm_response(self, response: str, variables: List[str]) -> List[Tuple[str, str]]:
        """
        Parse LLM response to extract edges
        """
        edges = []
        lines = response.strip().split('\n')

        for line in lines:
            # Look for arrow patterns
            if '->' in line:
                parts = line.split('->')
                if len(parts) == 2:
                    parent = parts[0].strip()
                    child = parts[1].strip()

                    # Clean up variable names
                    parent = parent.strip('`"\'')
                    child = child.strip('`"\'')

                    # Check if both are valid variables
                    if parent in variables and child in variables:
                        edges.append((parent, child))

        return edges

    def _remove_cycles(self, G: nx.DiGraph) -> nx.DiGraph:
        """
        Remove cycles from graph to ensure DAG property
        """
        # Find strongly connected components
        sccs = list(nx.strongly_connected_components(G))

        # For each SCC with more than one node, remove edges to break cycles
        for scc in sccs:
            if len(scc) > 1:
                # Find edges within SCC
                subgraph = G.subgraph(scc)
                edges_to_remove = []

                # Remove edge with lowest betweenness centrality
                if len(subgraph.edges()) > 0:
                    edge_betweenness = nx.edge_betweenness_centrality(subgraph)
                    if edge_betweenness:
                        min_edge = min(edge_betweenness, key=edge_betweenness.get)
                        edges_to_remove.append(min_edge)

                # Remove edges
                for edge in edges_to_remove:
                    G.remove_edge(*edge)

        # Verify it's now a DAG
        if not nx.is_directed_acyclic_graph(G):
            # If still has cycles, use topological approach
            G = self._force_dag(G)

        return G

    def _force_dag(self, G: nx.DiGraph) -> nx.DiGraph:
        """
        Force graph to be a DAG by ordering nodes
        """
        # Create node ordering based on degree
        nodes = list(G.nodes())
        in_degrees = dict(G.in_degree())
        nodes.sort(key=lambda x: in_degrees[x])

        # Create new DAG preserving only forward edges
        dag = nx.DiGraph()
        dag.add_nodes_from(nodes)

        for i, u in enumerate(nodes):
            for j, v in enumerate(nodes[i+1:], i+1):
                if G.has_edge(u, v):
                    dag.add_edge(u, v)

        return dag

    def predict_proba(self, evidence: Dict[str, Any]) -> Dict[str, pd.DataFrame]:
        """
        Perform probabilistic inference
        """
        if not self.model:
            raise ValueError("Model not trained yet. Call learn_structure first.")

        inference = VariableElimination(self.model)

        # Query all variables not in evidence
        query_vars = [v for v in self.model.nodes() if v not in evidence]

        results = {}
        for var in query_vars:
            result = inference.query([var], evidence=evidence)
            results[var] = result.to_dataframe()

        return results

    def get_metrics(self) -> Dict[str, Any]:
        """
        Get learning metrics
        """
        return self.metrics

    def visualize(self, save_path: str = None):
        """
        Visualize the learned structure
        """
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        structures = [
            (self.llm_structure, "LLM Proposal", axes[0]),
            (self.data_structure, "Data-Driven", axes[1]),
            (self.final_structure, "Final Hybrid", axes[2])
        ]

        for G, title, ax in structures:
            if G and len(G.nodes()) > 0:
                pos = nx.spring_layout(G, k=2, iterations=50)
                nx.draw(G, pos, ax=ax, with_labels=True,
                       node_color='lightblue', node_size=1500,
                       font_size=10, font_weight='bold',
                       arrows=True, arrowsize=20,
                       edge_color='gray', arrowstyle='->')
                ax.set_title(f"{title}\n({len(G.edges())} edges)", fontweight='bold')
            else:
                ax.text(0.5, 0.5, f"No {title}", ha='center', va='center')
                ax.set_title(title)

            ax.axis('off')

        plt.suptitle("Hybrid Structure Learning Results", fontsize=14, fontweight='bold')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Visualization saved to {save_path}")

        plt.show()