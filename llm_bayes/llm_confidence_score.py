#!/usr/bin/env python3
"""
Mathematical definition and implementation of LLM confidence score for structure proposals.

The LLM_confidence(G) score in Equation 1 is formally defined as a combination of:
1. Semantic coherence of proposed edges
2. Token-level probabilities from the LLM
3. Consistency across multiple prompting strategies
"""

import numpy as np
import networkx as nx
from typing import List, Tuple, Dict, Any
import json
from dataclasses import dataclass


@dataclass
class EdgeConfidence:
    """Confidence score for a single edge"""
    edge: Tuple[str, str]
    semantic_score: float  # Based on variable name/description similarity
    token_probability: float  # LLM's token-level probability
    consistency_score: float  # Consistency across multiple prompts
    total_confidence: float  # Combined score


class LLMConfidenceScorer:
    """
    Formal definition and computation of LLM confidence scores for DAG structures.

    The confidence score LLM_confidence(G) for a graph G is defined as:

    LLM_confidence(G) = Σ_{e ∈ E} w(e) · c(e) / |E|

    Where:
    - E is the set of edges in G
    - w(e) is the semantic weight of edge e
    - c(e) is the confidence score for edge e
    - |E| is the number of edges

    The confidence score c(e) for an individual edge e = (u, v) is:

    c(e) = α · P_token(e) + β · S_semantic(u, v) + γ · C_consistency(e)

    Where:
    - P_token(e): Token-level probability from LLM generation
    - S_semantic(u, v): Semantic coherence between variables u and v
    - C_consistency(e): Consistency score across multiple prompts
    - α, β, γ: Weighting parameters (α + β + γ = 1)
    """

    def __init__(self, alpha: float = 0.4, beta: float = 0.3, gamma: float = 0.3):
        """
        Initialize confidence scorer with weighting parameters.

        Args:
            alpha: Weight for token probability (default: 0.4)
            beta: Weight for semantic coherence (default: 0.3)
            gamma: Weight for consistency (default: 0.3)
        """
        assert abs(alpha + beta + gamma - 1.0) < 1e-6, "Weights must sum to 1"
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

    def compute_token_probability(self, llm_output: Dict[str, Any]) -> Dict[Tuple[str, str], float]:
        """
        Extract token-level probabilities from LLM output.

        For each proposed edge, we compute the geometric mean of token probabilities
        for the tokens representing that edge in the LLM's output.

        Args:
            llm_output: LLM output with token probabilities

        Returns:
            Dictionary mapping edges to probability scores
        """
        edge_probs = {}

        # In practice, this would parse actual LLM logprobs
        # For demonstration, we simulate based on output structure
        if 'edges' in llm_output:
            for edge_data in llm_output['edges']:
                edge = (edge_data['from'], edge_data['to'])

                # Simulated token probability calculation
                # In production, extract actual logprobs from LLM API
                if 'token_probs' in edge_data:
                    # Geometric mean of token probabilities
                    probs = np.array(edge_data['token_probs'])
                    edge_probs[edge] = np.exp(np.mean(np.log(probs + 1e-10)))
                else:
                    # Default probability if not available
                    edge_probs[edge] = 0.5

        return edge_probs

    def compute_semantic_coherence(self, u: str, v: str,
                                   var_descriptions: Dict[str, str] = None) -> float:
        """
        Compute semantic coherence between two variables.

        This measures how semantically related two variables are based on:
        1. Variable name similarity
        2. Description similarity (if provided)
        3. Domain knowledge patterns

        Args:
            u: Source variable name
            v: Target variable name
            var_descriptions: Optional descriptions of variables

        Returns:
            Semantic coherence score in [0, 1]
        """
        score = 0.0

        # 1. Name-based similarity
        # Check for common patterns in variable naming
        common_patterns = [
            ('cause', 'effect'),
            ('parent', 'child'),
            ('input', 'output'),
            ('predictor', 'outcome')
        ]

        for pattern_a, pattern_b in common_patterns:
            if pattern_a in u.lower() and pattern_b in v.lower():
                score += 0.3
                break

        # 2. Hierarchical relationships
        # Check if variables suggest hierarchical structure
        if any(prefix in u.lower() for prefix in ['high', 'upstream', 'early']):
            if any(suffix in v.lower() for suffix in ['low', 'downstream', 'late']):
                score += 0.2

        # 3. Description-based similarity (if available)
        if var_descriptions and u in var_descriptions and v in var_descriptions:
            desc_u = var_descriptions[u].lower()
            desc_v = var_descriptions[v].lower()

            # Check for causal keywords
            causal_keywords = ['causes', 'affects', 'influences', 'determines', 'leads to']
            for keyword in causal_keywords:
                if keyword in desc_u or keyword in desc_v:
                    score += 0.2
                    break

            # Check for shared domain terms
            terms_u = set(desc_u.split())
            terms_v = set(desc_v.split())
            overlap = len(terms_u.intersection(terms_v))
            if overlap > 0:
                score += min(0.3, overlap * 0.1)

        # 4. Domain-specific patterns
        medical_causal_pairs = [
            ('smoking', 'cancer'),
            ('infection', 'fever'),
            ('treatment', 'outcome')
        ]

        for cause_pattern, effect_pattern in medical_causal_pairs:
            if cause_pattern in u.lower() and effect_pattern in v.lower():
                score += 0.5
                break

        return min(1.0, score)  # Ensure score is in [0, 1]

    def compute_consistency_score(self, edge: Tuple[str, str],
                                 multiple_proposals: List[nx.DiGraph]) -> float:
        """
        Compute consistency score for an edge across multiple LLM proposals.

        Consistency is measured as the fraction of proposals that include the edge.

        Args:
            edge: Edge to evaluate
            multiple_proposals: List of proposed DAGs from different prompts

        Returns:
            Consistency score in [0, 1]
        """
        if not multiple_proposals:
            return 0.5  # Default if no multiple proposals

        count = sum(1 for G in multiple_proposals if G.has_edge(*edge))
        return count / len(multiple_proposals)

    def compute_edge_confidence(self, edge: Tuple[str, str],
                               token_prob: float,
                               semantic_score: float,
                               consistency_score: float) -> EdgeConfidence:
        """
        Compute total confidence score for a single edge.

        Args:
            edge: The edge (u, v)
            token_prob: Token-level probability
            semantic_score: Semantic coherence score
            consistency_score: Cross-prompt consistency

        Returns:
            EdgeConfidence object with detailed scores
        """
        total = (self.alpha * token_prob +
                self.beta * semantic_score +
                self.gamma * consistency_score)

        return EdgeConfidence(
            edge=edge,
            semantic_score=semantic_score,
            token_probability=token_prob,
            consistency_score=consistency_score,
            total_confidence=total
        )

    def compute_graph_confidence(self, G: nx.DiGraph,
                                llm_output: Dict[str, Any] = None,
                                var_descriptions: Dict[str, str] = None,
                                multiple_proposals: List[nx.DiGraph] = None) -> float:
        """
        Compute overall confidence score for a proposed DAG.

        This is the LLM_confidence(G) used in Equation 1 of the paper.

        Args:
            G: Proposed DAG
            llm_output: LLM output with token probabilities
            var_descriptions: Variable descriptions
            multiple_proposals: Multiple proposal graphs for consistency

        Returns:
            Overall confidence score for the graph
        """
        if G.number_of_edges() == 0:
            return 0.0

        edge_confidences = []

        # Get token probabilities
        token_probs = {}
        if llm_output:
            token_probs = self.compute_token_probability(llm_output)

        # Compute confidence for each edge
        for edge in G.edges():
            # Token probability
            token_prob = token_probs.get(edge, 0.5)  # Default 0.5 if not available

            # Semantic coherence
            semantic_score = self.compute_semantic_coherence(
                edge[0], edge[1], var_descriptions
            )

            # Consistency score
            consistency_score = 0.5  # Default
            if multiple_proposals:
                consistency_score = self.compute_consistency_score(edge, multiple_proposals)

            # Compute edge confidence
            edge_conf = self.compute_edge_confidence(
                edge, token_prob, semantic_score, consistency_score
            )

            edge_confidences.append(edge_conf.total_confidence)

        # Graph confidence is the mean of edge confidences
        # Weighted by edge importance (could be modified)
        return np.mean(edge_confidences)

    def compute_weighted_score(self, graph_confidence: float, bic_score: float,
                              llm_weight: float = 0.4) -> float:
        """
        Compute the weighted score from Equation 1.

        Score(G) = llm_weight × LLM_confidence(G) + (1 - llm_weight) × BIC(G|D)

        Args:
            graph_confidence: LLM confidence score
            bic_score: BIC score from data
            llm_weight: Weight for LLM component (0.4 in paper)

        Returns:
            Combined weighted score
        """
        # Normalize BIC score to [0, 1] range for combination
        # BIC is typically negative, with less negative being better
        normalized_bic = 1.0 / (1.0 + np.exp(-bic_score / 1000))

        return llm_weight * graph_confidence + (1 - llm_weight) * normalized_bic


def demonstrate_confidence_calculation():
    """
    Demonstration of how LLM confidence scores are calculated.
    """
    print("LLM Confidence Score Calculation Demonstration")
    print("=" * 60)

    # Create a sample graph
    G = nx.DiGraph()
    G.add_edges_from([
        ('smoking', 'lung_cancer'),
        ('smoking', 'bronchitis'),
        ('pollution', 'bronchitis'),
        ('bronchitis', 'dyspnea')
    ])

    # Variable descriptions
    var_descriptions = {
        'smoking': 'Patient smoking status',
        'lung_cancer': 'Presence of lung cancer',
        'bronchitis': 'Chronic bronchitis condition',
        'pollution': 'Exposure to air pollution',
        'dyspnea': 'Shortness of breath symptom'
    }

    # Simulated LLM output with token probabilities
    llm_output = {
        'edges': [
            {'from': 'smoking', 'to': 'lung_cancer', 'token_probs': [0.95, 0.92, 0.88]},
            {'from': 'smoking', 'to': 'bronchitis', 'token_probs': [0.91, 0.89, 0.85]},
            {'from': 'pollution', 'to': 'bronchitis', 'token_probs': [0.82, 0.79, 0.77]},
            {'from': 'bronchitis', 'to': 'dyspnea', 'token_probs': [0.88, 0.86, 0.84]}
        ]
    }

    # Create scorer
    scorer = LLMConfidenceScorer()

    # Compute graph confidence
    confidence = scorer.compute_graph_confidence(
        G,
        llm_output=llm_output,
        var_descriptions=var_descriptions
    )

    print(f"\nGraph structure:")
    for edge in G.edges():
        print(f"  {edge[0]} → {edge[1]}")

    print(f"\nLLM_confidence(G) = {confidence:.3f}")

    # Show detailed edge scores
    print("\nDetailed edge confidence scores:")
    token_probs = scorer.compute_token_probability(llm_output)

    for edge in G.edges():
        token_prob = token_probs.get(edge, 0.5)
        semantic_score = scorer.compute_semantic_coherence(
            edge[0], edge[1], var_descriptions
        )

        print(f"\n  Edge: {edge[0]} → {edge[1]}")
        print(f"    Token probability: {token_prob:.3f}")
        print(f"    Semantic coherence: {semantic_score:.3f}")
        print(f"    Combined: {scorer.alpha * token_prob + scorer.beta * semantic_score:.3f}")

    # Example of weighted score calculation
    print("\nWeighted Score Calculation (Equation 1):")
    bic_score = -1250.5  # Example BIC score
    llm_weight = 0.4

    weighted_score = scorer.compute_weighted_score(
        confidence, bic_score, llm_weight
    )

    print(f"  LLM_confidence(G) = {confidence:.3f}")
    print(f"  BIC(G|D) = {bic_score:.1f}")
    print(f"  Weight α = {llm_weight}")
    print(f"  Final Score(G) = {weighted_score:.3f}")


if __name__ == "__main__":
    demonstrate_confidence_calculation()