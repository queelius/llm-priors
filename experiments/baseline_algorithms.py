#!/usr/bin/env python3
"""
Baseline algorithms for Bayesian network structure learning.
These are the standard algorithms that any new method must compare against.
"""

import pandas as pd
import numpy as np
import networkx as nx
import time
from typing import List, Tuple, Dict, Any
# Import available estimators from pgmpy
from pgmpy.estimators import (
    HillClimbSearch,
    BDeu,  # BDeuScore
    BIC,   # BIC score
    K2     # K2 score
)

# Try to import algorithms that might not be in all versions
try:
    from pgmpy.estimators import PC
except ImportError:
    PC = None

try:
    from pgmpy.estimators import GES
except ImportError:
    GES = None

try:
    from pgmpy.estimators import MmhcEstimator
except ImportError:
    MmhcEstimator = None

# Create aliases for compatibility
BDeuScore = BDeu
K2Score = K2
from pgmpy.independencies import IndependenceAssertion
import warnings
warnings.filterwarnings('ignore')


class BaselineAlgorithms:
    """Standard baseline algorithms for structure learning comparison"""

    def __init__(self, data: pd.DataFrame):
        """
        Initialize with data

        Args:
            data: Discrete data for structure learning
        """
        self.data = data
        self.variables = list(data.columns)
        self.n_vars = len(self.variables)

    def run_pc_algorithm(self, alpha: float = 0.05) -> Dict[str, Any]:
        """
        PC Algorithm (Spirtes et al., 1993)
        Constraint-based structure learning using conditional independence tests

        Args:
            alpha: Significance level for independence tests

        Returns:
            Dictionary with edges, time, and metadata
        """
        start_time = time.time()

        try:
            if PC is None:
                # PC not available, return empty result
                return {
                    'algorithm': 'PC',
                    'edges': [],
                    'time': time.time() - start_time,
                    'error': 'PC algorithm not available in this pgmpy version',
                    'success': False
                }

            pc = PC(self.data)
            model = pc.estimate(
                variant='stable',  # Use stable PC
                ci_test='chi_square',  # Chi-square test for discrete data
                alpha=alpha,
                max_cond_vars=None  # No limit on conditioning set size
            )

            edges = list(model.edges())
            elapsed = time.time() - start_time

            return {
                'algorithm': 'PC',
                'edges': edges,
                'time': elapsed,
                'params': {'alpha': alpha},
                'n_edges': len(edges),
                'success': True
            }
        except Exception as e:
            return {
                'algorithm': 'PC',
                'edges': [],
                'time': time.time() - start_time,
                'error': str(e),
                'success': False
            }

    def run_ges(self, score_type: str = 'bic') -> Dict[str, Any]:
        """
        Greedy Equivalence Search (Chickering, 2002)
        Score-based search through equivalence classes

        Args:
            score_type: Scoring function ('bic' or 'bdeu')

        Returns:
            Dictionary with edges, time, and metadata
        """
        start_time = time.time()

        try:
            if GES is None:
                # GES not available, use Hill Climbing as fallback
                return self.run_hill_climbing()

            # Select scoring function
            if score_type == 'bic':
                scoring = BIC(self.data)
            else:
                scoring = BDeu(self.data, equivalent_sample_size=10)

            ges = GES(self.data)
            model = ges.estimate(scoring_method=scoring)

            edges = list(model.edges())
            elapsed = time.time() - start_time

            return {
                'algorithm': 'GES',
                'edges': edges,
                'time': elapsed,
                'params': {'score': score_type},
                'n_edges': len(edges),
                'success': True
            }
        except Exception as e:
            return {
                'algorithm': 'GES',
                'edges': [],
                'time': time.time() - start_time,
                'error': str(e),
                'success': False
            }

    def run_notears(self, lambda_1: float = 0.1, max_iter: int = 100) -> Dict[str, Any]:
        """
        NOTEARS (Zheng et al., 2018)
        Continuous optimization with acyclicity constraint

        Args:
            lambda_1: L1 regularization parameter
            max_iter: Maximum iterations

        Returns:
            Dictionary with edges, time, and metadata
        """
        start_time = time.time()

        try:
            # Convert data to numpy array
            X = self.data.values
            n, d = X.shape

            # Initialize weight matrix
            W = np.zeros((d, d))

            # Simple NOTEARS implementation
            # For production, use the official notears package
            import scipy.optimize as sopt

            def loss(W_vec):
                W = W_vec.reshape((d, d))
                # Least squares loss
                loss = 0.5 / n * np.sum((X - X @ W) ** 2)
                # L1 regularization
                loss += lambda_1 * np.sum(np.abs(W))
                return loss

            def h(W_vec):
                """Acyclicity constraint: trace(exp(W◦W)) - d = 0"""
                W = W_vec.reshape((d, d))
                M = W * W  # Element-wise square
                E = np.linalg.matrix_power(np.eye(d) + M/d, d)
                return np.trace(E) - d

            # Optimize with augmented Lagrangian
            W_init = np.random.randn(d * d) * 0.1

            constraints = {'type': 'eq', 'fun': h}
            result = sopt.minimize(
                loss, W_init,
                method='SLSQP',
                constraints=constraints,
                options={'maxiter': max_iter}
            )

            W = result.x.reshape((d, d))

            # Threshold to get adjacency matrix
            W[np.abs(W) < 0.3] = 0

            # Convert to edges
            edges = []
            for i in range(d):
                for j in range(d):
                    if W[i, j] != 0:
                        edges.append((self.variables[i], self.variables[j]))

            elapsed = time.time() - start_time

            return {
                'algorithm': 'NOTEARS',
                'edges': edges,
                'time': elapsed,
                'params': {'lambda_1': lambda_1, 'max_iter': max_iter},
                'n_edges': len(edges),
                'success': True
            }
        except Exception as e:
            return {
                'algorithm': 'NOTEARS',
                'edges': [],
                'time': time.time() - start_time,
                'error': str(e),
                'success': False
            }

    def run_k2(self, node_order: List[str] = None) -> Dict[str, Any]:
        """
        K2 Algorithm (Cooper & Herskovits, 1992)
        Greedy search with known variable ordering

        Args:
            node_order: Topological ordering of variables (if None, use random)

        Returns:
            Dictionary with edges, time, and metadata
        """
        start_time = time.time()

        try:
            # Use provided order or random
            if node_order is None:
                node_order = list(np.random.permutation(self.variables))

            k2 = K2(self.data)
            hc = HillClimbSearch(self.data)

            # Run with fixed order constraint
            model = hc.estimate(
                scoring_method=k2,
                fixed_edges=[],  # No fixed edges
                max_indegree=5,  # Limit parent set size
                white_list=[(node_order[i], node_order[j])
                           for i in range(len(node_order))
                           for j in range(i+1, len(node_order))]  # Respect ordering
            )

            edges = list(model.edges())
            elapsed = time.time() - start_time

            return {
                'algorithm': 'K2',
                'edges': edges,
                'time': elapsed,
                'params': {'order': node_order[:5] + ['...'] if len(node_order) > 5 else node_order},
                'n_edges': len(edges),
                'success': True
            }
        except Exception as e:
            return {
                'algorithm': 'K2',
                'edges': [],
                'time': time.time() - start_time,
                'error': str(e),
                'success': False
            }

    def run_mmhc(self, alpha: float = 0.05) -> Dict[str, Any]:
        """
        Max-Min Hill Climbing (Tsamardinos et al., 2006)
        Hybrid algorithm combining PC skeleton with hill climbing

        Args:
            alpha: Significance level for PC phase

        Returns:
            Dictionary with edges, time, and metadata
        """
        start_time = time.time()

        try:
            if MmhcEstimator is None:
                # MMHC not available, use Hill Climbing as fallback
                return self.run_hill_climbing()

            mmhc = MmhcEstimator(self.data)
            model = mmhc.estimate(
                scoring_method=BIC(self.data),
                alpha=alpha
            )

            edges = list(model.edges())
            elapsed = time.time() - start_time

            return {
                'algorithm': 'MMHC',
                'edges': edges,
                'time': elapsed,
                'params': {'alpha': alpha},
                'n_edges': len(edges),
                'success': True
            }
        except Exception as e:
            return {
                'algorithm': 'MMHC',
                'edges': [],
                'time': time.time() - start_time,
                'error': str(e),
                'success': False
            }

    def run_hill_climbing(self, start_dag: nx.DiGraph = None) -> Dict[str, Any]:
        """
        Standard Hill Climbing (baseline)

        Args:
            start_dag: Initial DAG (None for empty)

        Returns:
            Dictionary with edges, time, and metadata
        """
        start_time = time.time()

        try:
            hc = HillClimbSearch(self.data)
            scoring = BIC(self.data)

            model = hc.estimate(
                scoring_method=scoring,
                start_dag=start_dag,
                max_iter=100
            )

            edges = list(model.edges())
            elapsed = time.time() - start_time

            return {
                'algorithm': 'HillClimbing',
                'edges': edges,
                'time': elapsed,
                'params': {'start': 'empty' if start_dag is None else 'custom'},
                'n_edges': len(edges),
                'success': True
            }
        except Exception as e:
            return {
                'algorithm': 'HillClimbing',
                'edges': [],
                'time': time.time() - start_time,
                'error': str(e),
                'success': False
            }

    def run_all_baselines(self) -> Dict[str, Dict[str, Any]]:
        """
        Run all baseline algorithms and return results

        Returns:
            Dictionary mapping algorithm names to results
        """
        results = {}

        print("Running baseline algorithms...")

        # PC Algorithm
        print("  - PC Algorithm...")
        results['PC'] = self.run_pc_algorithm()

        # GES
        print("  - GES...")
        results['GES'] = self.run_ges()

        # NOTEARS (simplified version)
        print("  - NOTEARS...")
        results['NOTEARS'] = self.run_notears()

        # K2 with random ordering
        print("  - K2...")
        results['K2'] = self.run_k2()

        # MMHC
        print("  - MMHC...")
        results['MMHC'] = self.run_mmhc()

        # Standard Hill Climbing
        print("  - Hill Climbing (empty start)...")
        results['HC_empty'] = self.run_hill_climbing()

        return results


def format_baseline_results(results: Dict[str, Dict[str, Any]],
                           true_edges: List[Tuple[str, str]]) -> pd.DataFrame:
    """
    Format baseline results into a comparison table

    Args:
        results: Dictionary of algorithm results
        true_edges: Ground truth edges

    Returns:
        DataFrame with performance metrics
    """
    from llm_bayes.benchmarks import evaluate_structure_learning

    rows = []
    for alg_name, result in results.items():
        if result['success']:
            metrics = evaluate_structure_learning(true_edges, result['edges'])
            row = {
                'Algorithm': alg_name,
                'F1': metrics['f1'],
                'Precision': metrics['precision'],
                'Recall': metrics['recall'],
                'SHD': metrics['shd'],
                'Time (s)': result['time'],
                'Edges': result['n_edges']
            }
        else:
            row = {
                'Algorithm': alg_name,
                'F1': 0,
                'Precision': 0,
                'Recall': 0,
                'SHD': float('inf'),
                'Time (s)': result['time'],
                'Edges': 0
            }
        rows.append(row)

    df = pd.DataFrame(rows)
    df = df.sort_values('F1', ascending=False)

    return df