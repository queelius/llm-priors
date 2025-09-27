#!/usr/bin/env python3
"""
Quick expanded experiments - test subset of networks with fewer runs
This is for initial validation before running full experiments
"""

import numpy as np
import pandas as pd
import time
import json
from pathlib import Path
from typing import Dict, Tuple, List
from scipy import stats

from pgmpy.estimators import HillClimbSearch, BIC
from pgmpy.base import DAG
from llm_bayes.hybrid_system import HybridBayesianNetwork, HybridConfig
from llm_bayes.expanded_benchmarks import get_expanded_benchmark_networks
from llm_bayes.benchmarks import evaluate_structure_learning
import networkx as nx

# Ensure output directory exists
Path("outputs").mkdir(exist_ok=True)


def hill_climb_with_prior(data: pd.DataFrame,
                          prior_edges: List[Tuple[str, str]] = None,
                          max_iter: int = 100) -> nx.DiGraph:
    """Run Hill Climbing with a specific prior"""
    hc = HillClimbSearch(data)
    scoring = BIC(data)

    if prior_edges:
        start_dag = DAG()
        start_dag.add_nodes_from(data.columns)
        for edge in prior_edges:
            if edge[0] in data.columns and edge[1] in data.columns:
                try:
                    start_dag.add_edge(edge[0], edge[1])
                    if not nx.is_directed_acyclic_graph(start_dag):
                        start_dag.remove_edge(edge[0], edge[1])
                except:
                    pass
    else:
        start_dag = None

    best_model = hc.estimate(
        scoring_method=scoring,
        start_dag=start_dag,
        max_iter=max_iter
    )

    return nx.DiGraph(best_model.edges())


def get_llm_prior(data: pd.DataFrame) -> List[Tuple[str, str]]:
    """Get LLM-proposed structure"""
    config = HybridConfig(
        use_llm_proposal=True,
        use_data_refinement=False
    )

    hybrid = HybridBayesianNetwork(config)
    variables = list(data.columns)
    llm_structure = hybrid._llm_propose_structure(variables, None)
    return list(llm_structure.edges())


def get_random_prior(n_vars: int, n_edges: int, variables: List[str]) -> List[Tuple[str, str]]:
    """Generate random DAG as prior"""
    edges = []
    attempts = 0
    G = nx.DiGraph()
    G.add_nodes_from(variables)

    while len(edges) < n_edges and attempts < 1000:
        i, j = np.random.choice(n_vars, 2, replace=False)
        edge = (variables[i], variables[j])

        if edge not in edges:
            G.add_edge(edge[0], edge[1])
            if nx.is_directed_acyclic_graph(G):
                edges.append(edge)
            else:
                G.remove_edge(edge[0], edge[1])
        attempts += 1

    return edges


def run_quick_test():
    """Run quick test on subset of networks"""
    print("\n" + "="*80)
    print("QUICK EXPANDED EXPERIMENTS - SUBSET FOR VALIDATION")
    print("="*80)

    networks = get_expanded_benchmark_networks()

    # Test on 8 diverse networks
    test_networks = [
        'asia',        # Small medical
        'water',       # Small environmental
        'alarm',       # Medium medical
        'finance',     # Medium business
        'ecology',     # Medium environmental
        'cybersecurity', # Medium tech
        'education',   # Medium social
        'supply_chain' # Large business
    ]

    all_results = {}

    for network_name in test_networks:
        if network_name not in networks:
            continue

        model, data = networks[network_name]

        print(f"\n{'='*60}")
        print(f"Testing {network_name.upper()} ({len(model.nodes())} nodes, {len(model.edges())} edges)")
        print(f"{'='*60}")

        true_edges = list(model.edges())
        variables = list(data.columns)
        n_vars = len(variables)

        results = {'network': network_name, 'n_nodes': len(model.nodes()), 'n_edges': len(model.edges())}

        # 1. Empty baseline (3 runs)
        print("1. Empty baseline...")
        empty_f1s = []
        for _ in range(3):
            empty_dag = hill_climb_with_prior(data, prior_edges=None)
            metrics = evaluate_structure_learning(true_edges, list(empty_dag.edges()))
            empty_f1s.append(metrics['f1'])
        results['empty_f1'] = np.mean(empty_f1s)
        print(f"   F1: {results['empty_f1']:.3f}")

        # 2. LLM prior (2 runs)
        print("2. LLM prior...")
        llm_f1s = []
        for _ in range(2):
            try:
                llm_prior = get_llm_prior(data)
                llm_dag = hill_climb_with_prior(data, prior_edges=llm_prior)
                metrics = evaluate_structure_learning(true_edges, list(llm_dag.edges()))
                llm_f1s.append(metrics['f1'])
            except Exception as e:
                print(f"   LLM error: {e}")
                llm_f1s.append(0.0)
        results['llm_f1'] = np.mean(llm_f1s) if llm_f1s else 0
        print(f"   F1: {results['llm_f1']:.3f}")

        # 3. Random prior (5 runs)
        print("3. Random prior...")
        random_f1s = []
        n_prior_edges = min(n_vars, 10)  # Use reasonable number of edges
        for _ in range(5):
            random_prior = get_random_prior(n_vars, n_prior_edges, variables)
            random_dag = hill_climb_with_prior(data, prior_edges=random_prior)
            metrics = evaluate_structure_learning(true_edges, list(random_dag.edges()))
            random_f1s.append(metrics['f1'])
        results['random_f1'] = np.mean(random_f1s)
        print(f"   F1: {results['random_f1']:.3f}")

        # Simple statistics
        if llm_f1s and empty_f1s:
            improvement = ((results['llm_f1'] - results['empty_f1']) / results['empty_f1'] * 100) if results['empty_f1'] > 0 else 0
            results['improvement'] = improvement
            print(f"\nLLM improvement over empty: {improvement:.1f}%")

        all_results[network_name] = results

    # Summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)

    print(f"\n{'Network':<15} {'Nodes':<7} {'Empty F1':<10} {'LLM F1':<10} {'Random F1':<10} {'Improvement':<12}")
    print("-"*75)

    total_improvement = []
    for name, res in all_results.items():
        print(f"{name:<15} {res['n_nodes']:<7} {res['empty_f1']:<10.3f} {res['llm_f1']:<10.3f} {res['random_f1']:<10.3f}", end="")
        if 'improvement' in res:
            print(f" {res['improvement']:>10.1f}%")
            total_improvement.append(res['improvement'])
        else:
            print()

    if total_improvement:
        print(f"\nAverage improvement: {np.mean(total_improvement):.1f}%")

    # Save results
    with open('outputs/quick_expanded_results.json', 'w') as f:
        json.dump(all_results, f, indent=2)

    print("\n✅ Results saved to outputs/quick_expanded_results.json")
    print("\nThis was a QUICK TEST. For publication, run full test_expanded_experiments.py")

    return all_results


if __name__ == "__main__":
    run_quick_test()