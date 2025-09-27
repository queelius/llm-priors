#!/usr/bin/env python3
"""
Test LLM as a prior/warm-start for Hill Climbing
Direct comparison of different initialization strategies
"""

import numpy as np
import pandas as pd
import time
import json
import networkx as nx
from pathlib import Path
from typing import Dict, Tuple, List

from pgmpy.estimators import HillClimbSearch, BIC
from pgmpy.base import DAG
from llm_bayes.hybrid_system import HybridBayesianNetwork, HybridConfig
from llm_bayes.diverse_benchmarks import get_all_benchmark_networks
from llm_bayes.benchmarks import evaluate_structure_learning

# Ensure output directory exists
Path("outputs").mkdir(exist_ok=True)


def hill_climb_with_prior(data: pd.DataFrame,
                          prior_edges: List[Tuple[str, str]] = None,
                          max_iter: int = 100) -> nx.DiGraph:
    """
    Run Hill Climbing with a specific prior (starting DAG)
    """
    hc = HillClimbSearch(data)
    scoring = BIC(data)

    # Create starting DAG if prior edges provided
    if prior_edges:
        start_dag = DAG()
        start_dag.add_nodes_from(data.columns)
        for edge in prior_edges:
            if edge[0] in data.columns and edge[1] in data.columns:
                try:
                    start_dag.add_edge(edge[0], edge[1])
                    # Check if still a DAG
                    if not nx.is_directed_acyclic_graph(start_dag):
                        start_dag.remove_edge(edge[0], edge[1])
                except:
                    pass
    else:
        start_dag = None

    # Run Hill Climbing
    best_model = hc.estimate(
        scoring_method=scoring,
        start_dag=start_dag,
        max_iter=max_iter
    )

    return nx.DiGraph(best_model.edges())


def get_llm_prior(data: pd.DataFrame,
                  var_descriptions: Dict[str, str] = None) -> List[Tuple[str, str]]:
    """
    Get LLM-proposed structure to use as prior
    """
    config = HybridConfig(
        use_llm_proposal=True,
        use_data_refinement=False  # Only get LLM proposal
    )

    hybrid = HybridBayesianNetwork(config)

    # Use internal method to get LLM proposal
    variables = list(data.columns)
    llm_structure = hybrid._llm_propose_structure(variables, var_descriptions)

    return list(llm_structure.edges())


def get_random_prior(n_vars: int, n_edges: int, variables: List[str]) -> List[Tuple[str, str]]:
    """
    Generate random DAG as prior
    """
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


def run_prior_experiments(network_name: str, model, data: pd.DataFrame):
    """
    Compare different prior strategies for Hill Climbing
    """
    print(f"\n{'='*70}")
    print(f"Testing Prior Strategies on {network_name.upper()}")
    print(f"{'='*70}")

    true_edges = list(model.edges())
    variables = list(data.columns)
    n_vars = len(variables)

    results = {}

    # 1. Hill Climbing from empty graph (baseline)
    print("\n1. Hill Climbing from EMPTY graph...")
    start = time.time()
    empty_dag = hill_climb_with_prior(data, prior_edges=None)
    empty_time = time.time() - start
    empty_metrics = evaluate_structure_learning(true_edges, list(empty_dag.edges()))
    empty_metrics['time'] = empty_time
    empty_metrics['prior_type'] = 'empty'
    results['empty'] = empty_metrics
    print(f"   F1: {empty_metrics['f1']:.3f}, Time: {empty_time:.2f}s")

    # 2. Hill Climbing from LLM prior
    print("\n2. Hill Climbing from LLM prior...")

    # Get variable descriptions if available
    var_descriptions = None
    if network_name == 'water':
        var_descriptions = {
            'rainfall': 'Amount of rainfall',
            'reservoir_level': 'Water level in reservoir',
            'runoff': 'Surface water runoff',
            'industrial_discharge': 'Industrial waste discharge',
            'pollution': 'Water pollution level',
            'water_quality': 'Overall water quality',
            'water_pressure': 'Water system pressure',
            'treatment_needed': 'Water treatment requirement',
            'cost': 'Treatment cost'
        }

    start = time.time()
    llm_prior = get_llm_prior(data, var_descriptions)
    llm_prior_time = time.time() - start
    print(f"   LLM proposed {len(llm_prior)} edges in {llm_prior_time:.2f}s")

    start = time.time()
    llm_dag = hill_climb_with_prior(data, prior_edges=llm_prior)
    llm_hc_time = time.time() - start
    llm_metrics = evaluate_structure_learning(true_edges, list(llm_dag.edges()))
    llm_metrics['time'] = llm_prior_time + llm_hc_time
    llm_metrics['prior_time'] = llm_prior_time
    llm_metrics['hc_time'] = llm_hc_time
    llm_metrics['prior_type'] = 'llm'
    llm_metrics['prior_edges'] = len(llm_prior)
    results['llm_prior'] = llm_metrics
    print(f"   F1: {llm_metrics['f1']:.3f}, Total time: {llm_metrics['time']:.2f}s")

    # 3. Hill Climbing from random prior (multiple runs)
    print("\n3. Hill Climbing from RANDOM priors (5 runs)...")
    random_results = []
    n_prior_edges = len(llm_prior)  # Use same number as LLM proposed

    for run in range(5):
        start = time.time()
        random_prior = get_random_prior(n_vars, n_prior_edges, variables)
        random_dag = hill_climb_with_prior(data, prior_edges=random_prior)
        random_time = time.time() - start
        random_metrics = evaluate_structure_learning(true_edges, list(random_dag.edges()))
        random_metrics['time'] = random_time
        random_results.append(random_metrics)
        print(f"   Run {run+1}: F1={random_metrics['f1']:.3f}")

    # Average random results
    avg_random = {
        'f1': np.mean([r['f1'] for r in random_results]),
        'f1_std': np.std([r['f1'] for r in random_results]),
        'precision': np.mean([r['precision'] for r in random_results]),
        'recall': np.mean([r['recall'] for r in random_results]),
        'shd': np.mean([r['shd'] for r in random_results]),
        'time': np.mean([r['time'] for r in random_results]),
        'prior_type': 'random',
        'n_runs': 5
    }
    results['random_prior'] = avg_random
    print(f"   Average F1: {avg_random['f1']:.3f} ± {avg_random['f1_std']:.3f}")

    # 4. Hill Climbing from TRUE structure (oracle/upper bound)
    print("\n4. Hill Climbing from TRUE structure (oracle)...")
    start = time.time()
    oracle_dag = hill_climb_with_prior(data, prior_edges=true_edges)
    oracle_time = time.time() - start
    oracle_metrics = evaluate_structure_learning(true_edges, list(oracle_dag.edges()))
    oracle_metrics['time'] = oracle_time
    oracle_metrics['prior_type'] = 'oracle'
    results['oracle'] = oracle_metrics
    print(f"   F1: {oracle_metrics['f1']:.3f}, Time: {oracle_time:.2f}s")

    # Summary
    print(f"\n{'='*50}")
    print("SUMMARY")
    print(f"{'='*50}")
    print(f"Prior Type   | F1 Score | Improvement vs Empty")
    print(f"-------------|----------|--------------------")

    empty_f1 = results['empty']['f1']
    for key, metrics in results.items():
        if 'f1' in metrics:
            f1 = metrics['f1']
            improvement = ((f1 - empty_f1) / empty_f1 * 100) if empty_f1 > 0 else 0
            std_str = f" ± {metrics['f1_std']:.3f}" if 'f1_std' in metrics else ""
            print(f"{key:<12} | {f1:.3f}{std_str:<8} | {improvement:+.1f}%")

    return results


def run_comprehensive_prior_test():
    """
    Test prior strategies across all networks
    """
    print("\n" + "="*80)
    print("COMPREHENSIVE LLM-AS-PRIOR EXPERIMENT")
    print("="*80)
    print("\nComparing initialization strategies for Hill Climbing:")
    print("  1. Empty graph (baseline)")
    print("  2. LLM-proposed prior")
    print("  3. Random prior")
    print("  4. Oracle (true structure)")

    networks = get_all_benchmark_networks()
    all_results = {}

    for network_name, (model, data) in networks.items():
        try:
            results = run_prior_experiments(network_name, model, data)
            all_results[network_name] = results
        except Exception as e:
            print(f"Error on {network_name}: {e}")
            continue

    # Overall summary
    print("\n" + "="*80)
    print("OVERALL RESULTS ACROSS ALL NETWORKS")
    print("="*80)

    print(f"\n{'Network':<12} | {'Empty F1':<10} | {'LLM Prior F1':<12} | {'Random F1':<12} | {'Oracle F1':<10}")
    print("-"*70)

    llm_improvements = []
    for network, results in all_results.items():
        empty_f1 = results['empty']['f1']
        llm_f1 = results['llm_prior']['f1']
        random_f1 = results['random_prior']['f1']
        oracle_f1 = results['oracle']['f1']

        llm_improvement = ((llm_f1 - empty_f1) / empty_f1 * 100) if empty_f1 > 0 else 0
        llm_improvements.append(llm_improvement)

        print(f"{network:<12} | {empty_f1:<10.3f} | {llm_f1:<12.3f} | "
              f"{random_f1:<12.3f} | {oracle_f1:<10.3f}")

    print("\n" + "="*80)
    print("KEY FINDINGS:")
    print("="*80)

    # Calculate averages
    avg_empty = np.mean([r['empty']['f1'] for r in all_results.values()])
    avg_llm = np.mean([r['llm_prior']['f1'] for r in all_results.values()])
    avg_random = np.mean([r['random_prior']['f1'] for r in all_results.values()])
    avg_oracle = np.mean([r['oracle']['f1'] for r in all_results.values()])

    print(f"\nAverage F1 Scores:")
    print(f"  Empty start:  {avg_empty:.3f}")
    print(f"  LLM prior:    {avg_llm:.3f} ({(avg_llm-avg_empty)/avg_empty*100:+.1f}% vs empty)")
    print(f"  Random prior: {avg_random:.3f} ({(avg_random-avg_empty)/avg_empty*100:+.1f}% vs empty)")
    print(f"  Oracle:       {avg_oracle:.3f} (upper bound)")

    print(f"\nLLM Prior Performance:")
    print(f"  Average improvement over empty: {np.mean(llm_improvements):.1f}%")
    print(f"  Networks where LLM helps: {sum(1 for i in llm_improvements if i > 0)}/{len(llm_improvements)}")
    print(f"  Best improvement: {max(llm_improvements):.1f}%")
    print(f"  Worst performance: {min(llm_improvements):.1f}%")

    # Save results
    with open('outputs/llm_prior_results.json', 'w') as f:
        # Convert numpy types for JSON serialization
        def convert(o):
            if isinstance(o, np.integer):
                return int(o)
            if isinstance(o, np.floating):
                return float(o)
            if isinstance(o, np.ndarray):
                return o.tolist()
            return o

        json.dump(all_results, f, indent=2, default=convert)

    print("\n✅ Results saved to outputs/llm_prior_results.json")

    return all_results


def quick_test(network: str = 'water'):
    """Quick test on single network"""
    from llm_bayes.diverse_benchmarks import (
        load_water_network, load_student_network,
        load_marketing_network, load_traffic_network
    )
    from llm_bayes.benchmarks import load_asia_network

    loaders = {
        'asia': load_asia_network,
        'water': load_water_network,
        'student': load_student_network,
        'marketing': load_marketing_network,
        'traffic': load_traffic_network
    }

    if network not in loaders:
        print(f"Unknown network: {network}")
        return

    model, data = loaders[network]()
    return run_prior_experiments(network, model, data)


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        # Test single network
        quick_test(sys.argv[1])
    else:
        # Run full experiment
        run_comprehensive_prior_test()