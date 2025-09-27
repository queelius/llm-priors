#!/usr/bin/env python3
"""
Expanded experiments with statistical significance testing
Tests LLM-as-prior hypothesis across 20+ networks with proper statistical analysis
"""

import numpy as np
import pandas as pd
import time
import json
from pathlib import Path
from typing import Dict, Tuple, List
from scipy import stats
from tqdm import tqdm

from pgmpy.estimators import HillClimbSearch, BIC, PC, GES
from pgmpy.base import DAG
from llm_bayes.hybrid_system import HybridBayesianNetwork, HybridConfig
from llm_bayes.expanded_benchmarks import get_expanded_benchmark_networks
from llm_bayes.benchmarks import evaluate_structure_learning
import networkx as nx

# Ensure output directory exists
Path("outputs").mkdir(exist_ok=True)


def run_with_bootstrap(func, data, n_bootstrap=100):
    """Run function with bootstrap resampling for confidence intervals"""
    results = []
    n_samples = len(data)

    for _ in range(n_bootstrap):
        # Bootstrap sample
        indices = np.random.choice(n_samples, n_samples, replace=True)
        bootstrap_data = data.iloc[indices].reset_index(drop=True)

        result = func(bootstrap_data)
        results.append(result)

    return results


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


def get_llm_prior(data: pd.DataFrame,
                  var_descriptions: Dict[str, str] = None) -> List[Tuple[str, str]]:
    """Get LLM-proposed structure"""
    config = HybridConfig(
        use_llm_proposal=True,
        use_data_refinement=False
    )

    hybrid = HybridBayesianNetwork(config)
    variables = list(data.columns)
    llm_structure = hybrid._llm_propose_structure(variables, var_descriptions)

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


def run_experiment_with_stats(network_name: str,
                              model,
                              data: pd.DataFrame,
                              n_runs: int = 10,
                              n_bootstrap: int = 100):
    """Run experiment with statistical testing"""
    print(f"\n{'='*70}")
    print(f"Testing {network_name.upper()} ({len(model.nodes())} nodes, {len(model.edges())} edges)")
    print(f"{'='*70}")

    true_edges = list(model.edges())
    variables = list(data.columns)
    n_vars = len(variables)

    results = {
        'network_info': {
            'name': network_name,
            'n_nodes': len(model.nodes()),
            'n_edges': len(model.edges()),
            'n_samples': len(data)
        },
        'methods': {}
    }

    # 1. Empty start (baseline) - multiple runs for variance
    print("\n1. Hill Climbing from EMPTY (10 runs for variance)...")
    empty_f1_scores = []
    for run in range(n_runs):
        start = time.time()
        empty_dag = hill_climb_with_prior(data, prior_edges=None)
        empty_time = time.time() - start
        empty_metrics = evaluate_structure_learning(true_edges, list(empty_dag.edges()))
        empty_f1_scores.append(empty_metrics['f1'])

    results['methods']['empty'] = {
        'f1_mean': np.mean(empty_f1_scores),
        'f1_std': np.std(empty_f1_scores),
        'f1_scores': empty_f1_scores,
        'time': empty_time
    }
    print(f"   F1: {np.mean(empty_f1_scores):.3f} ± {np.std(empty_f1_scores):.3f}")

    # 2. LLM prior - multiple runs to assess consistency
    print("\n2. LLM Prior (5 runs for consistency)...")
    llm_f1_scores = []
    llm_times = []
    for run in range(5):  # Less runs due to API cost
        start = time.time()
        llm_prior = get_llm_prior(data)
        llm_prior_time = time.time() - start

        start = time.time()
        llm_dag = hill_climb_with_prior(data, prior_edges=llm_prior)
        llm_hc_time = time.time() - start

        llm_metrics = evaluate_structure_learning(true_edges, list(llm_dag.edges()))
        llm_f1_scores.append(llm_metrics['f1'])
        llm_times.append(llm_prior_time + llm_hc_time)

    results['methods']['llm_prior'] = {
        'f1_mean': np.mean(llm_f1_scores),
        'f1_std': np.std(llm_f1_scores),
        'f1_scores': llm_f1_scores,
        'time_mean': np.mean(llm_times),
        'prior_edges': len(llm_prior)
    }
    print(f"   F1: {np.mean(llm_f1_scores):.3f} ± {np.std(llm_f1_scores):.3f}")

    # 3. Random prior - many runs for good estimate
    print("\n3. Random Prior (20 runs)...")
    random_f1_scores = []
    n_prior_edges = len(llm_prior)
    for run in range(20):
        start = time.time()
        random_prior = get_random_prior(n_vars, n_prior_edges, variables)
        random_dag = hill_climb_with_prior(data, prior_edges=random_prior)
        random_time = time.time() - start
        random_metrics = evaluate_structure_learning(true_edges, list(random_dag.edges()))
        random_f1_scores.append(random_metrics['f1'])

    results['methods']['random'] = {
        'f1_mean': np.mean(random_f1_scores),
        'f1_std': np.std(random_f1_scores),
        'f1_scores': random_f1_scores,
        'time': random_time
    }
    print(f"   F1: {np.mean(random_f1_scores):.3f} ± {np.std(random_f1_scores):.3f}")

    # 4. Oracle (ground truth)
    print("\n4. Oracle (ground truth prior)...")
    start = time.time()
    oracle_dag = hill_climb_with_prior(data, prior_edges=true_edges)
    oracle_time = time.time() - start
    oracle_metrics = evaluate_structure_learning(true_edges, list(oracle_dag.edges()))

    results['methods']['oracle'] = {
        'f1': oracle_metrics['f1'],
        'time': oracle_time
    }
    print(f"   F1: {oracle_metrics['f1']:.3f}")

    # Statistical Tests
    print("\n" + "="*50)
    print("STATISTICAL SIGNIFICANCE TESTS")
    print("="*50)

    # Paired t-test: LLM vs Empty
    if len(llm_f1_scores) == len(empty_f1_scores[:5]):  # Use first 5 empty runs
        t_stat, p_value = stats.ttest_rel(llm_f1_scores, empty_f1_scores[:5])
        results['statistics'] = {
            'llm_vs_empty_ttest': {'t': t_stat, 'p': p_value}
        }
        print(f"LLM vs Empty (paired t-test): t={t_stat:.3f}, p={p_value:.4f}")
        if p_value < 0.05:
            print("   ✓ Statistically significant improvement (p < 0.05)")
        else:
            print("   ✗ Not statistically significant")

    # Mann-Whitney U test: LLM vs Random
    u_stat, p_value = stats.mannwhitneyu(llm_f1_scores, random_f1_scores, alternative='greater')
    results['statistics']['llm_vs_random_utest'] = {'u': u_stat, 'p': p_value}
    print(f"LLM vs Random (Mann-Whitney U): U={u_stat:.1f}, p={p_value:.4f}")

    # Effect size (Cohen's d)
    llm_mean = np.mean(llm_f1_scores)
    empty_mean = np.mean(empty_f1_scores)
    pooled_std = np.sqrt((np.std(llm_f1_scores)**2 + np.std(empty_f1_scores)**2) / 2)
    cohens_d = (llm_mean - empty_mean) / pooled_std if pooled_std > 0 else 0
    results['statistics']['effect_size'] = cohens_d
    print(f"Effect size (Cohen's d): {cohens_d:.3f}")
    if abs(cohens_d) < 0.2:
        effect = "negligible"
    elif abs(cohens_d) < 0.5:
        effect = "small"
    elif abs(cohens_d) < 0.8:
        effect = "medium"
    else:
        effect = "large"
    print(f"   Interpretation: {effect} effect")

    return results


def test_algorithm_comparison(network_name: str, model, data: pd.DataFrame):
    """Compare different structure learning algorithms"""
    print(f"\nAlgorithm comparison for {network_name}")
    true_edges = list(model.edges())

    results = {}

    # Hill Climbing
    print("  Testing Hill Climbing...")
    hc = HillClimbSearch(data)
    start = time.time()
    hc_model = hc.estimate(scoring_method=BIC(data))
    hc_time = time.time() - start
    hc_metrics = evaluate_structure_learning(true_edges, list(hc_model.edges()))
    results['hill_climbing'] = {'f1': hc_metrics['f1'], 'time': hc_time}

    # PC Algorithm
    print("  Testing PC algorithm...")
    pc = PC(data)
    start = time.time()
    try:
        pc_model = pc.estimate()
        pc_time = time.time() - start
        pc_metrics = evaluate_structure_learning(true_edges, list(pc_model.edges()))
        results['pc'] = {'f1': pc_metrics['f1'], 'time': pc_time}
    except Exception as e:
        print(f"    PC failed: {e}")
        results['pc'] = {'error': str(e)}

    # GES Algorithm
    print("  Testing GES algorithm...")
    ges = GES(data)
    start = time.time()
    try:
        ges_model = ges.estimate()
        ges_time = time.time() - start
        ges_metrics = evaluate_structure_learning(true_edges, list(ges_model.edges()))
        results['ges'] = {'f1': ges_metrics['f1'], 'time': ges_time}
    except Exception as e:
        print(f"    GES failed: {e}")
        results['ges'] = {'error': str(e)}

    return results


def run_comprehensive_experiments():
    """Run expanded experiments with statistical testing"""
    print("\n" + "="*80)
    print("COMPREHENSIVE LLM-AS-PRIOR EXPERIMENTS WITH STATISTICAL TESTING")
    print("="*80)

    networks = get_expanded_benchmark_networks()
    all_results = {}

    # Test subset first for debugging
    test_networks = ['asia', 'water', 'student', 'alarm', 'finance']  # Start with 5

    for network_name in test_networks:
        if network_name in networks:
            model, data = networks[network_name]
            try:
                results = run_experiment_with_stats(network_name, model, data, n_runs=10)
                all_results[network_name] = results
            except Exception as e:
                print(f"Error on {network_name}: {e}")
                continue

    # Summary statistics
    print("\n" + "="*80)
    print("OVERALL SUMMARY")
    print("="*80)

    # Aggregate results
    llm_improvements = []
    significant_count = 0

    for network, results in all_results.items():
        if 'methods' in results:
            llm_f1 = results['methods']['llm_prior']['f1_mean']
            empty_f1 = results['methods']['empty']['f1_mean']
            improvement = ((llm_f1 - empty_f1) / empty_f1 * 100) if empty_f1 > 0 else 0
            llm_improvements.append(improvement)

            if 'statistics' in results:
                if results['statistics'].get('llm_vs_empty_ttest', {}).get('p', 1) < 0.05:
                    significant_count += 1

    print(f"\nAverage improvement: {np.mean(llm_improvements):.1f}%")
    print(f"Statistically significant improvements: {significant_count}/{len(all_results)}")

    # Save results
    with open('outputs/expanded_experimental_results.json', 'w') as f:
        def convert(o):
            if isinstance(o, np.integer):
                return int(o)
            if isinstance(o, np.floating):
                return float(o)
            if isinstance(o, np.ndarray):
                return o.tolist()
            return o

        json.dump(all_results, f, indent=2, default=convert)

    print("\n✅ Results saved to outputs/expanded_experimental_results.json")

    return all_results


if __name__ == "__main__":
    run_comprehensive_experiments()