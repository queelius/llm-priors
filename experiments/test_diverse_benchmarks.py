#!/usr/bin/env python3
"""
Test hybrid system across diverse benchmark networks
Shows generalization across different domains
"""

import numpy as np
import pandas as pd
import time
import json
from pathlib import Path

from llm_bayes.hybrid_system import HybridBayesianNetwork, HybridConfig
from llm_bayes.diverse_benchmarks import get_all_benchmark_networks
from llm_bayes.benchmarks import evaluate_structure_learning
import networkx as nx

# Ensure output directory exists
Path("outputs").mkdir(exist_ok=True)


def test_on_network(name: str, model, data: pd.DataFrame, config: HybridConfig):
    """Test hybrid system on a single network"""
    print(f"\n{'='*60}")
    print(f"Testing on {name.upper()} network")
    print(f"{'='*60}")

    true_edges = list(model.edges())
    true_dag = nx.DiGraph(true_edges)

    # Add variable descriptions for better LLM understanding
    var_descriptions = None
    if name == 'water':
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
    elif name == 'student':
        var_descriptions = {
            'intelligence': 'Student intelligence level',
            'difficulty': 'Course difficulty',
            'grade': 'Course grade',
            'sat_score': 'SAT test score',
            'recommendation_letter': 'Quality of recommendation',
            'college_admission': 'Admission decision',
            'socioeconomic_status': 'Family economic status',
            'prep_course': 'Took preparation course'
        }

    # Learn structure
    hybrid = HybridBayesianNetwork(config)
    start_time = time.time()
    learned_model = hybrid.learn_structure(data, var_descriptions)
    learning_time = time.time() - start_time

    # Evaluate
    learned_edges = list(learned_model.edges())
    metrics = evaluate_structure_learning(true_edges, learned_edges)

    # Add timing and size info
    metrics['learning_time'] = learning_time
    metrics['n_nodes'] = len(model.nodes())
    metrics['n_true_edges'] = len(true_edges)
    metrics['n_learned_edges'] = len(learned_edges)
    metrics['network'] = name

    print(f"\n📊 Results for {name}:")
    print(f"   Nodes: {metrics['n_nodes']}")
    print(f"   True edges: {metrics['n_true_edges']}")
    print(f"   Learned edges: {metrics['n_learned_edges']}")
    print(f"   SHD: {metrics['shd']}")
    print(f"   F1 Score: {metrics['f1']:.3f}")
    print(f"   Precision: {metrics['precision']:.3f}")
    print(f"   Recall: {metrics['recall']:.3f}")
    print(f"   Time: {metrics['learning_time']:.2f}s")

    return metrics


def run_comprehensive_benchmark():
    """Run benchmark across all networks"""

    print("\n" + "="*70)
    print("COMPREHENSIVE BENCHMARK: HYBRID LLM-BN ACROSS DIVERSE DOMAINS")
    print("="*70)

    # Load all networks
    networks = get_all_benchmark_networks()

    # Test configurations
    configs = {
        'hybrid_30': HybridConfig(
            use_llm_proposal=True,
            use_data_refinement=True,
            llm_weight=0.3
        ),
        'llm_only': HybridConfig(
            use_llm_proposal=True,
            use_data_refinement=False
        ),
        'data_only': HybridConfig(
            use_llm_proposal=False,
            use_data_refinement=True
        )
    }

    all_results = {}

    for config_name, config in configs.items():
        print(f"\n{'='*70}")
        print(f"Configuration: {config_name.upper()}")
        print(f"{'='*70}")

        config_results = {}

        for network_name, (model, data) in networks.items():
            try:
                metrics = test_on_network(network_name, model, data, config)
                config_results[network_name] = metrics
            except Exception as e:
                print(f"   ⚠️ Error on {network_name}: {e}")
                config_results[network_name] = {'error': str(e)}

        all_results[config_name] = config_results

    # Summary statistics
    print("\n" + "="*70)
    print("SUMMARY STATISTICS")
    print("="*70)

    print(f"\n{'Config':<15} {'Network':<12} {'F1':<8} {'Precision':<10} {'Recall':<8} {'SHD':<6}")
    print("-"*65)

    for config_name, config_results in all_results.items():
        for network_name, metrics in config_results.items():
            if 'error' not in metrics:
                print(f"{config_name:<15} {network_name:<12} "
                      f"{metrics.get('f1', 0):<8.3f} "
                      f"{metrics.get('precision', 0):<10.3f} "
                      f"{metrics.get('recall', 0):<8.3f} "
                      f"{metrics.get('shd', 999):<6}")

    # Average performance per config
    print("\n" + "="*70)
    print("AVERAGE PERFORMANCE")
    print("="*70)

    for config_name, config_results in all_results.items():
        f1_scores = [m['f1'] for m in config_results.values() if 'f1' in m]
        precision_scores = [m['precision'] for m in config_results.values() if 'precision' in m]
        recall_scores = [m['recall'] for m in config_results.values() if 'recall' in m]

        if f1_scores:
            print(f"\n{config_name.upper()}:")
            print(f"   Avg F1: {np.mean(f1_scores):.3f} ± {np.std(f1_scores):.3f}")
            print(f"   Avg Precision: {np.mean(precision_scores):.3f} ± {np.std(precision_scores):.3f}")
            print(f"   Avg Recall: {np.mean(recall_scores):.3f} ± {np.std(recall_scores):.3f}")

    # Save results
    with open('outputs/diverse_benchmark_results.json', 'w') as f:
        json.dump(all_results, f, indent=2)

    print("\n✅ Results saved to outputs/diverse_benchmark_results.json")

    return all_results


def test_single_network(network_name: str = 'water'):
    """Quick test on a single network"""

    from llm_bayes.diverse_benchmarks import (
        load_water_network, load_student_network,
        load_marketing_network, load_traffic_network
    )

    loaders = {
        'water': load_water_network,
        'student': load_student_network,
        'marketing': load_marketing_network,
        'traffic': load_traffic_network
    }

    if network_name not in loaders:
        print(f"Unknown network: {network_name}")
        return

    print(f"\n{'='*60}")
    print(f"Quick test on {network_name.upper()} network")
    print(f"{'='*60}")

    model, data = loaders[network_name]()

    config = HybridConfig(
        use_llm_proposal=True,
        use_data_refinement=True,
        llm_weight=0.3
    )

    metrics = test_on_network(network_name, model, data, config)
    return metrics


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        # Test single network
        network = sys.argv[1]
        test_single_network(network)
    else:
        # Run full benchmark
        run_comprehensive_benchmark()