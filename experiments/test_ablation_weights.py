#!/usr/bin/env python3
"""
Ablation study on LLM weight parameters
Tests different weight combinations (0.1-0.9) for LLM vs data-driven structures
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


def test_weight_ablation():
    """Run ablation study on different weight parameters"""
    print("\n" + "="*80)
    print("ABLATION STUDY: LLM WEIGHT PARAMETERS")
    print("="*80)

    # Test weights from 0.0 to 1.0 in 0.1 increments
    weights = np.arange(0.0, 1.1, 0.1)

    # Use subset of networks for ablation
    test_networks = ['asia', 'water', 'alarm', 'marketing', 'traffic']

    networks = get_expanded_benchmark_networks()
    all_results = {}

    for weight in weights:
        print(f"\n{'='*60}")
        print(f"Testing LLM weight = {weight:.1f}")
        print(f"{'='*60}")

        weight_results = {}

        for network_name in test_networks:
            if network_name not in networks:
                continue

            model, data = networks[network_name]
            print(f"\n  {network_name}: ", end="", flush=True)

            try:
                # Configure hybrid system with current weight
                config = HybridConfig(
                    use_llm_proposal=True,
                    use_data_refinement=True,
                    llm_weight=weight  # Test this weight
                )

                # Learn structure
                hybrid = HybridBayesianNetwork(config)
                learned_model = hybrid.learn_structure(data)

                # Evaluate
                true_edges = list(model.edges())
                learned_edges = list(learned_model.edges())
                metrics = evaluate_structure_learning(true_edges, learned_edges)

                weight_results[network_name] = metrics['f1']
                print(f"F1={metrics['f1']:.3f}")

            except Exception as e:
                print(f"Error: {e}")
                weight_results[network_name] = 0.0

        # Calculate average F1 for this weight
        avg_f1 = np.mean(list(weight_results.values()))
        all_results[f"weight_{weight:.1f}"] = {
            'weight': weight,
            'avg_f1': avg_f1,
            'network_scores': weight_results
        }
        print(f"\nAverage F1 for weight {weight:.1f}: {avg_f1:.3f}")

    # Find optimal weight
    best_weight = None
    best_avg_f1 = 0

    for result_key, result in all_results.items():
        if result['avg_f1'] > best_avg_f1:
            best_avg_f1 = result['avg_f1']
            best_weight = result['weight']

    # Summary
    print("\n" + "="*80)
    print("ABLATION SUMMARY")
    print("="*80)

    print(f"\n{'Weight':<10} {'Avg F1':<10}")
    print("-"*20)

    for result_key, result in sorted(all_results.items()):
        weight = result['weight']
        avg_f1 = result['avg_f1']
        marker = " <-- BEST" if weight == best_weight else ""
        print(f"{weight:<10.1f} {avg_f1:<10.3f}{marker}")

    print(f"\n✅ Optimal weight: {best_weight:.1f} (F1={best_avg_f1:.3f})")

    # Save results
    with open('outputs/ablation_weights.json', 'w') as f:
        json.dump(all_results, f, indent=2, default=float)

    print("\n✅ Results saved to outputs/ablation_weights.json")

    # Plot results if matplotlib available
    try:
        import matplotlib.pyplot as plt

        weights_list = [r['weight'] for r in all_results.values()]
        f1_list = [r['avg_f1'] for r in all_results.values()]

        plt.figure(figsize=(10, 6))
        plt.plot(weights_list, f1_list, 'bo-', linewidth=2, markersize=8)
        plt.axvline(x=best_weight, color='r', linestyle='--',
                   label=f'Optimal: {best_weight:.1f}')
        plt.xlabel('LLM Weight', fontsize=12)
        plt.ylabel('Average F1 Score', fontsize=12)
        plt.title('Ablation Study: LLM Weight vs Performance', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig('outputs/ablation_weights_plot.png', dpi=150)
        print("✅ Plot saved to outputs/ablation_weights_plot.png")

    except ImportError:
        print("ℹ️  Matplotlib not available, skipping plot generation")

    return all_results


def test_weight_variance():
    """Test variance in performance at different weights"""
    print("\n" + "="*80)
    print("TESTING VARIANCE AT DIFFERENT WEIGHTS")
    print("="*80)

    # Test key weights with multiple runs
    test_weights = [0.0, 0.3, 0.5, 0.7, 1.0]
    n_runs = 5

    networks = get_expanded_benchmark_networks()
    model, data = networks['water']  # Use water network for variance test
    true_edges = list(model.edges())

    variance_results = {}

    for weight in test_weights:
        print(f"\nTesting weight {weight:.1f} ({n_runs} runs)...")
        f1_scores = []

        for run in range(n_runs):
            try:
                config = HybridConfig(
                    use_llm_proposal=True,
                    use_data_refinement=True,
                    llm_weight=weight
                )

                hybrid = HybridBayesianNetwork(config)
                learned_model = hybrid.learn_structure(data)
                learned_edges = list(learned_model.edges())

                metrics = evaluate_structure_learning(true_edges, learned_edges)
                f1_scores.append(metrics['f1'])

            except Exception as e:
                print(f"  Run {run+1} failed: {e}")
                f1_scores.append(0.0)

        # Calculate statistics
        mean_f1 = np.mean(f1_scores)
        std_f1 = np.std(f1_scores)

        variance_results[f"weight_{weight:.1f}"] = {
            'weight': weight,
            'mean_f1': mean_f1,
            'std_f1': std_f1,
            'scores': f1_scores
        }

        print(f"  Mean F1: {mean_f1:.3f} ± {std_f1:.3f}")

    # Save variance results
    with open('outputs/ablation_variance.json', 'w') as f:
        json.dump(variance_results, f, indent=2, default=float)

    print("\n✅ Variance results saved to outputs/ablation_variance.json")

    return variance_results


if __name__ == "__main__":
    # Run main ablation study
    ablation_results = test_weight_ablation()

    # Test variance at key weights
    variance_results = test_weight_variance()

    print("\n" + "="*80)
    print("ABLATION STUDY COMPLETE")
    print("="*80)