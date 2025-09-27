#!/usr/bin/env python3
"""
Simple test to validate the key components are working
"""

import sys
import os
sys.path.append('/home/spinoza/github/repos/llm-bayes')

print("Testing key components...")
print("="*60)

# Test 1: LLM Confidence Scorer
print("\n1. Testing LLM Confidence Scorer...")
try:
    from llm_bayes.llm_confidence_score import LLMConfidenceScorer
    import networkx as nx

    scorer = LLMConfidenceScorer(alpha=0.4, beta=0.3, gamma=0.3)
    G = nx.DiGraph([('A', 'B'), ('B', 'C')])

    llm_output = {
        'edges': [
            {'from': 'A', 'to': 'B', 'token_probs': [0.9, 0.85]},
            {'from': 'B', 'to': 'C', 'token_probs': [0.8, 0.82]}
        ]
    }

    confidence = scorer.compute_graph_confidence(G, llm_output=llm_output)
    print(f"   ✓ Graph confidence computed: {confidence:.3f}")
except Exception as e:
    print(f"   ✗ Failed: {e}")

# Test 2: Baseline Algorithms
print("\n2. Testing Baseline Algorithms...")
try:
    from experiments.baseline_algorithms import BaselineAlgorithms
    import pandas as pd
    import numpy as np

    # Create simple test data
    data = pd.DataFrame(np.random.binomial(1, 0.5, (100, 4)),
                       columns=['A', 'B', 'C', 'D'])

    baselines = BaselineAlgorithms(data)

    # Test Hill Climbing (should always work)
    result = baselines.run_hill_climbing()
    if result['success']:
        print(f"   ✓ Hill Climbing found {result['n_edges']} edges")
    else:
        print(f"   ✗ Hill Climbing failed: {result.get('error')}")

except Exception as e:
    print(f"   ✗ Failed: {e}")

# Test 3: Experimental Protocol
print("\n3. Testing Experimental Protocol...")
try:
    from experiments.rigorous_experimental_protocol import RigorousExperimentalProtocol

    true_edges = [('A', 'B'), ('B', 'C')]
    protocol = RigorousExperimentalProtocol(
        network_name="test",
        true_edges=true_edges,
        data=data,
        random_seed=42
    )

    # Test bootstrap CI
    scores = [0.7, 0.72, 0.68]
    ci = protocol.bootstrap_confidence_intervals(scores, n_bootstrap=100)
    print(f"   ✓ Bootstrap CI: {ci['mean']:.3f} [{ci['ci_lower']:.3f}, {ci['ci_upper']:.3f}]")

except Exception as e:
    print(f"   ✗ Failed: {e}")

# Test 4: Theoretical Analysis
print("\n4. Testing Theoretical Analysis...")
try:
    from theory.theoretical_contributions import TheoreticalAnalysis

    theory = TheoreticalAnalysis()

    # Test sample complexity
    bounds = theory.sample_complexity_bounds(n_vars=10, epsilon=0.1, delta=0.05)
    print(f"   ✓ Sample complexity - Classical: {bounds['classical_samples']}, "
          f"LLM: {bounds['llm_enhanced_samples']}")

    # Test convergence
    conv = theory.convergence_analysis(n_iterations=100, n_vars=10)
    print(f"   ✓ Convergence rate: {conv['convergence_rate']:.3f}")

except Exception as e:
    print(f"   ✗ Failed: {e}")

# Test 5: Small Network Analysis
print("\n5. Testing Small Network Failure Analysis...")
try:
    from analysis.small_network_failure_analysis import SmallNetworkFailureAnalysis

    analyzer = SmallNetworkFailureAnalysis()

    true_edges = [('A', 'B'), ('B', 'C')]
    llm_edges = [('A', 'B'), ('B', 'C'), ('A', 'C'), ('C', 'D')]  # Overthinking

    analysis = analyzer.analyze_overthinking_hypothesis(
        true_edges, llm_edges, "test_network"
    )

    print(f"   ✓ Overthinking score: {analysis['overthinking_score']:.3f}")
    print(f"   ✓ Diagnosis: {analysis['diagnosis']}")

except Exception as e:
    print(f"   ✗ Failed: {e}")

print("\n" + "="*60)
print("Component testing complete!")
print("="*60)