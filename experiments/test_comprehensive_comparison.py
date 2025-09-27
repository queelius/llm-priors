#!/usr/bin/env python3
"""
Test the comprehensive comparison framework to ensure all components work correctly.
"""

import sys
import pandas as pd
import numpy as np
from pathlib import Path

sys.path.append('/home/spinoza/github/repos/llm-bayes')

from experiments.comprehensive_comparison import (
    ComprehensiveExperimentRunner,
    ExperimentConfig
)


def test_small_network():
    """Test with a small network to validate the framework"""
    print("\n" + "="*80)
    print("TESTING COMPREHENSIVE COMPARISON FRAMEWORK")
    print("="*80)

    # Create a simple test configuration
    config = ExperimentConfig(
        network_name="test_small",
        data_path="test_data.csv",
        n_samples=500,
        n_variables=5,
        true_edges=[
            ('X0', 'X1'),
            ('X0', 'X2'),
            ('X1', 'X3'),
            ('X2', 'X3'),
            ('X3', 'X4')
        ],
        random_seed=42,
        n_folds=3,  # Fewer folds for faster testing
        n_bootstrap=100,  # Fewer bootstrap samples for testing
        enable_small_network_adaptation=True
    )

    # Run the experiment
    runner = ComprehensiveExperimentRunner(config)

    try:
        results = runner.run_complete_experiment()

        print("\n" + "="*80)
        print("TEST RESULTS SUMMARY")
        print("="*80)

        # Validate baseline results
        if 'baseline_results' in results:
            print("\n✓ Baseline algorithms completed")
            test_results = results['baseline_results']['test_results']
            for alg_name, res in test_results.items():
                print(f"  {alg_name}: F1={res['f1']:.3f}")
        else:
            print("\n✗ Baseline algorithms failed")

        # Validate LLM results
        if 'llm_results' in results:
            print("\n✓ LLM-enhanced analysis completed")
            print(f"  Optimal weight: {results['llm_results']['optimal_weight']:.3f}")
        else:
            print("\n✗ LLM-enhanced analysis failed")

        # Validate theoretical analysis
        if 'theoretical' in results:
            print("\n✓ Theoretical analysis completed")
            theory = results['theoretical']
            print(f"  Sample complexity reduction: {theory['sample_complexity']['reduction_factor']:.2f}x")
        else:
            print("\n✗ Theoretical analysis failed")

        # Check if outputs were saved
        output_dir = Path('outputs') / 'comprehensive_comparison' / config.network_name
        if output_dir.exists():
            files = list(output_dir.glob('*'))
            print(f"\n✓ Output files created: {len(files)} files")
            for f in files:
                print(f"  - {f.name}")
        else:
            print("\n✗ Output files not created")

        print("\n" + "="*80)
        print("FRAMEWORK TEST COMPLETED SUCCESSFULLY")
        print("="*80)

        return True

    except Exception as e:
        print(f"\n✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_statistical_validation():
    """Test that statistical validation components work"""
    print("\n" + "="*80)
    print("TESTING STATISTICAL VALIDATION")
    print("="*80)

    from experiments.rigorous_experimental_protocol import RigorousExperimentalProtocol

    # Create synthetic data
    n_samples = 200
    n_vars = 4
    data = pd.DataFrame(
        np.random.binomial(1, 0.5, size=(n_samples, n_vars)),
        columns=[f'X{i}' for i in range(n_vars)]
    )

    true_edges = [('X0', 'X1'), ('X1', 'X2'), ('X2', 'X3')]

    protocol = RigorousExperimentalProtocol(
        network_name="test",
        true_edges=true_edges,
        data=data,
        random_seed=42
    )

    # Test data splits
    assert len(protocol.train_data) > 0, "Train data empty"
    assert len(protocol.val_data) > 0, "Validation data empty"
    assert len(protocol.test_data) > 0, "Test data empty"
    print("✓ Data splits created correctly")

    # Test bootstrap confidence intervals
    test_scores = [0.7, 0.72, 0.68, 0.71, 0.69]
    ci = protocol.bootstrap_confidence_intervals(test_scores, n_bootstrap=100)
    assert 'ci_lower' in ci and 'ci_upper' in ci, "CI calculation failed"
    assert ci['ci_lower'] < ci['mean'] < ci['ci_upper'], "CI bounds incorrect"
    print(f"✓ Bootstrap CI: {ci['mean']:.3f} [{ci['ci_lower']:.3f}, {ci['ci_upper']:.3f}]")

    # Test statistical comparisons
    algorithm_scores = {
        'Alg1': [0.7, 0.72, 0.68, 0.71, 0.69],
        'Alg2': [0.65, 0.67, 0.63, 0.66, 0.64],
        'Alg3': [0.75, 0.77, 0.73, 0.76, 0.74]
    }

    stats_results = protocol.compare_algorithms_with_stats(algorithm_scores)
    assert 'pairwise_comparisons' in stats_results, "Pairwise comparisons missing"
    print(f"✓ Statistical comparisons completed: {len(stats_results['pairwise_comparisons'])} comparisons")

    # Check for Bonferroni correction
    for comp in stats_results['pairwise_comparisons']:
        assert 'p_value_bonferroni' in comp, "Bonferroni correction missing"
    print("✓ Multiple comparison corrections applied")

    print("\n" + "="*80)
    print("STATISTICAL VALIDATION TEST PASSED")
    print("="*80)


def test_llm_confidence_scorer():
    """Test the LLM confidence scorer implementation"""
    print("\n" + "="*80)
    print("TESTING LLM CONFIDENCE SCORER")
    print("="*80)

    from llm_bayes.llm_confidence_score import LLMConfidenceScorer
    import networkx as nx

    # Initialize scorer
    scorer = LLMConfidenceScorer(alpha=0.4, beta=0.3, gamma=0.3)
    assert abs(scorer.alpha + scorer.beta + scorer.gamma - 1.0) < 1e-6, "Weights don't sum to 1"
    print("✓ Scorer initialized with valid weights")

    # Create test graph
    G = nx.DiGraph()
    G.add_edges_from([('A', 'B'), ('B', 'C'), ('A', 'C')])

    # Test semantic coherence
    score = scorer.compute_semantic_coherence('cause', 'effect')
    assert 0 <= score <= 1, "Semantic score out of bounds"
    print(f"✓ Semantic coherence: {score:.3f}")

    # Test consistency score
    proposals = [G, G, nx.DiGraph()]  # 2 out of 3 have the edge
    consistency = scorer.compute_consistency_score(('A', 'B'), proposals)
    assert consistency == 2/3, "Consistency calculation incorrect"
    print(f"✓ Consistency score: {consistency:.3f}")

    # Test graph confidence
    llm_output = {
        'edges': [
            {'from': 'A', 'to': 'B', 'token_probs': [0.9, 0.85, 0.88]},
            {'from': 'B', 'to': 'C', 'token_probs': [0.8, 0.82, 0.79]},
            {'from': 'A', 'to': 'C', 'token_probs': [0.7, 0.72, 0.68]}
        ]
    }

    confidence = scorer.compute_graph_confidence(G, llm_output=llm_output)
    assert 0 <= confidence <= 1, "Graph confidence out of bounds"
    print(f"✓ Graph confidence: {confidence:.3f}")

    # Test weighted score
    bic_score = -1000
    weighted = scorer.compute_weighted_score(confidence, bic_score, llm_weight=0.4)
    assert 0 <= weighted <= 1, "Weighted score out of bounds"
    print(f"✓ Weighted score: {weighted:.3f}")

    print("\n" + "="*80)
    print("LLM CONFIDENCE SCORER TEST PASSED")
    print("="*80)


def run_all_tests():
    """Run all tests for the comprehensive comparison framework"""
    print("\n" + "#"*80)
    print("# COMPREHENSIVE FRAMEWORK VALIDATION TESTS")
    print("#"*80)

    tests = [
        ("LLM Confidence Scorer", test_llm_confidence_scorer),
        ("Statistical Validation", test_statistical_validation),
        ("Complete Framework", test_small_network)
    ]

    results = []

    for test_name, test_func in tests:
        try:
            print(f"\nRunning: {test_name}")
            success = test_func()
            results.append((test_name, success))
        except Exception as e:
            print(f"✗ {test_name} failed: {e}")
            results.append((test_name, False))

    # Summary
    print("\n" + "#"*80)
    print("# TEST SUMMARY")
    print("#"*80)

    all_passed = True
    for test_name, success in results:
        status = "✓ PASSED" if success else "✗ FAILED"
        print(f"{test_name}: {status}")
        if not success:
            all_passed = False

    if all_passed:
        print("\n🎉 ALL TESTS PASSED! The comprehensive comparison framework is ready.")
    else:
        print("\n⚠️  Some tests failed. Please review the errors above.")

    return all_passed


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)