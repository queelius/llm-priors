#!/usr/bin/env python3
"""
Compare original vs optimized structure generator performance on Asia network
"""

import time
import json
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from llm_bayes.structure_generator import StructureGenerator
from llm_bayes.optimized_structure_generator import OptimizedStructureGenerator
from llm_bayes.benchmarks import load_asia_network, evaluate_structure_learning
from pgmpy.estimators import HillClimbSearch


def compare_generators():
    """Compare original and optimized generators on Asia network"""

    print("="*70)
    print("COMPARING ORIGINAL VS OPTIMIZED STRUCTURE GENERATORS")
    print("="*70)

    # Load Asia network ground truth
    true_model, data = load_asia_network()
    true_edges = list(true_model.edges())
    variables = list(true_model.nodes())

    print(f"\nAsia Network Ground Truth:")
    print(f"  Variables: {variables}")
    print(f"  True edges ({len(true_edges)}):")
    for edge in sorted(true_edges):
        print(f"    {edge[0]} → {edge[1]}")

    # Domain description for Asia network
    asia_description = """
    Medical diagnosis network for lung diseases.
    Variables represent: recent visit to Asia, smoking habits, tuberculosis,
    lung cancer, bronchitis, either TB or cancer (hidden syndrome variable),
    X-ray results, and dyspnea (shortness of breath).
    Causal relationships: Asia visit increases TB risk, smoking causes lung cancer
    and bronchitis, both TB and cancer can cause abnormal X-ray and dyspnea,
    bronchitis also causes dyspnea. The 'either' variable represents whether
    the patient has tuberculosis OR lung cancer.
    """

    results = {}

    print("\n" + "="*70)
    print("BASELINE: HILL CLIMBING")
    print("="*70)

    start = time.time()
    hc = HillClimbSearch(data)
    hc_model = hc.estimate()
    hc_edges = list(hc_model.edges())
    hc_time = time.time() - start

    hc_eval = evaluate_structure_learning(true_edges, hc_edges)
    print(f"  Time: {hc_time:.2f}s")
    print(f"  SHD: {hc_eval['shd']}")
    print(f"  Precision: {hc_eval['precision']:.3f}")
    print(f"  Recall: {hc_eval['recall']:.3f}")
    print(f"  F1 Score: {hc_eval['f1']:.3f}")
    print(f"  Missing edges: {hc_eval['missing_edges']}")
    print(f"  Extra edges: {hc_eval['extra_edges']}")

    results['hill_climbing'] = hc_eval
    results['hill_climbing']['time'] = hc_time

    # Test Original Generator
    print("\n" + "="*70)
    print("ORIGINAL STRUCTURE GENERATOR")
    print("="*70)

    sg_original = StructureGenerator()

    # Test with description
    print("\n1. Original - From Description:")
    start = time.time()
    orig_desc_edges = sg_original.generate_from_description(variables, asia_description)
    orig_desc_time = time.time() - start

    orig_desc_eval = evaluate_structure_learning(true_edges, orig_desc_edges)
    print(f"  Time: {orig_desc_time:.2f}s")
    print(f"  SHD: {orig_desc_eval['shd']}")
    print(f"  Precision: {orig_desc_eval['precision']:.3f}")
    print(f"  Recall: {orig_desc_eval['recall']:.3f}")
    print(f"  F1 Score: {orig_desc_eval['f1']:.3f}")

    results['original_description'] = orig_desc_eval
    results['original_description']['time'] = orig_desc_time

    # Test with data (hybrid)
    print("\n2. Original - Hybrid (LLM + Data):")
    start = time.time()
    orig_hybrid_edges = sg_original.generate_from_data(data, method="hybrid")
    orig_hybrid_time = time.time() - start

    orig_hybrid_eval = evaluate_structure_learning(true_edges, orig_hybrid_edges)
    print(f"  Time: {orig_hybrid_time:.2f}s")
    print(f"  SHD: {orig_hybrid_eval['shd']}")
    print(f"  Precision: {orig_hybrid_eval['precision']:.3f}")
    print(f"  Recall: {orig_hybrid_eval['recall']:.3f}")
    print(f"  F1 Score: {orig_hybrid_eval['f1']:.3f}")

    results['original_hybrid'] = orig_hybrid_eval
    results['original_hybrid']['time'] = orig_hybrid_time

    # Test Optimized Generator
    print("\n" + "="*70)
    print("OPTIMIZED STRUCTURE GENERATOR")
    print("="*70)

    sg_optimized = OptimizedStructureGenerator()

    # Test with description
    print("\n1. Optimized - From Description:")
    start = time.time()
    opt_desc_edges = sg_optimized.generate_from_description(variables, asia_description)
    opt_desc_time = time.time() - start

    opt_desc_eval = evaluate_structure_learning(true_edges, opt_desc_edges)
    print(f"  Time: {opt_desc_time:.2f}s")
    print(f"  SHD: {opt_desc_eval['shd']}")
    print(f"  Precision: {opt_desc_eval['precision']:.3f}")
    print(f"  Recall: {opt_desc_eval['recall']:.3f}")
    print(f"  F1 Score: {opt_desc_eval['f1']:.3f}")

    # Show learned edges for analysis
    print(f"\n  Learned edges ({len(opt_desc_edges)}):")
    for edge in sorted(opt_desc_edges):
        status = "✓" if edge in true_edges else "✗"
        print(f"    {status} {edge[0]} → {edge[1]}")

    missing = set(true_edges) - set(opt_desc_edges)
    if missing:
        print(f"\n  Missing edges:")
        for edge in sorted(missing):
            print(f"    {edge[0]} → {edge[1]}")

    results['optimized_description'] = opt_desc_eval
    results['optimized_description']['time'] = opt_desc_time

    # Test with data (hybrid)
    print("\n2. Optimized - Hybrid (LLM + Data):")
    start = time.time()
    opt_hybrid_edges = sg_optimized.generate_from_data(data, method="hybrid")
    opt_hybrid_time = time.time() - start

    opt_hybrid_eval = evaluate_structure_learning(true_edges, opt_hybrid_edges)
    print(f"  Time: {opt_hybrid_time:.2f}s")
    print(f"  SHD: {opt_hybrid_eval['shd']}")
    print(f"  Precision: {opt_hybrid_eval['precision']:.3f}")
    print(f"  Recall: {opt_hybrid_eval['recall']:.3f}")
    print(f"  F1 Score: {opt_hybrid_eval['f1']:.3f}")

    print(f"\n  Learned edges ({len(opt_hybrid_edges)}):")
    for edge in sorted(opt_hybrid_edges):
        status = "✓" if edge in true_edges else "✗"
        print(f"    {status} {edge[0]} → {edge[1]}")

    missing = set(true_edges) - set(opt_hybrid_edges)
    if missing:
        print(f"\n  Missing edges:")
        for edge in sorted(missing):
            print(f"    {edge[0]} → {edge[1]}")

    results['optimized_hybrid'] = opt_hybrid_eval
    results['optimized_hybrid']['time'] = opt_hybrid_time

    # Summary comparison
    print("\n" + "="*70)
    print("PERFORMANCE SUMMARY")
    print("="*70)

    print("\n" + " "*15 + "SHD ↓" + " "*5 + "F1 ↑" + " "*6 + "Precision" + " "*3 + "Recall" + " "*5 + "Time")
    print("-"*70)

    for method, label in [
        ('hill_climbing', 'Hill Climbing'),
        ('original_description', 'Original (Desc)'),
        ('original_hybrid', 'Original (Hybrid)'),
        ('optimized_description', 'Optimized (Desc)'),
        ('optimized_hybrid', 'Optimized (Hybrid)')
    ]:
        if method in results:
            r = results[method]
            print(f"{label:20} {r['shd']:3d}   {r['f1']:.3f}    {r['precision']:.3f}      {r['recall']:.3f}    {r['time']:6.2f}s")

    # Calculate improvements
    print("\n" + "="*70)
    print("IMPROVEMENTS (Optimized vs Original)")
    print("="*70)

    if 'original_hybrid' in results and 'optimized_hybrid' in results:
        orig = results['original_hybrid']
        opt = results['optimized_hybrid']

        shd_improvement = orig['shd'] - opt['shd']
        f1_improvement = (opt['f1'] - orig['f1']) * 100

        print(f"\nHybrid Method Improvements:")
        print(f"  SHD: {orig['shd']} → {opt['shd']} (improved by {shd_improvement})")
        print(f"  F1:  {orig['f1']:.3f} → {opt['f1']:.3f} (improved by {f1_improvement:.1f}%)")

        if opt['shd'] < 4:
            print(f"\n✓ GOAL ACHIEVED: SHD < 4 (current: {opt['shd']})")
        if opt['f1'] > 0.80:
            print(f"✓ GOAL ACHIEVED: F1 > 0.80 (current: {opt['f1']:.3f})")

    # Save results
    Path('outputs').mkdir(exist_ok=True)
    with open('outputs/optimization_comparison.json', 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n✓ Results saved to outputs/optimization_comparison.json")

    # Visualize best result
    best_method = min(results.items(), key=lambda x: x[1]['shd'])
    print(f"\nBest performing method: {best_method[0]} (SHD={best_method[1]['shd']})")

    if 'optimized' in best_method[0]:
        if 'hybrid' in best_method[0]:
            sg_optimized.visualize_structure(opt_hybrid_edges, 'outputs/asia_optimized.png')
        else:
            sg_optimized.visualize_structure(opt_desc_edges, 'outputs/asia_optimized.png')
        print("✓ Visualization saved to outputs/asia_optimized.png")


if __name__ == "__main__":
    compare_generators()