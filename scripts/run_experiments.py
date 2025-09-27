#!/usr/bin/env python3
"""
Run experiments comparing LLM-based structure learning with classical methods
"""

import json
import time
from pathlib import Path
import pandas as pd
import numpy as np
from llm_bayes import StructureGenerator, BayesInferenceAPI
from llm_bayes.benchmarks import (
    load_asia_network, load_alarm_network, evaluate_structure_learning
)
from pgmpy.estimators import PC, HillClimbSearch
import warnings
warnings.filterwarnings('ignore')


def test_asia_network():
    """Test structure learning on Asia network"""
    print("\n" + "="*60)
    print("ASIA NETWORK BENCHMARK")
    print("="*60)

    # Load ground truth
    true_model, data = load_asia_network()
    true_edges = list(true_model.edges())

    print(f"\nGround Truth:")
    print(f"  Nodes: {true_model.nodes()}")
    print(f"  Edges: {len(true_edges)}")
    print(f"  Data samples: {len(data)}")

    # Initialize Structure Generator
    sg = StructureGenerator()

    # Test 1: LLM with domain description
    print("\n1. LLM-based Structure Learning (from description)...")

    asia_description = """
    Medical diagnosis network for lung diseases.
    Variables represent: recent visit to Asia, smoking habits, tuberculosis,
    lung cancer, bronchitis, either TB or cancer, X-ray results, and dyspnea (shortness of breath).
    Causal relationships: Asia visit increases TB risk, smoking causes lung cancer and bronchitis,
    both TB and cancer can cause abnormal X-ray and dyspnea, bronchitis also causes dyspnea.
    """

    variables = list(true_model.nodes())
    start_time = time.time()
    llm_edges_desc = sg.generate_from_description(variables, asia_description)
    llm_time_desc = time.time() - start_time

    eval_llm_desc = evaluate_structure_learning(true_edges, llm_edges_desc)
    print(f"  Time: {llm_time_desc:.2f}s")
    print(f"  SHD: {eval_llm_desc['shd']}")
    print(f"  Precision: {eval_llm_desc['precision']:.3f}")
    print(f"  Recall: {eval_llm_desc['recall']:.3f}")
    print(f"  F1: {eval_llm_desc['f1']:.3f}")

    # Test 2: LLM with data
    print("\n2. LLM-based Structure Learning (from data)...")
    start_time = time.time()
    llm_edges_data = sg.generate_from_data(data, method="llm")
    llm_time_data = time.time() - start_time

    eval_llm_data = evaluate_structure_learning(true_edges, llm_edges_data)
    print(f"  Time: {llm_time_data:.2f}s")
    print(f"  SHD: {eval_llm_data['shd']}")
    print(f"  Precision: {eval_llm_data['precision']:.3f}")
    print(f"  Recall: {eval_llm_data['recall']:.3f}")
    print(f"  F1: {eval_llm_data['f1']:.3f}")

    # Test 3: Classical Hill Climbing
    print("\n3. Classical Hill Climbing...")
    start_time = time.time()
    try:
        hc = HillClimbSearch(data)
        hc_model = hc.estimate()
        hc_edges = list(hc_model.edges())
        hc_time = time.time() - start_time

        eval_hc = evaluate_structure_learning(true_edges, hc_edges)
        print(f"  Time: {hc_time:.2f}s")
        print(f"  SHD: {eval_hc['shd']}")
        print(f"  Precision: {eval_hc['precision']:.3f}")
        print(f"  Recall: {eval_hc['recall']:.3f}")
        print(f"  F1: {eval_hc['f1']:.3f}")
    except Exception as e:
        print(f"  Failed: {e}")
        eval_hc = {'shd': 999, 'precision': 0, 'recall': 0, 'f1': 0}
        hc_time = 0

    # Test 4: Hybrid approach
    print("\n4. Hybrid (LLM + Classical)...")
    start_time = time.time()
    hybrid_edges = sg.generate_from_data(data, method="hybrid")
    hybrid_time = time.time() - start_time

    eval_hybrid = evaluate_structure_learning(true_edges, hybrid_edges)
    print(f"  Time: {hybrid_time:.2f}s")
    print(f"  SHD: {eval_hybrid['shd']}")
    print(f"  Precision: {eval_hybrid['precision']:.3f}")
    print(f"  Recall: {eval_hybrid['recall']:.3f}")
    print(f"  F1: {eval_hybrid['f1']:.3f}")

    # Test 5: PC algorithm (constraint-based)
    print("\n5. PC Algorithm (constraint-based)...")
    start_time = time.time()
    try:
        pc = PC(data)
        pc_model = pc.estimate()
        pc_edges = list(pc_model.edges())
        pc_time = time.time() - start_time

        eval_pc = evaluate_structure_learning(true_edges, pc_edges)
        print(f"  Time: {pc_time:.2f}s")
        print(f"  SHD: {eval_pc['shd']}")
        print(f"  Precision: {eval_pc['precision']:.3f}")
        print(f"  Recall: {eval_pc['recall']:.3f}")
        print(f"  F1: {eval_pc['f1']:.3f}")
    except Exception as e:
        print(f"  Failed: {e}")
        eval_pc = {'shd': 999, 'precision': 0, 'recall': 0, 'f1': 0}
        pc_time = 0

    # Create results summary
    results = {
        'asia_network': {
            'true_edges': len(true_edges),
            'n_samples': len(data),
            'methods': {
                'LLM_description': {
                    'shd': eval_llm_desc['shd'],
                    'precision': eval_llm_desc['precision'],
                    'recall': eval_llm_desc['recall'],
                    'f1': eval_llm_desc['f1'],
                    'time': llm_time_desc
                },
                'LLM_data': {
                    'shd': eval_llm_data['shd'],
                    'precision': eval_llm_data['precision'],
                    'recall': eval_llm_data['recall'],
                    'f1': eval_llm_data['f1'],
                    'time': llm_time_data
                },
                'Hill_Climbing': {
                    'shd': eval_hc['shd'],
                    'precision': eval_hc['precision'],
                    'recall': eval_hc['recall'],
                    'f1': eval_hc['f1'],
                    'time': hc_time
                },
                'Hybrid': {
                    'shd': eval_hybrid['shd'],
                    'precision': eval_hybrid['precision'],
                    'recall': eval_hybrid['recall'],
                    'f1': eval_hybrid['f1'],
                    'time': hybrid_time
                },
                'PC': {
                    'shd': eval_pc['shd'],
                    'precision': eval_pc['precision'],
                    'recall': eval_pc['recall'],
                    'f1': eval_pc['f1'],
                    'time': pc_time
                }
            }
        }
    }

    # Visualize best result
    print("\n6. Visualizing best structure...")
    best_method = min(results['asia_network']['methods'].items(),
                     key=lambda x: x[1]['shd'])
    print(f"  Best method: {best_method[0]} (SHD={best_method[1]['shd']})")

    if best_method[0] == 'LLM_description':
        best_edges = llm_edges_desc
    elif best_method[0] == 'LLM_data':
        best_edges = llm_edges_data
    elif best_method[0] == 'Hybrid':
        best_edges = hybrid_edges
    elif best_method[0] == 'Hill_Climbing':
        best_edges = hc_edges
    else:
        best_edges = pc_edges

    # Save visualization
    Path('outputs').mkdir(exist_ok=True)
    sg.visualize_structure(best_edges, 'outputs/asia_learned.png')
    sg.visualize_structure(true_edges, 'outputs/asia_true.png')

    return results


def test_inference_api():
    """Test the inference API capabilities"""
    print("\n" + "="*60)
    print("INFERENCE API TEST")
    print("="*60)

    # Load Asia network
    true_model, data = load_asia_network()

    # Create inference API with true structure
    api = BayesInferenceAPI(list(true_model.edges()), data)

    # Test marginal query
    print("\n1. Marginal Query: P(lung cancer)")
    result = api.marginal(['lung'])
    print(f"  {result}")

    # Test conditional query
    print("\n2. Conditional Query: P(lung cancer | smoker)")
    result = api.marginal(['lung'], evidence={'smoke': 1})
    print(f"  {result}")

    # Test MAP query
    print("\n3. MAP Query: Most likely diagnosis given symptoms")
    result = api.map_query(evidence={'xray': 1, 'dysp': 1})
    print(f"  {result}")

    # Test abduction
    print("\n4. Abduction: P(smoking, asia visit | positive xray)")
    result = api.abduction({'xray': 1}, ['smoke', 'asia'])
    print(f"  {result}")

    # Test Markov blanket
    print("\n5. Markov Blanket of 'either'")
    mb = api.get_markov_blanket('either')
    print(f"  {mb}")


def test_alarm_subset():
    """Test on simplified ALARM network"""
    print("\n" + "="*60)
    print("ALARM NETWORK BENCHMARK (Simplified)")
    print("="*60)

    true_edges, data = load_alarm_network()

    print(f"\nGround Truth:")
    print(f"  Edges: {len(true_edges)}")
    print(f"  Data samples: {len(data)}")

    sg = StructureGenerator()

    # Test with data only
    print("\n1. LLM-based Structure Learning...")
    start_time = time.time()
    llm_edges = sg.generate_from_data(data, method="hybrid")
    llm_time = time.time() - start_time

    eval_llm = evaluate_structure_learning(true_edges, llm_edges)
    print(f"  Time: {llm_time:.2f}s")
    print(f"  SHD: {eval_llm['shd']}")
    print(f"  Precision: {eval_llm['precision']:.3f}")
    print(f"  Recall: {eval_llm['recall']:.3f}")
    print(f"  F1: {eval_llm['f1']:.3f}")

    return eval_llm


def main():
    print("="*60)
    print("LLM-BAYES EXPERIMENTAL EVALUATION")
    print("="*60)

    # Run experiments
    asia_results = test_asia_network()
    test_inference_api()
    alarm_results = test_alarm_subset()

    # Save results
    Path('outputs').mkdir(exist_ok=True)
    with open('outputs/results.json', 'w') as f:
        json.dump({
            'asia': asia_results,
            'alarm_summary': {
                'shd': alarm_results['shd'],
                'f1': alarm_results['f1']
            }
        }, f, indent=2)

    # Print summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)

    print("\nAsia Network Results:")
    for method, metrics in asia_results['asia_network']['methods'].items():
        print(f"  {method:20s} SHD={metrics['shd']:3d}  F1={metrics['f1']:.3f}  Time={metrics['time']:.2f}s")

    print("\nAlarm Network Results:")
    print(f"  Hybrid Method        SHD={alarm_results['shd']:3d}  F1={alarm_results['f1']:.3f}")

    print("\n✓ Results saved to outputs/results.json")
    print("✓ Visualizations saved to outputs/")


if __name__ == "__main__":
    main()