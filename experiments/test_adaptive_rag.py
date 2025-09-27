#!/usr/bin/env python3
"""
Test the adaptive Graph-RAG system for better generalization
"""

import json
import time
import numpy as np
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from llm_bayes.adaptive_structure_generator import AdaptiveStructureGenerator
from llm_bayes.optimized_structure_generator import OptimizedStructureGenerator
from llm_bayes.structure_generator import StructureGenerator
from llm_bayes.benchmarks import evaluate_structure_learning, load_asia_network
from test_generalization import (
    create_sachs_network, create_insurance_network,
    create_random_network, load_alarm_network
)


def test_adaptive_system():
    """
    Test adaptive RAG-based structure generator across multiple domains
    """
    print("="*70)
    print("TESTING ADAPTIVE GRAPH-RAG SYSTEM")
    print("="*70)

    # Initialize all generators
    print("\nInitializing generators...")
    adaptive_sg = AdaptiveStructureGenerator()
    optimized_sg = OptimizedStructureGenerator()
    original_sg = StructureGenerator()

    # First, visualize the knowledge graph
    print("\nVisualizing initial knowledge graph...")
    adaptive_sg.visualize_knowledge_graph()

    results = {}

    # Test 1: Asia Network (should still work well)
    print("\n" + "="*70)
    print("TEST 1: ASIA NETWORK (Medical Diagnosis)")
    print("="*70)

    true_model, data = load_asia_network()
    asia_desc = """
    Medical diagnosis network for lung diseases.
    Variables: recent Asia visit, smoking, tuberculosis, lung cancer,
    bronchitis, either TB or cancer, X-ray results, dyspnea.
    Asia increases TB risk, smoking causes cancer and bronchitis,
    both TB and cancer cause abnormal X-ray and dyspnea, bronchitis causes dyspnea.
    """

    # Analyze domain
    domain_analysis = adaptive_sg.analyze_domain(asia_desc, list(data.columns))
    print(f"\nDomain Analysis:")
    print(f"  Primary domain: {domain_analysis['primary_domain']}")
    print(f"  Confidence: {domain_analysis['confidence']:.2f}")
    print(f"  Community: {domain_analysis['community']}")
    print(f"  Similar examples: {domain_analysis['similar_examples']}")

    # Test all methods
    true_edges = list(true_model.edges())

    start = time.time()
    adaptive_edges = adaptive_sg.generate_from_description(list(data.columns), asia_desc)
    adaptive_time = time.time() - start
    adaptive_eval = evaluate_structure_learning(true_edges, adaptive_edges)

    start = time.time()
    optimized_edges = optimized_sg.generate_from_description(list(data.columns), asia_desc)
    optimized_time = time.time() - start
    optimized_eval = evaluate_structure_learning(true_edges, optimized_edges)

    print(f"\nResults:")
    print(f"  Adaptive RAG: SHD={adaptive_eval['shd']}, F1={adaptive_eval['f1']:.3f}, Time={adaptive_time:.2f}s")
    print(f"  Optimized:    SHD={optimized_eval['shd']}, F1={optimized_eval['f1']:.3f}, Time={optimized_time:.2f}s")

    results['asia'] = {
        'adaptive': adaptive_eval['f1'],
        'optimized': optimized_eval['f1']
    }

    # Test 2: Sachs Network (Biology - different domain)
    print("\n" + "="*70)
    print("TEST 2: SACHS NETWORK (Protein Signaling)")
    print("="*70)

    sachs_edges, sachs_data, sachs_desc = create_sachs_network()

    domain_analysis = adaptive_sg.analyze_domain(sachs_desc, list(sachs_data.columns))
    print(f"\nDomain Analysis:")
    print(f"  Primary domain: {domain_analysis['primary_domain']}")
    print(f"  Confidence: {domain_analysis['confidence']:.2f}")
    print(f"  Similar examples: {domain_analysis['similar_examples'][:3]}")

    start = time.time()
    adaptive_edges = adaptive_sg.generate_from_description(list(sachs_data.columns), sachs_desc)
    adaptive_time = time.time() - start
    adaptive_eval = evaluate_structure_learning(sachs_edges, adaptive_edges)

    start = time.time()
    optimized_edges = optimized_sg.generate_from_description(list(sachs_data.columns), sachs_desc)
    optimized_time = time.time() - start
    optimized_eval = evaluate_structure_learning(sachs_edges, optimized_edges)

    print(f"\nResults:")
    print(f"  Adaptive RAG: SHD={adaptive_eval['shd']}, F1={adaptive_eval['f1']:.3f}, Time={adaptive_time:.2f}s")
    print(f"  Optimized:    SHD={optimized_eval['shd']}, F1={optimized_eval['f1']:.3f}, Time={optimized_time:.2f}s")

    results['sachs'] = {
        'adaptive': adaptive_eval['f1'],
        'optimized': optimized_eval['f1']
    }

    # Test 3: Insurance Network (Finance - different domain)
    print("\n" + "="*70)
    print("TEST 3: INSURANCE NETWORK (Risk Assessment)")
    print("="*70)

    insurance_edges, insurance_data, insurance_desc = create_insurance_network()

    domain_analysis = adaptive_sg.analyze_domain(insurance_desc, list(insurance_data.columns))
    print(f"\nDomain Analysis:")
    print(f"  Primary domain: {domain_analysis['primary_domain']}")
    print(f"  Confidence: {domain_analysis['confidence']:.2f}")

    start = time.time()
    adaptive_edges = adaptive_sg.generate_from_description(list(insurance_data.columns), insurance_desc)
    adaptive_time = time.time() - start
    adaptive_eval = evaluate_structure_learning(insurance_edges, adaptive_edges)

    start = time.time()
    optimized_edges = optimized_sg.generate_from_description(list(insurance_data.columns), insurance_desc)
    optimized_time = time.time() - start
    optimized_eval = evaluate_structure_learning(insurance_edges, optimized_edges)

    print(f"\nResults:")
    print(f"  Adaptive RAG: SHD={adaptive_eval['shd']}, F1={adaptive_eval['f1']:.3f}, Time={adaptive_time:.2f}s")
    print(f"  Optimized:    SHD={optimized_eval['shd']}, F1={optimized_eval['f1']:.3f}, Time={optimized_time:.2f}s")

    results['insurance'] = {
        'adaptive': adaptive_eval['f1'],
        'optimized': optimized_eval['f1']
    }

    # Test 4: Novel domain - Weather (not in knowledge base)
    print("\n" + "="*70)
    print("TEST 4: NOVEL DOMAIN - WEATHER PREDICTION")
    print("="*70)

    weather_edges = [
        ('Temperature', 'Humidity'),
        ('Pressure', 'Temperature'),
        ('Pressure', 'WindSpeed'),
        ('Humidity', 'Clouds'),
        ('Clouds', 'Precipitation'),
        ('Temperature', 'Precipitation'),
    ]

    weather_desc = """
    Weather prediction network.
    Atmospheric pressure affects temperature and wind speed.
    Temperature influences humidity levels.
    Humidity creates cloud formation.
    Clouds and temperature together determine precipitation.
    """

    weather_vars = ['Pressure', 'Temperature', 'Humidity', 'WindSpeed', 'Clouds', 'Precipitation']

    domain_analysis = adaptive_sg.analyze_domain(weather_desc, weather_vars)
    print(f"\nDomain Analysis:")
    print(f"  Primary domain: {domain_analysis['primary_domain']}")
    print(f"  Confidence: {domain_analysis['confidence']:.2f}")
    print(f"  Note: This is a novel domain not in training data")

    start = time.time()
    adaptive_edges = adaptive_sg.generate_from_description(weather_vars, weather_desc)
    adaptive_time = time.time() - start
    adaptive_eval = evaluate_structure_learning(weather_edges, adaptive_edges)

    start = time.time()
    optimized_edges = optimized_sg.generate_from_description(weather_vars, weather_desc)
    optimized_time = time.time() - start
    optimized_eval = evaluate_structure_learning(weather_edges, optimized_edges)

    print(f"\nResults:")
    print(f"  Adaptive RAG: SHD={adaptive_eval['shd']}, F1={adaptive_eval['f1']:.3f}, Time={adaptive_time:.2f}s")
    print(f"  Optimized:    SHD={optimized_eval['shd']}, F1={optimized_eval['f1']:.3f}, Time={optimized_time:.2f}s")

    results['weather'] = {
        'adaptive': adaptive_eval['f1'],
        'optimized': optimized_eval['f1']
    }

    # Now update knowledge base with weather example
    print("\nUpdating knowledge base with weather network...")
    adaptive_sg.update_knowledge(
        domain="meteorology",
        description=weather_desc,
        variables=weather_vars,
        true_edges=weather_edges,
        performance={'adaptive': adaptive_eval['f1']}
    )

    # Test 5: Another weather-like problem (should now perform better)
    print("\n" + "="*70)
    print("TEST 5: CLIMATE SYSTEM (Similar to Weather)")
    print("="*70)

    climate_edges = [
        ('CO2', 'Temperature'),
        ('SolarRadiation', 'Temperature'),
        ('Temperature', 'IceCover'),
        ('Temperature', 'SeaLevel'),
        ('IceCover', 'SeaLevel'),
    ]

    climate_desc = """
    Climate system network.
    CO2 levels and solar radiation affect global temperature.
    Temperature influences ice cover and sea levels.
    Ice cover also affects sea level through melting.
    """

    climate_vars = ['CO2', 'SolarRadiation', 'Temperature', 'IceCover', 'SeaLevel']

    domain_analysis = adaptive_sg.analyze_domain(climate_desc, climate_vars)
    print(f"\nDomain Analysis:")
    print(f"  Primary domain: {domain_analysis['primary_domain']}")
    print(f"  Should now recognize similarity to weather domain")

    start = time.time()
    adaptive_edges = adaptive_sg.generate_from_description(climate_vars, climate_desc)
    adaptive_time = time.time() - start
    adaptive_eval = evaluate_structure_learning(climate_edges, adaptive_edges)

    start = time.time()
    optimized_edges = optimized_sg.generate_from_description(climate_vars, climate_desc)
    optimized_time = time.time() - start
    optimized_eval = evaluate_structure_learning(climate_edges, optimized_edges)

    print(f"\nResults:")
    print(f"  Adaptive RAG: SHD={adaptive_eval['shd']}, F1={adaptive_eval['f1']:.3f}")
    print(f"  Optimized:    SHD={optimized_eval['shd']}, F1={optimized_eval['f1']:.3f}")

    results['climate'] = {
        'adaptive': adaptive_eval['f1'],
        'optimized': optimized_eval['f1']
    }

    # Summary
    print("\n" + "="*70)
    print("SUMMARY: ADAPTIVE vs OPTIMIZED PERFORMANCE")
    print("="*70)

    print(f"\n{'Domain':<15} {'Adaptive F1':<15} {'Optimized F1':<15} {'Winner':<10}")
    print("-" * 55)

    adaptive_wins = 0
    optimized_wins = 0

    for domain, scores in results.items():
        adaptive_f1 = scores['adaptive']
        optimized_f1 = scores['optimized']
        winner = "Adaptive" if adaptive_f1 > optimized_f1 else "Optimized"

        if adaptive_f1 > optimized_f1:
            adaptive_wins += 1
        else:
            optimized_wins += 1

        print(f"{domain:<15} {adaptive_f1:<15.3f} {optimized_f1:<15.3f} {winner:<10}")

    print(f"\n📊 Final Score:")
    print(f"   Adaptive RAG wins: {adaptive_wins}/{len(results)}")
    print(f"   Optimized wins:    {optimized_wins}/{len(results)}")

    avg_adaptive = np.mean([s['adaptive'] for s in results.values()])
    avg_optimized = np.mean([s['optimized'] for s in results.values()])

    print(f"\n📈 Average Performance:")
    print(f"   Adaptive RAG: {avg_adaptive:.3f}")
    print(f"   Optimized:    {avg_optimized:.3f}")

    if avg_adaptive > avg_optimized:
        improvement = (avg_adaptive - avg_optimized) / avg_optimized * 100
        print(f"\n✅ Adaptive RAG shows {improvement:.1f}% better generalization!")
    else:
        print(f"\n❌ Optimized still performs better on average")

    # Visualize updated knowledge graph
    print("\n\nVisualizing updated knowledge graph with new examples...")
    adaptive_sg.visualize_knowledge_graph(save_path="outputs/knowledge_graph_updated.png")

    # Save results
    Path('outputs').mkdir(exist_ok=True)
    with open('outputs/adaptive_rag_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    print("\n✓ Results saved to outputs/adaptive_rag_results.json")


if __name__ == "__main__":
    test_adaptive_system()