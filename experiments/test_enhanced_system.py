#!/usr/bin/env python3
"""
Test the enhanced RAG system with better embeddings and thresholds
"""

import time
import numpy as np
import json
from pathlib import Path
import networkx as nx

from llm_bayes.enhanced_graph_rag import create_enriched_knowledge_base
from llm_bayes.adaptive_structure_generator import AdaptiveStructureGenerator
from llm_bayes.optimized_structure_generator import OptimizedStructureGenerator
from llm_bayes.benchmarks import evaluate_structure_learning, load_asia_network


def test_enhanced_rag():
    """Test enhanced RAG with Ollama embeddings and 0.7 threshold"""

    print("="*70)
    print("TESTING ENHANCED GRAPH-RAG WITH OLLAMA EMBEDDINGS")
    print("="*70)

    # Create enhanced knowledge base
    print("\nInitializing enhanced knowledge base...")
    enhanced_rag = create_enriched_knowledge_base()
    enhanced_rag.build_similarity_network()
    enhanced_rag.detect_communities()

    # Get network statistics
    stats = enhanced_rag.get_network_stats()

    print(f"\n📊 Network Configuration:")
    print(f"  • Embedding model: nomic-embed-text (768-dim via Ollama)")
    print(f"  • Min similarity threshold: {enhanced_rag.min_similarity}")
    print(f"  • Strong similarity threshold: {enhanced_rag.strong_similarity}")

    print(f"\n🌐 Network Properties:")
    print(f"  • Nodes: {stats['n_nodes']}")
    print(f"  • Edges: {stats['n_edges']}")
    print(f"  • Density: {stats['density']:.3f}")
    print(f"  • Components: {stats['n_components']}")
    print(f"  • Communities: {stats['n_communities']}")
    if 'avg_similarity' in stats:
        print(f"  • Avg similarity: {stats['avg_similarity']:.3f}")
        print(f"  • Strong edges: {stats['n_strong_edges']} ({stats['pct_strong_edges']:.1f}%)")

    # Create generators
    print("\n🔧 Initializing generators...")

    # Enhanced RAG generator
    enhanced_gen = AdaptiveStructureGenerator(
        ollama_host="http://192.168.0.225:11434",
        model="qwen2.5vl:latest"
    )
    # Replace RAG system with enhanced one
    enhanced_gen.rag_system = enhanced_rag

    # Baseline optimized generator for comparison
    optimized_gen = OptimizedStructureGenerator()

    # Test cases
    asia_net, _ = load_asia_network()  # Returns (network, data)
    test_cases = [
        {
            'name': 'asia',
            'network': asia_net,
            'description': 'Medical diagnosis network with symptoms and diseases'
        },
        {
            'name': 'sachs',
            'network': create_sachs_network(),
            'description': 'Protein signaling pathways in human cells'
        },
        {
            'name': 'insurance',
            'network': create_insurance_network(),
            'description': 'Insurance risk assessment based on demographics and behavior'
        },
        {
            'name': 'weather',
            'network': create_weather_network(),
            'description': 'Weather prediction based on atmospheric conditions'
        }
    ]

    results = {}

    for test in test_cases:
        name = test['name']
        true_net = test['network']
        description = test['description']
        variables = list(true_net.nodes())

        print(f"\n{'='*70}")
        print(f"TEST: {name.upper()}")
        print(f"Description: {description}")
        print(f"Variables: {variables}")
        print(f"{'='*70}")

        try:
            # Test with enhanced RAG
            print(f"\n1. Enhanced RAG (threshold={enhanced_rag.min_similarity}):")

            # Show retrieved examples
            retrieved = enhanced_rag.retrieve_examples(description, variables, n_examples=3)
            print(f"   Retrieved examples: {[ex.id for ex in retrieved]}")

            start = time.time()
            learned_enhanced = enhanced_gen.generate_from_description(variables, description)
            enhanced_time = time.time() - start

            enhanced_metrics = evaluate_structure_learning(true_net, learned_enhanced)
            print(f"   ✓ SHD={enhanced_metrics['shd']}, F1={enhanced_metrics['f1_score']:.3f}, Time={enhanced_time:.2f}s")

            # Test with optimized baseline
            print(f"\n2. Optimized baseline:")
            start = time.time()
            learned_opt = optimized_gen.learn_structure_from_variables(variables)
            opt_time = time.time() - start

            opt_metrics = evaluate_structure_learning(true_net, learned_opt)
            print(f"   ✓ SHD={opt_metrics['shd']}, F1={opt_metrics['f1_score']:.3f}, Time={opt_time:.2f}s")

            # Store results
            results[name] = {
                'enhanced': enhanced_metrics['f1_score'],
                'optimized': opt_metrics['f1_score'],
                'enhanced_shd': enhanced_metrics['shd'],
                'optimized_shd': opt_metrics['shd'],
                'enhanced_time': enhanced_time,
                'optimized_time': opt_time
            }

            # Show improvement
            improvement = ((enhanced_metrics['f1_score'] - opt_metrics['f1_score']) /
                         opt_metrics['f1_score'] * 100) if opt_metrics['f1_score'] > 0 else 0

            if improvement > 0:
                print(f"   📈 Enhanced RAG: +{improvement:.1f}% better F1")
            elif improvement < 0:
                print(f"   📉 Enhanced RAG: {improvement:.1f}% worse F1")
            else:
                print(f"   ➡️  Same performance")

        except Exception as e:
            print(f"   ❌ Error: {e}")
            import traceback
            traceback.print_exc()
            results[name] = {'error': str(e)}

    # Summary
    print(f"\n{'='*70}")
    print("SUMMARY: ENHANCED vs OPTIMIZED")
    print(f"{'='*70}\n")

    print(f"{'Network':<12} {'Enhanced F1':<12} {'Optimized F1':<12} {'Δ F1':<10} {'Winner':<10}")
    print("-"*60)

    enhanced_wins = 0
    opt_wins = 0
    ties = 0
    enhanced_f1_sum = 0
    opt_f1_sum = 0
    count = 0

    for name, res in results.items():
        if 'error' not in res:
            enh_f1 = res['enhanced']
            opt_f1 = res['optimized']
            delta = enh_f1 - opt_f1

            enhanced_f1_sum += enh_f1
            opt_f1_sum += opt_f1
            count += 1

            if delta > 0.01:  # Enhanced wins
                winner = "Enhanced ✓"
                enhanced_wins += 1
            elif delta < -0.01:  # Optimized wins
                winner = "Optimized"
                opt_wins += 1
            else:
                winner = "Tie"
                ties += 1

            print(f"{name:<12} {enh_f1:<12.3f} {opt_f1:<12.3f} {delta:+.3f}      {winner:<10}")

    if count > 0:
        print(f"\n📊 Overall Results:")
        print(f"   • Enhanced wins: {enhanced_wins}/{count}")
        print(f"   • Optimized wins: {opt_wins}/{count}")
        print(f"   • Ties: {ties}/{count}")

        print(f"\n📈 Average F1 Score:")
        enhanced_avg = enhanced_f1_sum/count
        opt_avg = opt_f1_sum/count
        print(f"   • Enhanced RAG: {enhanced_avg:.3f}")
        print(f"   • Optimized: {opt_avg:.3f}")

        overall_improvement = ((enhanced_avg - opt_avg) / opt_avg * 100) if opt_avg > 0 else 0
        if overall_improvement > 0:
            print(f"\n✅ Enhanced RAG shows {overall_improvement:.1f}% better average performance!")
        else:
            print(f"\n⚠️  Enhanced RAG shows {-overall_improvement:.1f}% worse average performance")

    # Save results
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    with open(output_dir / "enhanced_rag_test_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n💾 Results saved to outputs/enhanced_rag_test_results.json")

    return results


def create_sachs_network():
    """Create Sachs protein signaling network"""
    edges = [
        ("PKC", "Raf"), ("PKC", "Mek"), ("PKC", "PKA"),
        ("PKC", "Akt"), ("PKC", "P38"), ("PKC", "Jnk"),
        ("PKA", "Raf"), ("PKA", "Mek"), ("PKA", "Erk"),
        ("PKA", "Akt"), ("PKA", "P38"), ("PKA", "Jnk"),
        ("Raf", "Mek"), ("Mek", "Erk"), ("Erk", "Akt"),
        ("Plcg", "PIP3"), ("Plcg", "PIP2"),
        ("PIP3", "Akt"), ("PIP2", "PKC")
    ]
    G = nx.DiGraph()
    G.add_edges_from(edges)
    return G


def create_insurance_network():
    """Create insurance risk assessment network"""
    edges = [
        ("Age", "GoodStudent"), ("Age", "SocioEcon"),
        ("SocioEcon", "GoodStudent"), ("SocioEcon", "RiskAversion"),
        ("RiskAversion", "SeniorTrain"), ("RiskAversion", "HomeBase"),
        ("SeniorTrain", "MakeModel"), ("HomeBase", "AntiTheft"),
        ("AntiTheft", "MakeModel"), ("MakeModel", "VehicleYear"),
        ("VehicleYear", "CarValue"), ("CarValue", "Theft"),
        ("HomeBase", "Theft"), ("AntiTheft", "Theft")
    ]
    G = nx.DiGraph()
    G.add_edges_from(edges)
    return G


def create_weather_network():
    """Create weather prediction network"""
    edges = [
        ("Pressure", "Weather"),
        ("Temperature", "Weather"),
        ("Humidity", "Weather"),
        ("Wind", "Weather"),
        ("Weather", "Rain")
    ]
    G = nx.DiGraph()
    G.add_edges_from(edges)
    return G


if __name__ == "__main__":
    results = test_enhanced_rag()