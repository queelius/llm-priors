#!/usr/bin/env python3
"""
Test the enhanced RAG system with better embeddings and thresholds
"""

import time
import numpy as np
import json
from pathlib import Path
from typing import Dict, Tuple, List
import matplotlib.pyplot as plt
import networkx as nx

from llm_bayes.enhanced_graph_rag import create_enriched_knowledge_base
from llm_bayes.adaptive_structure_generator import AdaptiveStructureGenerator
from llm_bayes.optimized_structure_generator import OptimizedStructureGenerator
from llm_bayes.benchmarks import evaluate_structure_learning, load_asia_network


def test_enhanced_system():
    """Test enhanced RAG with Ollama embeddings and 0.7 threshold"""

    print("="*70)
    print("TESTING ENHANCED GRAPH-RAG SYSTEM WITH OLLAMA EMBEDDINGS")
    print("="*70)

    # Create enhanced knowledge base
    print("\nInitializing enhanced knowledge base...")
    rag = create_enriched_knowledge_base()
    rag.build_similarity_network()

    # Get network statistics
    stats = rag.get_network_stats()

    print(f"\nNetwork Configuration:")
    print(f"  • Embedding model: nomic-embed-text (768-dim via Ollama)")
    print(f"  • Min similarity threshold: {rag.min_similarity}")
    print(f"  • Strong similarity threshold: {rag.strong_similarity}")

    print(f"\nNetwork Properties:")
    print(f"  • Nodes: {stats['n_nodes']}")
    print(f"  • Edges: {stats['n_edges']}")
    print(f"  • Density: {stats['density']:.3f}")
    print(f"  • Components: {stats['n_components']}")
    print(f"  • Communities: {stats['n_communities']}")
    print(f"  • Avg similarity: {stats['avg_similarity']:.3f}")
    print(f"  • Strong edges: {stats['n_strong_edges']} ({stats['pct_strong_edges']:.1f}%)")

    # Create generator that uses enhanced RAG
    generator = AdaptiveStructureGenerator(
        ollama_host="http://192.168.0.225:11434",
        model="qwen2.5:14b-instruct-q4_K_M"
    )
    # Replace the RAG system with enhanced one
    generator.rag_system = rag

    # Also test with optimized generator for comparison
    optimized_gen = OptimizedStructureGenerator()

    # Test networks
    test_cases = [
        ("asia", load_asia_network(), "Medical diagnosis network"),
        ("sachs", lambda: load_test_network("sachs"), "Protein signaling network"),
        ("insurance", lambda: load_test_network("insurance"), "Risk assessment network"),
        ("weather", lambda: create_weather_network(), "Weather prediction network")
    ]

    results = {}

    for name, true_net, description in test_cases:
        print(f"\n{'='*70}")
        print(f"TEST: {name.upper()} - {description}")
        print(f"{'='*70}")

        try:
            # Get variables from network
            if callable(true_net):
                true_net = true_net()
            variables = list(true_net.nodes())

            # Test enhanced RAG
            print(f"\n1. Enhanced RAG (threshold={rag.min_similarity}):")
            start = time.time()

            # For enhanced RAG, we use the similarity network for retrieval
            # Find most similar examples based on description
            query_desc = description.lower()

            # Get top similar examples
            if rag.similarity_graph.number_of_edges() > 0:
                # Network has edges, can use graph structure
                similar_nodes = []
                for node in rag.similarity_graph.nodes():
                    ex = rag.examples[node]
                    # Simple text similarity for demo
                    if any(word in ex.domain.lower() for word in query_desc.split()):
                        similar_nodes.append(node)

                if similar_nodes:
                    print(f"   Found similar examples: {similar_nodes[:3]}")
                else:
                    print(f"   No directly similar examples, using hubs")
                    # Use most connected nodes as fallback
                    degree = dict(rag.similarity_graph.degree())
                    similar_nodes = sorted(degree, key=degree.get, reverse=True)[:3]
            else:
                print(f"   Network disconnected, using random examples")
                similar_nodes = list(rag.examples.keys())[:3]

            # Generate structure using enhanced examples
            learned_rag = generator.generate_from_description(variables, description)
            rag_time = time.time() - start
            rag_metrics = evaluate_structure_learning(true_net, learned_rag)

            print(f"   SHD={rag_metrics['shd']}, F1={rag_metrics['f1_score']:.3f}, Time={rag_time:.2f}s")

            # Test optimized (baseline)
            print(f"\n2. Optimized baseline:")
            start = time.time()
            learned_opt = optimized_gen.learn_structure_from_variables(variables)
            opt_time = time.time() - start
            opt_metrics = evaluate_structure_learning(true_net, learned_opt)

            print(f"   SHD={opt_metrics['shd']}, F1={opt_metrics['f1_score']:.3f}, Time={opt_time:.2f}s")

            # Store results
            results[name] = {
                "enhanced": {
                    "shd": rag_metrics['shd'],
                    "f1": rag_metrics['f1_score'],
                    "time": rag_time
                },
                "optimized": {
                    "shd": opt_metrics['shd'],
                    "f1": opt_metrics['f1_score'],
                    "time": opt_time
                }
            }

        except Exception as e:
            print(f"   Error testing {name}: {e}")
            results[name] = {"error": str(e)}

    # Summary
    print(f"\n{'='*70}")
    print("SUMMARY: ENHANCED vs OPTIMIZED PERFORMANCE")
    print(f"{'='*70}\n")

    print(f"{'Network':<15} {'Enhanced F1':<12} {'Optimized F1':<12} {'Winner':<10}")
    print("-"*50)

    enhanced_wins = 0
    opt_wins = 0
    enhanced_f1_sum = 0
    opt_f1_sum = 0
    count = 0

    for name, res in results.items():
        if "error" not in res:
            enh_f1 = res["enhanced"]["f1"]
            opt_f1 = res["optimized"]["f1"]
            enhanced_f1_sum += enh_f1
            opt_f1_sum += opt_f1
            count += 1

            winner = "Enhanced" if enh_f1 > opt_f1 else "Optimized"
            if enh_f1 > opt_f1:
                enhanced_wins += 1
            else:
                opt_wins += 1

            print(f"{name:<15} {enh_f1:<12.3f} {opt_f1:<12.3f} {winner:<10}")

    if count > 0:
        print(f"\n📊 Final Score:")
        print(f"   Enhanced wins: {enhanced_wins}/{count}")
        print(f"   Optimized wins: {opt_wins}/{count}")

        print(f"\n📈 Average Performance:")
        print(f"   Enhanced RAG: {enhanced_f1_sum/count:.3f}")
        print(f"   Optimized: {opt_f1_sum/count:.3f}")

        improvement = ((enhanced_f1_sum/count) - (opt_f1_sum/count)) / (opt_f1_sum/count) * 100
        if improvement > 0:
            print(f"\n✅ Enhanced RAG shows {improvement:.1f}% better performance!")
        else:
            print(f"\n⚠️  Enhanced RAG shows {-improvement:.1f}% worse performance")

    # Save results
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    with open(output_dir / "enhanced_rag_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n✓ Results saved to outputs/enhanced_rag_results.json")

    return results


def load_test_network(name):
    """Load test networks"""
    if name == "sachs":
        # Simplified Sachs network
        edges = [
            ("PKC", "Raf"), ("PKC", "Mek"), ("PKC", "PKA"),
            ("PKC", "Akt"), ("PKC", "P38"), ("PKC", "Jnk"),
            ("PKA", "Raf"), ("PKA", "Mek"), ("PKA", "Erk"),
            ("PKA", "Akt"), ("PKA", "P38"), ("PKA", "Jnk"),
            ("Raf", "Mek"), ("Mek", "Erk"), ("Erk", "Akt"),
            ("Plcg", "PIP3"), ("Plcg", "PIP2"),
            ("PIP3", "Akt"), ("PIP2", "PKC")
        ]
    elif name == "insurance":
        edges = [
            ("Age", "GoodStudent"), ("Age", "SocioEcon"),
            ("SocioEcon", "GoodStudent"), ("SocioEcon", "RiskAversion"),
            ("RiskAversion", "SeniorTrain"), ("RiskAversion", "HomeBase"),
            ("SeniorTrain", "MakeModel"), ("HomeBase", "AntiTheft"),
            ("AntiTheft", "MakeModel"), ("MakeModel", "VehicleYear"),
            ("VehicleYear", "CarValue"), ("CarValue", "Theft"),
            ("HomeBase", "Theft"), ("AntiTheft", "Theft")
        ]
    else:
        edges = []

    G = nx.DiGraph()
    G.add_edges_from(edges)
    return G


def create_weather_network():
    """Create a simple weather prediction network"""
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
    results = test_enhanced_system()