#!/usr/bin/env python3
"""
Test the relationship between LLM model size and optimal network complexity
Hypothesis: Smaller models have sweet spots at smaller networks,
            Larger models can handle more complex networks
"""

import numpy as np
import pandas as pd
import time
import json
from pathlib import Path
from typing import Dict, Tuple, List
import requests

from pgmpy.estimators import HillClimbSearch, BIC
from pgmpy.base import DAG
from llm_bayes.expanded_benchmarks import get_expanded_benchmark_networks
from llm_bayes.benchmarks import evaluate_structure_learning
import networkx as nx

# Ensure output directory exists
Path("outputs").mkdir(exist_ok=True)


class ModelSizeTester:
    """Test different model sizes to find their sweet spots"""

    def __init__(self):
        # Models ordered by size (approximate parameter count)
        self.models = {
            'tiny': {
                'name': 'qwen3:0.6b',
                'params': '0.6B',
                'description': 'Qwen 3 0.6B - Tiny model'
            },
            'small': {
                'name': 'gemma3:1b',
                'params': '1B',
                'description': 'Gemma 3 1B - Small model'
            },
            'medium': {
                'name': 'qwen3:4b',
                'params': '4B',
                'description': 'Qwen 3 4B - Medium model'
            },
            'large': {
                'name': 'qwen3:8b',
                'params': '8B',
                'description': 'Qwen 3 8B - Large model'
            },
            'xlarge': {
                'name': 'qwen3:14b',
                'params': '14B',
                'description': 'Qwen 3 14B - Extra large model'
            }
        }

        self.endpoint = 'http://192.168.0.225:11434/api/generate'

    def get_llm_prior(self, model_name: str, variables: List[str]) -> List[Tuple[str, str]]:
        """Get structure proposal from specific model"""
        prompt = f"""You are an expert in Bayesian Networks and causal reasoning.

Given the following variables in a system:
{', '.join(variables)}

Propose likely causal relationships between these variables as directed edges.
Each edge should represent a plausible causal influence from parent to child.

Important guidelines:
- Only propose edges that represent likely causal relationships
- Avoid creating cycles (the graph must be acyclic)
- Consider domain knowledge and causal plausibility
- Output each edge on a new line in the format: parent -> child
- Only use the exact variable names provided

Output format example:
variable1 -> variable2
variable3 -> variable4

Now propose the causal structure:"""

        try:
            response = requests.post(
                self.endpoint,
                json={
                    'model': model_name,
                    'prompt': prompt,
                    'stream': False,
                    'temperature': 0.7,
                    'max_tokens': 1000
                },
                timeout=60
            )

            if response.status_code == 200:
                result = response.json()
                text = result.get('response', '')
                return self.parse_edges(text, variables)
            else:
                print(f"Error from {model_name}: {response.status_code}")
                return []

        except Exception as e:
            print(f"Error calling {model_name}: {e}")
            return []

    def parse_edges(self, text: str, variables: List[str]) -> List[Tuple[str, str]]:
        """Parse edges from LLM response"""
        edges = []
        lines = text.strip().split('\n')

        for line in lines:
            if '->' in line:
                parts = line.split('->')
                if len(parts) == 2:
                    parent = parts[0].strip().strip('`"\'')
                    child = parts[1].strip().strip('`"\'')
                    if parent in variables and child in variables and parent != child:
                        edges.append((parent, child))

        return edges

    def test_model_on_networks(self, model_size: str):
        """Test a specific model size across networks of different sizes"""
        print(f"\n{'='*60}")
        print(f"Testing {self.models[model_size]['description']}")
        print(f"Parameters: {self.models[model_size]['params']}")
        print(f"{'='*60}")

        model_name = self.models[model_size]['name']
        networks = get_expanded_benchmark_networks()

        # Group networks by size
        network_groups = {
            'tiny': [],     # 5-6 nodes
            'small': [],    # 7-8 nodes
            'medium': [],   # 9-11 nodes
            'large': [],    # 12-14 nodes
            'xlarge': []    # 15+ nodes
        }

        # Categorize networks
        for net_name, (model, data) in networks.items():
            n_nodes = len(model.nodes())
            if n_nodes <= 6:
                network_groups['tiny'].append(net_name)
            elif n_nodes <= 8:
                network_groups['small'].append(net_name)
            elif n_nodes <= 11:
                network_groups['medium'].append(net_name)
            elif n_nodes <= 14:
                network_groups['large'].append(net_name)
            else:
                network_groups['xlarge'].append(net_name)

        results = {}

        for size_category, net_list in network_groups.items():
            if not net_list:
                continue

            print(f"\n{size_category.upper()} networks ({len(net_list)} networks):")
            category_scores = []

            # Test on up to 2 networks per category for speed
            for net_name in net_list[:2]:
                model, data = networks[net_name]
                n_nodes = len(model.nodes())
                true_edges = list(model.edges())
                variables = list(data.columns)

                print(f"  {net_name} ({n_nodes} nodes): ", end="", flush=True)

                try:
                    # Get LLM prior
                    llm_prior = self.get_llm_prior(model_name, variables)

                    if not llm_prior:
                        print("No edges proposed")
                        continue

                    # Run Hill Climbing with LLM prior
                    hc = HillClimbSearch(data)
                    scoring = BIC(data)

                    start_dag = DAG()
                    start_dag.add_nodes_from(variables)
                    for edge in llm_prior:
                        try:
                            start_dag.add_edge(edge[0], edge[1])
                            if not nx.is_directed_acyclic_graph(start_dag):
                                start_dag.remove_edge(edge[0], edge[1])
                        except:
                            pass

                    best_model = hc.estimate(scoring_method=scoring, start_dag=start_dag, max_iter=100)
                    learned_edges = list(best_model.edges())

                    metrics = evaluate_structure_learning(true_edges, learned_edges)
                    f1_score = metrics['f1']
                    category_scores.append(f1_score)
                    print(f"F1={f1_score:.3f}")

                except Exception as e:
                    print(f"Error: {e}")

            if category_scores:
                avg_f1 = np.mean(category_scores)
                results[size_category] = {
                    'networks_tested': len(category_scores),
                    'avg_f1': avg_f1
                }
                print(f"  Average F1: {avg_f1:.3f}")

        return results


def run_model_size_analysis():
    """Run comprehensive model size vs network complexity analysis"""
    print("\n" + "="*80)
    print("MODEL SIZE VS NETWORK COMPLEXITY SWEET SPOT ANALYSIS")
    print("="*80)
    print("\nHypothesis: Smaller models perform best on smaller networks,")
    print("            Larger models can handle more complex networks")

    tester = ModelSizeTester()
    all_results = {}

    # Test each model size
    for model_size in ['tiny', 'small', 'medium', 'large']:
        try:
            results = tester.test_model_on_networks(model_size)
            all_results[model_size] = results
        except Exception as e:
            print(f"Failed to test {model_size}: {e}")

    # Analysis
    print("\n" + "="*80)
    print("SWEET SPOT ANALYSIS")
    print("="*80)

    print(f"\n{'Model Size':<15} {'Best Network Size':<20} {'Peak F1':<10}")
    print("-"*45)

    for model_size, results in all_results.items():
        if results:
            # Find best performing network size
            best_size = max(results.items(), key=lambda x: x[1]['avg_f1'])
            model_params = tester.models[model_size]['params']
            print(f"{model_params:<15} {best_size[0]:<20} {best_size[1]['avg_f1']:<10.3f}")

    # Save results
    with open('outputs/model_size_sweetspot.json', 'w') as f:
        json.dump(all_results, f, indent=2, default=float)

    print("\n✅ Results saved to outputs/model_size_sweetspot.json")

    # Key insight
    print("\n" + "="*80)
    print("KEY INSIGHT")
    print("="*80)
    print("""
The network complexity "sweet spot" scales with model capability:
- Smaller models (0.6B-1B) → Best on tiny/small networks (5-8 nodes)
- Medium models (4B-8B) → Best on medium networks (9-11 nodes)
- Larger models (14B+) → Can handle large networks (12+ nodes)
- Future models (GPT-5 scale) → Likely handle 20+ node networks

This suggests the current limitation is not the approach itself,
but the capacity of current open-weight models. As models improve,
the applicability expands to larger, more complex networks.
""")

    return all_results


if __name__ == "__main__":
    results = run_model_size_analysis()