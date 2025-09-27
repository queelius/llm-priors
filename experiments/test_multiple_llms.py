#!/usr/bin/env python3
"""
Test multiple LLMs as priors for Bayesian Network structure learning
Addresses reviewer concern about testing only one LLM
"""

import numpy as np
import pandas as pd
import time
import json
from pathlib import Path
from typing import Dict, Tuple, List
import networkx as nx

from pgmpy.estimators import HillClimbSearch, BIC
from pgmpy.base import DAG
from llm_bayes.benchmarks import evaluate_structure_learning
from llm_bayes.expanded_benchmarks import get_expanded_benchmark_networks

# Ensure output directory exists
Path("outputs").mkdir(exist_ok=True)


class MultiLLMTester:
    """Test different LLMs for structure proposal"""

    def __init__(self):
        self.llm_configs = {
            'qwen3-14b': {
                'endpoint': 'http://192.168.0.225:11434/api/generate',
                'model': 'qwen3:14b',
                'description': 'Qwen 3 14B'
            },
            'llama3.1-8b': {
                'endpoint': 'http://192.168.0.225:11434/api/generate',
                'model': 'llama3.1:8b',
                'description': 'Llama 3.1 8B'
            },
            'gemma3-12b': {
                'endpoint': 'http://192.168.0.225:11434/api/generate',
                'model': 'gemma3:12b',
                'description': 'Gemma 3 12B'
            },
            'phi4-mini': {
                'endpoint': 'http://192.168.0.225:11434/api/generate',
                'model': 'phi4-mini:latest',
                'description': 'Phi-4 Mini'
            },
            'qwen3-8b': {
                'endpoint': 'http://192.168.0.225:11434/api/generate',
                'model': 'qwen3:8b',
                'description': 'Qwen 3 8B'
            }
        }

    def get_llm_prior(self, llm_name: str, variables: List[str]) -> List[Tuple[str, str]]:
        """Get structure proposal from specific LLM"""
        import requests

        config = self.llm_configs[llm_name]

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
                config['endpoint'],
                json={
                    'model': config['model'],
                    'prompt': prompt,
                    'stream': False,
                    'temperature': 0.7,
                    'max_tokens': 1000
                },
                timeout=30
            )

            if response.status_code == 200:
                result = response.json()
                text = result.get('response', '')
                return self.parse_edges(text, variables)
            else:
                print(f"Error from {llm_name}: {response.status_code}")
                return []

        except Exception as e:
            print(f"Error calling {llm_name}: {e}")
            return []

    def parse_edges(self, text: str, variables: List[str]) -> List[Tuple[str, str]]:
        """Parse edges from LLM response"""
        edges = []
        lines = text.strip().split('\n')

        for line in lines:
            if '->' in line:
                parts = line.split('->')
                if len(parts) == 2:
                    parent = parts[0].strip()
                    child = parts[1].strip()
                    # Clean up any markdown or quotes
                    parent = parent.strip('`"\'')
                    child = child.strip('`"\'')
                    if parent in variables and child in variables and parent != child:
                        edges.append((parent, child))

        return edges

    def test_llm_on_network(self, llm_name: str, network_name: str, model, data: pd.DataFrame):
        """Test specific LLM on specific network"""
        true_edges = list(model.edges())
        variables = list(data.columns)

        # Get LLM prior
        start = time.time()
        llm_prior = self.get_llm_prior(llm_name, variables)
        llm_time = time.time() - start

        if not llm_prior:
            return None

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

        # Evaluate
        metrics = evaluate_structure_learning(true_edges, learned_edges)
        metrics['llm_time'] = llm_time
        metrics['n_prior_edges'] = len(llm_prior)

        return metrics


def run_multi_llm_comparison():
    """Compare multiple LLMs across networks"""
    print("\n" + "="*80)
    print("MULTI-LLM COMPARISON EXPERIMENT")
    print("="*80)

    tester = MultiLLMTester()
    networks = get_expanded_benchmark_networks()

    # Test on subset of networks for speed
    test_networks = ['asia', 'water', 'alarm', 'finance', 'education']

    all_results = {}

    # Test each LLM
    for llm_name in tester.llm_configs.keys():
        print(f"\n{'='*60}")
        print(f"Testing {llm_name.upper()}")
        print(f"{tester.llm_configs[llm_name]['description']}")
        print(f"{'='*60}")

        llm_results = {}

        for network_name in test_networks:
            if network_name not in networks:
                continue

            model, data = networks[network_name]
            print(f"\n  {network_name}: ", end="", flush=True)

            try:
                metrics = tester.test_llm_on_network(llm_name, network_name, model, data)
                if metrics:
                    llm_results[network_name] = metrics
                    print(f"F1={metrics['f1']:.3f}")
                else:
                    print("Failed")
            except Exception as e:
                print(f"Error: {e}")

        all_results[llm_name] = llm_results

    # Summary comparison
    print("\n" + "="*80)
    print("COMPARISON SUMMARY")
    print("="*80)

    print(f"\n{'LLM':<15} {'Avg F1':<10} {'Networks':<10}")
    print("-"*40)

    llm_scores = {}
    for llm_name, results in all_results.items():
        if results:
            f1_scores = [r['f1'] for r in results.values()]
            avg_f1 = np.mean(f1_scores)
            llm_scores[llm_name] = avg_f1
            print(f"{llm_name:<15} {avg_f1:<10.3f} {len(results):<10}")

    # Rank LLMs
    if llm_scores:
        print("\nRanking by average F1:")
        ranked = sorted(llm_scores.items(), key=lambda x: x[1], reverse=True)
        for i, (llm, score) in enumerate(ranked, 1):
            print(f"  {i}. {llm}: {score:.3f}")

    # Save results
    with open('outputs/multi_llm_results.json', 'w') as f:
        json.dump(all_results, f, indent=2, default=float)

    print("\n✅ Results saved to outputs/multi_llm_results.json")

    return all_results


def install_ollama_models():
    """Helper to install required Ollama models"""
    import subprocess

    models = [
        'llama3:8b-instruct-q4_K_M',
        'mixtral:8x7b-instruct-v0.1-q4_K_M',
        'phi3:mini',
        'gemma2:9b'
    ]

    print("Installing Ollama models (this may take time)...")
    for model in models:
        print(f"  Installing {model}...")
        try:
            subprocess.run(['ollama', 'pull', model], check=True)
            print(f"    ✓ {model} installed")
        except:
            print(f"    ✗ Failed to install {model}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == 'install':
        install_ollama_models()
    else:
        run_multi_llm_comparison()