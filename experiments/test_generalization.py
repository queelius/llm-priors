#!/usr/bin/env python3
"""
Test generalization of optimized prompts across different problem domains
"""

import json
import time
import numpy as np
import pandas as pd
import networkx as nx
from pathlib import Path
from typing import List, Tuple, Dict

from llm_bayes.structure_generator import StructureGenerator
from llm_bayes.optimized_structure_generator import OptimizedStructureGenerator
from llm_bayes.benchmarks import evaluate_structure_learning, load_asia_network, load_alarm_network
from pgmpy.models import DiscreteBayesianNetwork as BayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.sampling import BayesianModelSampling
from pgmpy.estimators import HillClimbSearch
import warnings
warnings.filterwarnings('ignore')


def create_sachs_network() -> Tuple[List[Tuple[str, str]], pd.DataFrame, str]:
    """
    Create Sachs protein signaling network
    11 nodes, 17 edges - biological signaling pathways
    """
    edges = [
        ('PKC', 'PKA'),
        ('PKC', 'P38'),
        ('PKC', 'JNK'),
        ('PKC', 'RAF'),
        ('PKC', 'MEK'),
        ('PKA', 'P38'),
        ('PKA', 'JNK'),
        ('PKA', 'RAF'),
        ('PKA', 'MEK'),
        ('PKA', 'ERK'),
        ('PKA', 'AKT'),
        ('RAF', 'MEK'),
        ('MEK', 'ERK'),
        ('ERK', 'AKT'),
        ('P38', 'AKT'),
        ('JNK', 'AKT'),
        ('PLC', 'PKC'),
    ]

    description = """
    Protein signaling network in human immune cells.
    Variables represent protein kinases and their phosphorylation states.
    PLC activates PKC. PKC and PKA are upstream regulators that affect multiple pathways.
    RAF-MEK-ERK forms a cascade. Multiple pathways converge on AKT.
    P38 and JNK are stress response pathways activated by PKC and PKA.
    """

    # Generate synthetic data with dependencies
    np.random.seed(42)
    n_samples = 1000
    data = pd.DataFrame()

    # Root nodes
    data['PLC'] = np.random.choice([0, 1], n_samples, p=[0.7, 0.3])

    # Cascade effects
    data['PKC'] = np.where(data['PLC'] == 1,
                           np.random.choice([0, 1], n_samples, p=[0.2, 0.8]),
                           np.random.choice([0, 1], n_samples, p=[0.8, 0.2]))

    data['PKA'] = np.where(data['PKC'] == 1,
                           np.random.choice([0, 1], n_samples, p=[0.3, 0.7]),
                           np.random.choice([0, 1], n_samples, p=[0.6, 0.4]))

    data['RAF'] = np.where((data['PKC'] == 1) | (data['PKA'] == 1),
                           np.random.choice([0, 1], n_samples, p=[0.2, 0.8]),
                           np.random.choice([0, 1], n_samples, p=[0.7, 0.3]))

    data['MEK'] = np.where((data['RAF'] == 1) | (data['PKC'] == 1) | (data['PKA'] == 1),
                           np.random.choice([0, 1], n_samples, p=[0.1, 0.9]),
                           np.random.choice([0, 1], n_samples, p=[0.8, 0.2]))

    data['ERK'] = np.where((data['MEK'] == 1) | (data['PKA'] == 1),
                           np.random.choice([0, 1], n_samples, p=[0.1, 0.9]),
                           np.random.choice([0, 1], n_samples, p=[0.7, 0.3]))

    data['P38'] = np.where((data['PKC'] == 1) | (data['PKA'] == 1),
                           np.random.choice([0, 1], n_samples, p=[0.2, 0.8]),
                           np.random.choice([0, 1], n_samples, p=[0.6, 0.4]))

    data['JNK'] = np.where((data['PKC'] == 1) | (data['PKA'] == 1),
                           np.random.choice([0, 1], n_samples, p=[0.2, 0.8]),
                           np.random.choice([0, 1], n_samples, p=[0.6, 0.4]))

    data['AKT'] = np.where((data['ERK'] == 1) | (data['P38'] == 1) |
                           (data['JNK'] == 1) | (data['PKA'] == 1),
                           np.random.choice([0, 1], n_samples, p=[0.1, 0.9]),
                           np.random.choice([0, 1], n_samples, p=[0.7, 0.3]))

    return edges, data, description


def create_random_network(n_nodes: int = 10, edge_prob: float = 0.2) -> Tuple[List[Tuple[str, str]], pd.DataFrame, str]:
    """
    Create a random DAG with synthetic data
    """
    # Generate random DAG
    G = nx.erdos_renyi_graph(n_nodes, edge_prob, directed=True)

    # Remove cycles to ensure DAG
    try:
        cycles = list(nx.simple_cycles(G))
        for cycle in cycles:
            # Remove one edge from each cycle
            if len(cycle) > 1:
                G.remove_edge(cycle[0], cycle[1])
    except:
        pass

    # Ensure it's a DAG
    if not nx.is_directed_acyclic_graph(G):
        G = nx.DiGraph()
        nodes = list(range(n_nodes))
        # Create a simple chain to ensure DAG
        for i in range(n_nodes - 1):
            if np.random.random() < edge_prob * 2:
                G.add_edge(nodes[i], nodes[i + 1])

    # Convert to variable names
    var_names = [f"X{i}" for i in range(n_nodes)]
    edges = [(var_names[u], var_names[v]) for u, v in G.edges()]

    description = f"""
    Synthetic network with {n_nodes} variables.
    Variables X0 to X{n_nodes-1} represent abstract quantities.
    The network has {len(edges)} causal relationships.
    This is a randomly generated structure for testing.
    """

    # Generate synthetic data
    np.random.seed(42)
    n_samples = 1000
    data = pd.DataFrame()

    # Topological order for generation
    if edges:
        G_named = nx.DiGraph(edges)
        try:
            topo_order = list(nx.topological_sort(G_named))
        except:
            topo_order = var_names
    else:
        topo_order = var_names

    # Generate data following dependencies
    for var in var_names:
        if var not in data.columns:
            parents = [p for p, c in edges if c == var]
            if not parents:
                # Root node
                data[var] = np.random.choice([0, 1], n_samples)
            else:
                # Generate based on parents
                parent_sum = sum(data[p] for p in parents if p in data.columns)
                prob_one = min(0.9, 0.3 + 0.2 * len(parents))
                data[var] = np.where(parent_sum > 0,
                                     np.random.choice([0, 1], n_samples, p=[1-prob_one, prob_one]),
                                     np.random.choice([0, 1], n_samples, p=[0.7, 0.3]))

    return edges, data, description


def create_insurance_network() -> Tuple[List[Tuple[str, str]], pd.DataFrame, str]:
    """
    Insurance risk assessment network (different from medical)
    """
    edges = [
        ('Age', 'Health'),
        ('Lifestyle', 'Health'),
        ('Health', 'MedicalCosts'),
        ('Age', 'DrivingRecord'),
        ('DrivingRecord', 'AutoClaims'),
        ('Location', 'PropertyRisk'),
        ('PropertyRisk', 'HomeClaims'),
        ('Income', 'Coverage'),
        ('Coverage', 'Premiums'),
        ('MedicalCosts', 'Premiums'),
        ('AutoClaims', 'Premiums'),
        ('HomeClaims', 'Premiums'),
    ]

    description = """
    Insurance risk and pricing network.
    Variables: Age, Lifestyle, Health status, Medical costs, Driving record,
    Auto claims, Location, Property risk, Home claims, Income, Coverage level, Premiums.
    Age and lifestyle affect health. Health drives medical costs.
    Multiple claim types influence premium calculations.
    """

    # Generate synthetic data
    np.random.seed(42)
    n_samples = 1000
    data = pd.DataFrame()

    # Root variables
    data['Age'] = np.random.choice([0, 1, 2], n_samples, p=[0.3, 0.5, 0.2])  # Young/Middle/Senior
    data['Lifestyle'] = np.random.choice([0, 1], n_samples, p=[0.6, 0.4])  # Healthy/Risky
    data['Location'] = np.random.choice([0, 1], n_samples, p=[0.7, 0.3])  # Safe/Risky
    data['Income'] = np.random.choice([0, 1, 2], n_samples, p=[0.3, 0.5, 0.2])  # Low/Med/High

    # Dependent variables
    data['Health'] = np.where((data['Age'] == 2) | (data['Lifestyle'] == 1),
                              np.random.choice([0, 1], n_samples, p=[0.3, 0.7]),
                              np.random.choice([0, 1], n_samples, p=[0.8, 0.2]))

    data['MedicalCosts'] = np.where(data['Health'] == 1,
                                    np.random.choice([0, 1, 2], n_samples, p=[0.1, 0.3, 0.6]),
                                    np.random.choice([0, 1, 2], n_samples, p=[0.7, 0.2, 0.1]))

    data['DrivingRecord'] = np.where(data['Age'] == 0,  # Young drivers
                                     np.random.choice([0, 1], n_samples, p=[0.4, 0.6]),
                                     np.random.choice([0, 1], n_samples, p=[0.8, 0.2]))

    data['AutoClaims'] = np.where(data['DrivingRecord'] == 1,
                                  np.random.choice([0, 1], n_samples, p=[0.3, 0.7]),
                                  np.random.choice([0, 1], n_samples, p=[0.9, 0.1]))

    data['PropertyRisk'] = np.where(data['Location'] == 1,
                                    np.random.choice([0, 1], n_samples, p=[0.2, 0.8]),
                                    np.random.choice([0, 1], n_samples, p=[0.8, 0.2]))

    data['HomeClaims'] = np.where(data['PropertyRisk'] == 1,
                                  np.random.choice([0, 1], n_samples, p=[0.4, 0.6]),
                                  np.random.choice([0, 1], n_samples, p=[0.9, 0.1]))

    data['Coverage'] = np.where(data['Income'] >= 1,
                                np.random.choice([0, 1, 2], n_samples, p=[0.2, 0.5, 0.3]),
                                np.random.choice([0, 1, 2], n_samples, p=[0.6, 0.3, 0.1]))

    data['Premiums'] = np.where((data['MedicalCosts'] >= 1) | (data['AutoClaims'] == 1) |
                                (data['HomeClaims'] == 1) | (data['Coverage'] == 2),
                                np.random.choice([0, 1, 2], n_samples, p=[0.1, 0.3, 0.6]),
                                np.random.choice([0, 1, 2], n_samples, p=[0.6, 0.3, 0.1]))

    return edges, data, description


def test_on_network(name: str, true_edges: List[Tuple[str, str]],
                   data: pd.DataFrame, description: str) -> Dict:
    """Test both original and optimized generators on a network"""

    print(f"\n{'='*70}")
    print(f"TESTING ON: {name}")
    print(f"{'='*70}")
    print(f"True structure: {len(true_edges)} edges, {len(data.columns)} nodes")

    results = {}

    # Test original generator
    print("\n1. Original Structure Generator:")
    orig_sg = StructureGenerator()

    # From description
    start = time.time()
    orig_desc_edges = orig_sg.generate_from_description(list(data.columns), description)
    orig_desc_time = time.time() - start
    orig_desc_eval = evaluate_structure_learning(true_edges, orig_desc_edges)

    print(f"   From description: SHD={orig_desc_eval['shd']}, F1={orig_desc_eval['f1']:.3f}")

    # From data (hybrid)
    start = time.time()
    orig_hybrid_edges = orig_sg.generate_from_data(data, method="hybrid")
    orig_hybrid_time = time.time() - start
    orig_hybrid_eval = evaluate_structure_learning(true_edges, orig_hybrid_edges)

    print(f"   Hybrid:          SHD={orig_hybrid_eval['shd']}, F1={orig_hybrid_eval['f1']:.3f}")

    # Test optimized generator
    print("\n2. Optimized Structure Generator:")
    opt_sg = OptimizedStructureGenerator()

    # From description
    start = time.time()
    opt_desc_edges = opt_sg.generate_from_description(list(data.columns), description)
    opt_desc_time = time.time() - start
    opt_desc_eval = evaluate_structure_learning(true_edges, opt_desc_edges)

    print(f"   From description: SHD={opt_desc_eval['shd']}, F1={opt_desc_eval['f1']:.3f}")

    # From data (hybrid)
    start = time.time()
    opt_hybrid_edges = opt_sg.generate_from_data(data, method="hybrid")
    opt_hybrid_time = time.time() - start
    opt_hybrid_eval = evaluate_structure_learning(true_edges, opt_hybrid_edges)

    print(f"   Hybrid:          SHD={opt_hybrid_eval['shd']}, F1={opt_hybrid_eval['f1']:.3f}")

    # Test Hill Climbing baseline
    print("\n3. Hill Climbing Baseline:")
    start = time.time()
    try:
        hc = HillClimbSearch(data)
        hc_model = hc.estimate()
        hc_edges = list(hc_model.edges())
        hc_time = time.time() - start
        hc_eval = evaluate_structure_learning(true_edges, hc_edges)
        print(f"   SHD={hc_eval['shd']}, F1={hc_eval['f1']:.3f}")
    except Exception as e:
        print(f"   Failed: {e}")
        hc_eval = {'shd': 999, 'f1': 0}
        hc_time = 0

    results = {
        'network': name,
        'n_nodes': len(data.columns),
        'n_edges': len(true_edges),
        'original_desc': {'shd': orig_desc_eval['shd'], 'f1': orig_desc_eval['f1'], 'time': orig_desc_time},
        'original_hybrid': {'shd': orig_hybrid_eval['shd'], 'f1': orig_hybrid_eval['f1'], 'time': orig_hybrid_time},
        'optimized_desc': {'shd': opt_desc_eval['shd'], 'f1': opt_desc_eval['f1'], 'time': opt_desc_time},
        'optimized_hybrid': {'shd': opt_hybrid_eval['shd'], 'f1': opt_hybrid_eval['f1'], 'time': opt_hybrid_time},
        'hill_climbing': {'shd': hc_eval['shd'], 'f1': hc_eval['f1'], 'time': hc_time}
    }

    return results


def main():
    print("="*70)
    print("GENERALIZATION TEST: OUT-OF-DISTRIBUTION PERFORMANCE")
    print("="*70)

    all_results = []

    # 1. Test on Asia (in-distribution baseline)
    print("\n[BASELINE - Training Domain]")
    true_model, data = load_asia_network()
    asia_desc = """
    Medical diagnosis network for lung diseases.
    Variables: recent Asia visit, smoking, tuberculosis, lung cancer,
    bronchitis, either TB or cancer, X-ray results, dyspnea.
    Asia increases TB risk, smoking causes cancer and bronchitis,
    both TB and cancer cause abnormal X-ray and dyspnea, bronchitis causes dyspnea.
    """
    results = test_on_network("Asia (Medical)", list(true_model.edges()), data, asia_desc)
    all_results.append(results)

    # 2. Test on ALARM (medical but different)
    print("\n[OUT-OF-DISTRIBUTION - Different Medical Domain]")
    alarm_edges, alarm_data = load_alarm_network()
    alarm_desc = """
    ICU patient monitoring network.
    Variables include: hypovolemia, left ventricular failure, stroke volume,
    heart rate, cardiac output, blood pressure, CVP, PCWP, pulmonary pressure,
    shunt, oxygen saturation, ventilation settings.
    Hypovolemia and LV failure affect stroke volume and cardiac measures.
    Cardiac output depends on stroke volume and heart rate.
    Blood pressure depends on cardiac output and peripheral resistance.
    """
    results = test_on_network("ALARM (ICU)", alarm_edges, alarm_data, alarm_desc)
    all_results.append(results)

    # 3. Test on Sachs (completely different - biology)
    print("\n[OUT-OF-DISTRIBUTION - Biology Domain]")
    sachs_edges, sachs_data, sachs_desc = create_sachs_network()
    results = test_on_network("Sachs (Proteins)", sachs_edges, sachs_data, sachs_desc)
    all_results.append(results)

    # 4. Test on Insurance (completely different - finance)
    print("\n[OUT-OF-DISTRIBUTION - Insurance Domain]")
    insurance_edges, insurance_data, insurance_desc = create_insurance_network()
    results = test_on_network("Insurance", insurance_edges, insurance_data, insurance_desc)
    all_results.append(results)

    # 5. Test on random networks
    print("\n[OUT-OF-DISTRIBUTION - Random Structure]")
    random_edges, random_data, random_desc = create_random_network(n_nodes=8, edge_prob=0.25)
    results = test_on_network("Random-8", random_edges, random_data, random_desc)
    all_results.append(results)

    # 6. Larger random network
    print("\n[OUT-OF-DISTRIBUTION - Larger Random]")
    random_edges, random_data, random_desc = create_random_network(n_nodes=15, edge_prob=0.15)
    results = test_on_network("Random-15", random_edges, random_data, random_desc)
    all_results.append(results)

    # Summary statistics
    print("\n" + "="*70)
    print("SUMMARY: GENERALIZATION PERFORMANCE")
    print("="*70)

    print("\nMethod Performance Across All Networks:")
    print("-" * 70)
    print(f"{'Method':<25} {'Avg SHD':<12} {'Avg F1':<12} {'Std F1':<12}")
    print("-" * 70)

    methods = ['original_desc', 'original_hybrid', 'optimized_desc', 'optimized_hybrid', 'hill_climbing']
    for method in methods:
        shds = [r[method]['shd'] for r in all_results]
        f1s = [r[method]['f1'] for r in all_results]
        avg_shd = np.mean(shds)
        avg_f1 = np.mean(f1s)
        std_f1 = np.std(f1s)
        print(f"{method:<25} {avg_shd:<12.1f} {avg_f1:<12.3f} {std_f1:<12.3f}")

    print("\n" + "="*70)
    print("DETAILED RESULTS BY NETWORK")
    print("="*70)

    print(f"\n{'Network':<20} {'Method':<20} {'SHD':<8} {'F1':<8}")
    print("-" * 56)

    for result in all_results:
        print(f"{result['network']:<20} {'Original Desc':<20} {result['original_desc']['shd']:<8} {result['original_desc']['f1']:<8.3f}")
        print(f"{'':20} {'Optimized Desc':<20} {result['optimized_desc']['shd']:<8} {result['optimized_desc']['f1']:<8.3f}")
        print(f"{'':20} {'Hill Climbing':<20} {result['hill_climbing']['shd']:<8} {result['hill_climbing']['f1']:<8.3f}")
        print()

    # Check for overfitting
    print("\n" + "="*70)
    print("OVERFITTING ANALYSIS")
    print("="*70)

    asia_f1_opt = all_results[0]['optimized_desc']['f1']
    other_f1s_opt = [r['optimized_desc']['f1'] for r in all_results[1:]]

    print(f"\nOptimized Description-Based Performance:")
    print(f"  Asia (training):     F1 = {asia_f1_opt:.3f}")
    print(f"  Others (mean):       F1 = {np.mean(other_f1s_opt):.3f}")
    print(f"  Performance drop:    {(asia_f1_opt - np.mean(other_f1s_opt)):.3f}")

    if asia_f1_opt - np.mean(other_f1s_opt) > 0.3:
        print("\n⚠️  WARNING: Significant overfitting detected!")
        print("  The optimized prompts perform much better on Asia than other domains.")
    elif asia_f1_opt - np.mean(other_f1s_opt) > 0.15:
        print("\n⚠️  MODERATE overfitting detected.")
        print("  The prompts show some specialization to the Asia network.")
    else:
        print("\n✓ Good generalization!")
        print("  The optimized prompts perform consistently across domains.")

    # Save results
    Path('outputs').mkdir(exist_ok=True)
    with open('outputs/generalization_results.json', 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\n✓ Results saved to outputs/generalization_results.json")


if __name__ == "__main__":
    main()