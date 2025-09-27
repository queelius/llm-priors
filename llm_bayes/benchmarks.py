"""
Standard Bayesian Network benchmarks for evaluation
"""

import pandas as pd
import numpy as np
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from typing import Tuple, List


def load_asia_network() -> Tuple[DiscreteBayesianNetwork, pd.DataFrame]:
    """
    Load the Asia network (Lauritzen & Spiegelhalter, 1988)
    Small network for diagnosis of lung diseases

    Variables:
    - Asia: Recent visit to Asia
    - Smoking: Smoker
    - Tuberculosis: Has tuberculosis
    - Lung Cancer: Has lung cancer
    - Bronchitis: Has bronchitis
    - Either: Tuberculosis or cancer
    - XRay: Positive X-ray
    - Dyspnea: Shortness of breath
    """

    # Define structure
    edges = [
        ('asia', 'tub'),
        ('smoke', 'lung'),
        ('smoke', 'bronc'),
        ('tub', 'either'),
        ('lung', 'either'),
        ('either', 'xray'),
        ('either', 'dysp'),
        ('bronc', 'dysp')
    ]

    model = DiscreteBayesianNetwork(edges)

    # Define CPDs (conditional probability distributions)
    cpd_asia = TabularCPD('asia', 2, [[0.99], [0.01]])

    cpd_smoke = TabularCPD('smoke', 2, [[0.5], [0.5]])

    cpd_tub = TabularCPD('tub', 2,
                         [[0.99, 0.95],
                          [0.01, 0.05]],
                         evidence=['asia'],
                         evidence_card=[2])

    cpd_lung = TabularCPD('lung', 2,
                          [[0.99, 0.90],
                           [0.01, 0.10]],
                          evidence=['smoke'],
                          evidence_card=[2])

    cpd_bronc = TabularCPD('bronc', 2,
                           [[0.70, 0.40],
                            [0.30, 0.60]],
                           evidence=['smoke'],
                           evidence_card=[2])

    cpd_either = TabularCPD('either', 2,
                            [[1.0, 0.0, 0.0, 0.0],
                             [0.0, 1.0, 1.0, 1.0]],
                            evidence=['tub', 'lung'],
                            evidence_card=[2, 2])

    cpd_xray = TabularCPD('xray', 2,
                          [[0.95, 0.02],
                           [0.05, 0.98]],
                          evidence=['either'],
                          evidence_card=[2])

    cpd_dysp = TabularCPD('dysp', 2,
                          [[0.90, 0.20, 0.30, 0.10],
                           [0.10, 0.80, 0.70, 0.90]],
                          evidence=['either', 'bronc'],
                          evidence_card=[2, 2])

    # Add CPDs to model
    model.add_cpds(cpd_asia, cpd_smoke, cpd_tub, cpd_lung,
                   cpd_bronc, cpd_either, cpd_xray, cpd_dysp)

    # Generate sample data
    np.random.seed(42)
    from pgmpy.sampling import BayesianModelSampling
    sampler = BayesianModelSampling(model)
    data = sampler.forward_sample(size=1000)

    return model, data


def load_alarm_network() -> Tuple[List[Tuple[str, str]], pd.DataFrame]:
    """
    Load simplified ALARM network for ICU monitoring
    Returns edges and synthetic data

    This is a simplified version with fewer variables for demonstration
    """

    # Simplified ALARM structure
    edges = [
        # Patient condition
        ('Hypovolemia', 'StrokeVolume'),
        ('LVFailure', 'StrokeVolume'),
        ('StrokeVolume', 'CVP'),
        ('StrokeVolume', 'PCWP'),

        # Measurements
        ('LVFailure', 'PCWP'),
        ('Hypovolemia', 'PCWP'),
        ('PCWP', 'PAP'),
        ('PAP', 'Shunt'),

        # Cardiac output
        ('StrokeVolume', 'CO'),
        ('HR', 'CO'),
        ('CO', 'BP'),
        ('TPR', 'BP'),

        # Ventilation
        ('Shunt', 'SaO2'),
        ('PVSat', 'SaO2'),
        ('FiO2', 'PVSat'),

        # Error states
        ('Kinked', 'Press'),
        ('Intubation', 'Press'),
        ('Intubation', 'MinVol'),
        ('Disconnect', 'MinVol'),
        ('VentLung', 'MinVol'),
    ]

    # Generate synthetic data
    np.random.seed(42)
    n_samples = 1000

    # Create synthetic data with dependencies
    data = pd.DataFrame()

    # Root causes
    data['Hypovolemia'] = np.random.choice([0, 1], n_samples, p=[0.8, 0.2])
    data['LVFailure'] = np.random.choice([0, 1], n_samples, p=[0.95, 0.05])
    data['HR'] = np.random.choice([0, 1, 2], n_samples, p=[0.1, 0.8, 0.1])  # Low/Normal/High
    data['TPR'] = np.random.choice([0, 1, 2], n_samples, p=[0.3, 0.6, 0.1])
    data['FiO2'] = np.random.choice([0, 1], n_samples, p=[0.95, 0.05])
    data['Kinked'] = np.random.choice([0, 1], n_samples, p=[0.96, 0.04])
    data['Intubation'] = np.random.choice([0, 1, 2], n_samples, p=[0.92, 0.04, 0.04])
    data['Disconnect'] = np.random.choice([0, 1], n_samples, p=[0.9, 0.1])
    data['VentLung'] = np.random.choice([0, 1, 2, 3], n_samples, p=[0.03, 0.92, 0.03, 0.02])

    # Intermediate variables (simplified probabilistic relationships)
    data['StrokeVolume'] = np.where(
        (data['Hypovolemia'] == 1) | (data['LVFailure'] == 1),
        np.random.choice([0, 1, 2], n_samples, p=[0.5, 0.4, 0.1]),
        np.random.choice([0, 1, 2], n_samples, p=[0.05, 0.35, 0.6])
    )

    data['CVP'] = np.where(
        data['StrokeVolume'] == 0,
        np.random.choice([0, 1, 2], n_samples, p=[0.7, 0.25, 0.05]),
        np.random.choice([0, 1, 2], n_samples, p=[0.1, 0.6, 0.3])
    )

    data['PCWP'] = np.where(
        data['LVFailure'] == 1,
        np.random.choice([0, 1, 2], n_samples, p=[0.01, 0.04, 0.95]),
        np.random.choice([0, 1, 2], n_samples, p=[0.04, 0.95, 0.01])
    )

    data['PAP'] = np.where(
        data['PCWP'] == 2,
        np.random.choice([0, 1, 2], n_samples, p=[0.01, 0.19, 0.8]),
        np.random.choice([0, 1, 2], n_samples, p=[0.05, 0.9, 0.05])
    )

    data['Shunt'] = np.where(
        data['PAP'] == 2,
        np.random.choice([0, 1], n_samples, p=[0.3, 0.7]),
        np.random.choice([0, 1], n_samples, p=[0.95, 0.05])
    )

    data['CO'] = np.where(
        (data['StrokeVolume'] == 0) | (data['HR'] == 0),
        np.random.choice([0, 1, 2], n_samples, p=[0.65, 0.3, 0.05]),
        np.random.choice([0, 1, 2], n_samples, p=[0.02, 0.33, 0.65])
    )

    data['BP'] = np.where(
        (data['CO'] == 0) | (data['TPR'] == 2),
        np.random.choice([0, 1, 2], n_samples, p=[0.6, 0.35, 0.05]),
        np.random.choice([0, 1, 2], n_samples, p=[0.02, 0.4, 0.58])
    )

    data['PVSat'] = np.where(
        data['FiO2'] == 0,
        np.random.choice([0, 1, 2], n_samples, p=[0.02, 0.02, 0.96]),
        np.random.choice([0, 1, 2], n_samples, p=[0.02, 0.98, 0.0])
    )

    data['SaO2'] = np.where(
        (data['Shunt'] == 1) | (data['PVSat'] == 0),
        np.random.choice([0, 1, 2], n_samples, p=[0.69, 0.3, 0.01]),
        np.random.choice([0, 1, 2], n_samples, p=[0.01, 0.3, 0.69])
    )

    data['Press'] = np.where(
        (data['Kinked'] == 1) | (data['Intubation'] != 0),
        np.random.choice([0, 1, 2, 3], n_samples, p=[0.5, 0.3, 0.15, 0.05]),
        np.random.choice([0, 1, 2, 3], n_samples, p=[0.01, 0.05, 0.05, 0.89])
    )

    data['MinVol'] = np.where(
        (data['Intubation'] != 0) | (data['Disconnect'] == 1),
        np.random.choice([0, 1, 2, 3], n_samples, p=[0.6, 0.3, 0.08, 0.02]),
        np.random.choice([0, 1, 2, 3], n_samples, p=[0.01, 0.02, 0.08, 0.89])
    )

    return edges, data


def evaluate_structure_learning(true_edges: List[Tuple[str, str]],
                               learned_edges: List[Tuple[str, str]]) -> dict:
    """
    Evaluate structure learning performance

    Metrics:
    - Structural Hamming Distance (SHD)
    - Precision, Recall, F1 for edge recovery
    """

    true_set = set(true_edges)
    learned_set = set(learned_edges)

    # True positives: correctly identified edges
    tp = len(true_set.intersection(learned_set))

    # False positives: incorrectly added edges
    fp = len(learned_set - true_set)

    # False negatives: missed edges
    fn = len(true_set - learned_set)

    # Reversed edges (count as 2 errors in SHD)
    reversed_edges = 0
    for edge in learned_set:
        if edge not in true_set and (edge[1], edge[0]) in true_set:
            reversed_edges += 1

    # Structural Hamming Distance
    shd = fp + fn + reversed_edges

    # Precision, Recall, F1
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    return {
        'shd': shd,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'true_edges': len(true_set),
        'learned_edges': len(learned_set),
        'correct_edges': tp,
        'extra_edges': fp,
        'missing_edges': fn,
        'reversed_edges': reversed_edges
    }