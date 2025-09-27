"""
Diverse benchmark networks for testing generalization
Covers multiple domains: medical, environmental, social, financial
"""

import pandas as pd
import numpy as np
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from typing import Tuple, Dict
import networkx as nx


def load_water_network() -> Tuple[DiscreteBayesianNetwork, pd.DataFrame]:
    """
    Water quality monitoring network
    Environmental domain
    """
    edges = [
        ('rainfall', 'reservoir_level'),
        ('rainfall', 'runoff'),
        ('runoff', 'pollution'),
        ('industrial_discharge', 'pollution'),
        ('pollution', 'water_quality'),
        ('reservoir_level', 'water_pressure'),
        ('water_quality', 'treatment_needed'),
        ('treatment_needed', 'cost')
    ]

    model = DiscreteBayesianNetwork(edges)

    # CPDs
    cpd_rain = TabularCPD('rainfall', 2, [[0.7], [0.3]])
    cpd_industrial = TabularCPD('industrial_discharge', 2, [[0.8], [0.2]])

    cpd_reservoir = TabularCPD('reservoir_level', 2,
                               [[0.9, 0.3],
                                [0.1, 0.7]],
                               evidence=['rainfall'],
                               evidence_card=[2])

    cpd_runoff = TabularCPD('runoff', 2,
                            [[0.8, 0.2],
                             [0.2, 0.8]],
                            evidence=['rainfall'],
                            evidence_card=[2])

    cpd_pollution = TabularCPD('pollution', 2,
                               [[0.9, 0.6, 0.5, 0.1],
                                [0.1, 0.4, 0.5, 0.9]],
                               evidence=['runoff', 'industrial_discharge'],
                               evidence_card=[2, 2])

    cpd_quality = TabularCPD('water_quality', 2,
                             [[0.95, 0.3],
                              [0.05, 0.7]],
                             evidence=['pollution'],
                             evidence_card=[2])

    cpd_pressure = TabularCPD('water_pressure', 2,
                              [[0.2, 0.9],
                               [0.8, 0.1]],
                              evidence=['reservoir_level'],
                              evidence_card=[2])

    cpd_treatment = TabularCPD('treatment_needed', 2,
                               [[0.9, 0.1],
                                [0.1, 0.9]],
                               evidence=['water_quality'],
                               evidence_card=[2])

    cpd_cost = TabularCPD('cost', 2,
                          [[0.8, 0.2],
                           [0.2, 0.8]],
                          evidence=['treatment_needed'],
                          evidence_card=[2])

    model.add_cpds(cpd_rain, cpd_industrial, cpd_reservoir, cpd_runoff,
                   cpd_pollution, cpd_quality, cpd_pressure, cpd_treatment, cpd_cost)

    # Generate data
    from pgmpy.sampling import BayesianModelSampling
    sampler = BayesianModelSampling(model)
    data = sampler.forward_sample(size=1000)

    return model, data


def load_student_network() -> Tuple[DiscreteBayesianNetwork, pd.DataFrame]:
    """
    Student performance prediction network
    Education domain
    """
    edges = [
        ('intelligence', 'grade'),
        ('difficulty', 'grade'),
        ('intelligence', 'sat_score'),
        ('grade', 'recommendation_letter'),
        ('sat_score', 'college_admission'),
        ('recommendation_letter', 'college_admission'),
        ('socioeconomic_status', 'sat_score'),
        ('socioeconomic_status', 'prep_course'),
        ('prep_course', 'sat_score')
    ]

    model = DiscreteBayesianNetwork(edges)

    # CPDs
    cpd_intel = TabularCPD('intelligence', 2, [[0.5], [0.5]])
    cpd_diff = TabularCPD('difficulty', 2, [[0.6], [0.4]])
    cpd_ses = TabularCPD('socioeconomic_status', 2, [[0.7], [0.3]])

    cpd_prep = TabularCPD('prep_course', 2,
                          [[0.9, 0.4],
                           [0.1, 0.6]],
                          evidence=['socioeconomic_status'],
                          evidence_card=[2])

    cpd_grade = TabularCPD('grade', 3,
                           [[0.3, 0.05, 0.9, 0.5],
                            [0.4, 0.25, 0.08, 0.3],
                            [0.3, 0.7, 0.02, 0.2]],
                           evidence=['intelligence', 'difficulty'],
                           evidence_card=[2, 2])

    cpd_sat = TabularCPD('sat_score', 2,
                         [[0.95, 0.7, 0.8, 0.6, 0.7, 0.4, 0.5, 0.2],
                          [0.05, 0.3, 0.2, 0.4, 0.3, 0.6, 0.5, 0.8]],
                         evidence=['intelligence', 'socioeconomic_status', 'prep_course'],
                         evidence_card=[2, 2, 2])

    cpd_letter = TabularCPD('recommendation_letter', 2,
                            [[0.1, 0.4, 0.9],
                             [0.9, 0.6, 0.1]],
                            evidence=['grade'],
                            evidence_card=[3])

    cpd_admission = TabularCPD('college_admission', 2,
                               [[0.9, 0.7, 0.4, 0.1],
                                [0.1, 0.3, 0.6, 0.9]],
                               evidence=['sat_score', 'recommendation_letter'],
                               evidence_card=[2, 2])

    model.add_cpds(cpd_intel, cpd_diff, cpd_ses, cpd_prep, cpd_grade,
                   cpd_sat, cpd_letter, cpd_admission)

    # Generate data
    from pgmpy.sampling import BayesianModelSampling
    sampler = BayesianModelSampling(model)
    data = sampler.forward_sample(size=1000)

    return model, data


def load_marketing_network() -> Tuple[DiscreteBayesianNetwork, pd.DataFrame]:
    """
    Customer behavior and marketing network
    Business domain
    """
    edges = [
        ('age_group', 'income'),
        ('income', 'spending_power'),
        ('marketing_exposure', 'brand_awareness'),
        ('brand_awareness', 'purchase_intent'),
        ('spending_power', 'purchase_intent'),
        ('purchase_intent', 'actual_purchase'),
        ('product_quality', 'customer_satisfaction'),
        ('actual_purchase', 'customer_satisfaction'),
        ('customer_satisfaction', 'repeat_purchase'),
        ('customer_satisfaction', 'referral')
    ]

    model = DiscreteBayesianNetwork(edges)

    # CPDs
    cpd_age = TabularCPD('age_group', 3, [[0.3], [0.4], [0.3]])
    cpd_marketing = TabularCPD('marketing_exposure', 2, [[0.4], [0.6]])
    cpd_quality = TabularCPD('product_quality', 2, [[0.3], [0.7]])

    cpd_income = TabularCPD('income', 3,
                            [[0.5, 0.3, 0.2],
                             [0.3, 0.4, 0.3],
                             [0.2, 0.3, 0.5]],
                            evidence=['age_group'],
                            evidence_card=[3])

    cpd_spending = TabularCPD('spending_power', 2,
                              [[0.8, 0.5, 0.2],
                               [0.2, 0.5, 0.8]],
                              evidence=['income'],
                              evidence_card=[3])

    cpd_awareness = TabularCPD('brand_awareness', 2,
                               [[0.7, 0.3],
                                [0.3, 0.7]],
                               evidence=['marketing_exposure'],
                               evidence_card=[2])

    cpd_intent = TabularCPD('purchase_intent', 2,
                            [[0.8, 0.6, 0.4, 0.2],
                             [0.2, 0.4, 0.6, 0.8]],
                            evidence=['brand_awareness', 'spending_power'],
                            evidence_card=[2, 2])

    cpd_purchase = TabularCPD('actual_purchase', 2,
                              [[0.7, 0.3],
                               [0.3, 0.7]],
                              evidence=['purchase_intent'],
                              evidence_card=[2])

    cpd_satisfaction = TabularCPD('customer_satisfaction', 2,
                                  [[0.9, 0.7, 0.4, 0.2],
                                   [0.1, 0.3, 0.6, 0.8]],
                                  evidence=['product_quality', 'actual_purchase'],
                                  evidence_card=[2, 2])

    cpd_repeat = TabularCPD('repeat_purchase', 2,
                            [[0.8, 0.2],
                             [0.2, 0.8]],
                            evidence=['customer_satisfaction'],
                            evidence_card=[2])

    cpd_referral = TabularCPD('referral', 2,
                              [[0.9, 0.3],
                               [0.1, 0.7]],
                              evidence=['customer_satisfaction'],
                              evidence_card=[2])

    model.add_cpds(cpd_age, cpd_marketing, cpd_quality, cpd_income,
                   cpd_spending, cpd_awareness, cpd_intent, cpd_purchase,
                   cpd_satisfaction, cpd_repeat, cpd_referral)

    # Generate data
    from pgmpy.sampling import BayesianModelSampling
    sampler = BayesianModelSampling(model)
    data = sampler.forward_sample(size=1000)

    return model, data


def load_traffic_network() -> Tuple[DiscreteBayesianNetwork, pd.DataFrame]:
    """
    Traffic flow and accident prediction network
    Transportation domain
    """
    edges = [
        ('weather', 'visibility'),
        ('weather', 'road_condition'),
        ('time_of_day', 'traffic_volume'),
        ('day_of_week', 'traffic_volume'),
        ('traffic_volume', 'average_speed'),
        ('road_condition', 'average_speed'),
        ('visibility', 'accident_risk'),
        ('average_speed', 'accident_risk'),
        ('road_condition', 'accident_risk'),
        ('accident_risk', 'congestion'),
        ('traffic_volume', 'congestion')
    ]

    model = DiscreteBayesianNetwork(edges)

    # CPDs
    cpd_weather = TabularCPD('weather', 3, [[0.6], [0.3], [0.1]])  # clear, rain, snow
    cpd_time = TabularCPD('time_of_day', 3, [[0.3], [0.5], [0.2]])  # morning, day, evening
    cpd_day = TabularCPD('day_of_week', 2, [[0.7], [0.3]])  # weekday, weekend

    cpd_visibility = TabularCPD('visibility', 2,
                                [[0.9, 0.4, 0.1],
                                 [0.1, 0.6, 0.9]],
                                evidence=['weather'],
                                evidence_card=[3])

    cpd_road = TabularCPD('road_condition', 2,
                          [[0.95, 0.3, 0.1],
                           [0.05, 0.7, 0.9]],
                          evidence=['weather'],
                          evidence_card=[3])

    cpd_volume = TabularCPD('traffic_volume', 3,
                            [[0.7, 0.2, 0.5, 0.8, 0.4, 0.7],
                             [0.2, 0.6, 0.3, 0.15, 0.4, 0.2],
                             [0.1, 0.2, 0.2, 0.05, 0.2, 0.1]],
                            evidence=['time_of_day', 'day_of_week'],
                            evidence_card=[3, 2])

    cpd_speed = TabularCPD('average_speed', 2,
                           [[0.1, 0.3, 0.6, 0.7, 0.8, 0.9],
                            [0.9, 0.7, 0.4, 0.3, 0.2, 0.1]],
                           evidence=['traffic_volume', 'road_condition'],
                           evidence_card=[3, 2])

    cpd_accident = TabularCPD('accident_risk', 2,
                              [[0.95, 0.85, 0.8, 0.6, 0.7, 0.4, 0.5, 0.2],
                               [0.05, 0.15, 0.2, 0.4, 0.3, 0.6, 0.5, 0.8]],
                              evidence=['visibility', 'average_speed', 'road_condition'],
                              evidence_card=[2, 2, 2])

    cpd_congestion = TabularCPD('congestion', 2,
                                [[0.8, 0.6, 0.4, 0.3, 0.2, 0.1],
                                 [0.2, 0.4, 0.6, 0.7, 0.8, 0.9]],
                                evidence=['accident_risk', 'traffic_volume'],
                                evidence_card=[2, 3])

    model.add_cpds(cpd_weather, cpd_time, cpd_day, cpd_visibility, cpd_road,
                   cpd_volume, cpd_speed, cpd_accident, cpd_congestion)

    # Generate data
    from pgmpy.sampling import BayesianModelSampling
    sampler = BayesianModelSampling(model)
    data = sampler.forward_sample(size=1000)

    return model, data


def get_all_benchmark_networks() -> Dict[str, Tuple[DiscreteBayesianNetwork, pd.DataFrame]]:
    """
    Load all available benchmark networks
    """
    from llm_bayes.benchmarks import load_asia_network

    networks = {
        'asia': load_asia_network(),
        'water': load_water_network(),
        'student': load_student_network(),
        'marketing': load_marketing_network(),
        'traffic': load_traffic_network()
    }

    return networks


def describe_networks():
    """
    Print descriptions of all available networks
    """
    networks = get_all_benchmark_networks()

    for name, (model, data) in networks.items():
        edges = list(model.edges())
        nodes = list(model.nodes())

        print(f"\n{'='*50}")
        print(f"Network: {name.upper()}")
        print(f"{'='*50}")
        print(f"Nodes: {len(nodes)}")
        print(f"Edges: {len(edges)}")
        print(f"Variables: {', '.join(nodes[:5])}...")
        print(f"Density: {len(edges) / (len(nodes) * (len(nodes) - 1)):.3f}")

        # Domain description
        domains = {
            'asia': 'Medical diagnosis',
            'water': 'Environmental monitoring',
            'student': 'Education/Academic performance',
            'marketing': 'Business/Customer behavior',
            'traffic': 'Transportation/Traffic flow'
        }
        print(f"Domain: {domains.get(name, 'Unknown')}")


if __name__ == "__main__":
    describe_networks()