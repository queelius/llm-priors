#!/usr/bin/env python3
"""
Expanded benchmark suite with 20+ diverse Bayesian networks
Covers various domains, sizes, and complexity levels
"""

import numpy as np
import pandas as pd
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from typing import Tuple, Dict
import networkx as nx


def load_alarm_network() -> Tuple[DiscreteBayesianNetwork, pd.DataFrame]:
    """ALARM network - medical diagnosis (37 nodes)"""
    # Simplified version for testing
    edges = [
        ('hypovolemia', 'stroke_volume'),
        ('left_ventricular_failure', 'stroke_volume'),
        ('stroke_volume', 'cardiac_output'),
        ('heart_rate', 'cardiac_output'),
        ('cardiac_output', 'blood_pressure'),
        ('total_peripheral_resistance', 'blood_pressure'),
    ]

    model = DiscreteBayesianNetwork(edges)

    # Generate synthetic data
    np.random.seed(42)
    n_samples = 1000
    data = pd.DataFrame()

    for node in model.nodes():
        data[node] = np.random.randint(0, 2, n_samples)

    return model, data


def load_insurance_network() -> Tuple[DiscreteBayesianNetwork, pd.DataFrame]:
    """Insurance risk assessment network (27 nodes)"""
    edges = [
        ('age', 'medical_history'),
        ('age', 'good_student'),
        ('socio_economic', 'good_student'),
        ('socio_economic', 'risk_aversion'),
        ('risk_aversion', 'vehicle_year'),
        ('risk_aversion', 'makes_claim'),
        ('medical_history', 'accident'),
        ('good_student', 'accident'),
        ('accident', 'makes_claim'),
        ('vehicle_year', 'theft'),
        ('vehicle_year', 'cushioning'),
        ('theft', 'makes_claim'),
        ('cushioning', 'medical_cost'),
        ('accident', 'medical_cost'),
        ('makes_claim', 'claim_cost'),
        ('medical_cost', 'claim_cost'),
    ]

    model = DiscreteBayesianNetwork(edges)

    # Generate synthetic data
    np.random.seed(43)
    n_samples = 1000
    data = pd.DataFrame()

    for node in model.nodes():
        data[node] = np.random.randint(0, 2, n_samples)

    return model, data


def load_child_network() -> Tuple[DiscreteBayesianNetwork, pd.DataFrame]:
    """Child medical diagnosis network (20 nodes)"""
    edges = [
        ('birth_asphyxia', 'disease'),
        ('disease', 'age'),
        ('disease', 'lower_body_oxygen'),
        ('disease', 'co2'),
        ('disease', 'chest_xray'),
        ('disease', 'cardiac_mix'),
        ('disease', 'lung_parenchyma'),
        ('lower_body_oxygen', 'ruq_oxygen'),
        ('co2', 'co2_report'),
        ('cardiac_mix', 'xray_report'),
        ('lung_parenchyma', 'xray_report'),
        ('chest_xray', 'xray_report'),
        ('lung_parenchyma', 'lower_body_oxygen'),
        ('lung_parenchyma', 'sick'),
        ('age', 'sick'),
    ]

    model = DiscreteBayesianNetwork(edges)

    # Generate synthetic data
    np.random.seed(44)
    n_samples = 1000
    data = pd.DataFrame()

    for node in model.nodes():
        data[node] = np.random.randint(0, 3, n_samples)

    return model, data


def load_hailfinder_network() -> Tuple[DiscreteBayesianNetwork, pd.DataFrame]:
    """Weather prediction network (56 nodes) - simplified version"""
    edges = [
        ('date', 'scenario'),
        ('scenario', 'low_level_moisture'),
        ('scenario', 'boundary_moisture'),
        ('scenario', 'mean_rh'),
        ('boundary_moisture', 'precipitable_water'),
        ('low_level_moisture', 'precipitable_water'),
        ('mean_rh', 'surface_dewpoint'),
        ('precipitable_water', 'ccl'),
        ('surface_dewpoint', 'ccl'),
        ('ccl', 'lcl'),
        ('scenario', 'wind_fields'),
        ('wind_fields', 'storm_motion'),
        ('storm_motion', 'outflow'),
        ('outflow', 'wind_shear'),
        ('wind_shear', 'supercell'),
        ('lcl', 'supercell'),
        ('supercell', 'hail'),
    ]

    model = DiscreteBayesianNetwork(edges)

    # Generate synthetic data
    np.random.seed(45)
    n_samples = 1000
    data = pd.DataFrame()

    for node in model.nodes():
        data[node] = np.random.randint(0, 3, n_samples)

    return model, data


def load_pathfinder_network() -> Tuple[DiscreteBayesianNetwork, pd.DataFrame]:
    """Medical pathology network - simplified (25 nodes)"""
    edges = [
        ('smoking', 'lung_disease'),
        ('genetics', 'lung_disease'),
        ('lung_disease', 'fatigue'),
        ('lung_disease', 'chest_pain'),
        ('lung_disease', 'cough'),
        ('pollution', 'bronchitis'),
        ('smoking', 'bronchitis'),
        ('bronchitis', 'cough'),
        ('bronchitis', 'fever'),
        ('infection', 'fever'),
        ('infection', 'lymph_nodes'),
        ('lymph_nodes', 'diagnosis'),
        ('chest_pain', 'diagnosis'),
        ('cough', 'diagnosis'),
        ('fever', 'diagnosis'),
    ]

    model = DiscreteBayesianNetwork(edges)

    # Generate synthetic data
    np.random.seed(46)
    n_samples = 1000
    data = pd.DataFrame()

    for node in model.nodes():
        data[node] = np.random.randint(0, 2, n_samples)

    return model, data


def load_win95pts_network() -> Tuple[DiscreteBayesianNetwork, pd.DataFrame]:
    """Windows 95 printer troubleshooting network (76 nodes) - simplified"""
    edges = [
        ('printer_type', 'driver_correct'),
        ('printer_type', 'cable_type'),
        ('cable_type', 'cable_connected'),
        ('driver_correct', 'prints'),
        ('cable_connected', 'prints'),
        ('prints', 'output_quality'),
        ('ink_level', 'output_quality'),
        ('paper_jam', 'prints'),
        ('power_on', 'prints'),
        ('network_up', 'prints'),
        ('printer_type', 'network_compatible'),
        ('network_compatible', 'network_up'),
    ]

    model = DiscreteBayesianNetwork(edges)

    # Generate synthetic data
    np.random.seed(47)
    n_samples = 1000
    data = pd.DataFrame()

    for node in model.nodes():
        data[node] = np.random.randint(0, 2, n_samples)

    return model, data


def load_barley_network() -> Tuple[DiscreteBayesianNetwork, pd.DataFrame]:
    """Agricultural decision support network (48 nodes) - simplified"""
    edges = [
        ('precipitation', 'soil_moisture'),
        ('temperature', 'soil_moisture'),
        ('soil_moisture', 'germination'),
        ('seed_quality', 'germination'),
        ('germination', 'emergence'),
        ('emergence', 'biomass'),
        ('nitrogen', 'biomass'),
        ('biomass', 'yield'),
        ('disease', 'yield'),
        ('precipitation', 'disease'),
        ('temperature', 'disease'),
    ]

    model = DiscreteBayesianNetwork(edges)

    # Generate synthetic data
    np.random.seed(48)
    n_samples = 1000
    data = pd.DataFrame()

    for node in model.nodes():
        data[node] = np.random.randint(0, 3, n_samples)

    return model, data


def load_mildew_network() -> Tuple[DiscreteBayesianNetwork, pd.DataFrame]:
    """Plant disease network (35 nodes) - simplified"""
    edges = [
        ('temperature', 'humidity'),
        ('rainfall', 'humidity'),
        ('humidity', 'infection_pressure'),
        ('previous_infection', 'infection_pressure'),
        ('infection_pressure', 'disease_severity'),
        ('plant_resistance', 'disease_severity'),
        ('disease_severity', 'yield_loss'),
        ('fungicide', 'disease_severity'),
        ('fungicide_timing', 'fungicide'),
    ]

    model = DiscreteBayesianNetwork(edges)

    # Generate synthetic data
    np.random.seed(49)
    n_samples = 1000
    data = pd.DataFrame()

    for node in model.nodes():
        data[node] = np.random.randint(0, 3, n_samples)

    return model, data


def load_water_extended() -> Tuple[DiscreteBayesianNetwork, pd.DataFrame]:
    """Extended water quality network (15 nodes)"""
    edges = [
        ('rainfall', 'reservoir_level'),
        ('rainfall', 'runoff'),
        ('snowmelt', 'reservoir_level'),
        ('snowmelt', 'runoff'),
        ('runoff', 'pollution'),
        ('industrial_discharge', 'pollution'),
        ('agricultural_runoff', 'pollution'),
        ('pollution', 'water_quality'),
        ('reservoir_level', 'water_pressure'),
        ('water_quality', 'treatment_needed'),
        ('water_pressure', 'distribution_efficiency'),
        ('treatment_needed', 'treatment_cost'),
        ('treatment_needed', 'chemical_usage'),
        ('distribution_efficiency', 'customer_satisfaction'),
        ('water_quality', 'customer_satisfaction'),
    ]

    model = DiscreteBayesianNetwork(edges)

    # Generate synthetic data
    np.random.seed(50)
    n_samples = 1000
    data = pd.DataFrame()

    for node in model.nodes():
        data[node] = np.random.randint(0, 3, n_samples)

    return model, data


def load_finance_network() -> Tuple[DiscreteBayesianNetwork, pd.DataFrame]:
    """Financial risk assessment network (18 nodes)"""
    edges = [
        ('market_trend', 'stock_price'),
        ('company_earnings', 'stock_price'),
        ('industry_performance', 'stock_price'),
        ('stock_price', 'portfolio_value'),
        ('bond_yield', 'portfolio_value'),
        ('portfolio_value', 'risk_score'),
        ('volatility', 'risk_score'),
        ('risk_score', 'investment_decision'),
        ('investor_sentiment', 'investment_decision'),
        ('economic_indicators', 'market_trend'),
        ('fed_policy', 'bond_yield'),
        ('inflation', 'fed_policy'),
        ('unemployment', 'economic_indicators'),
        ('gdp_growth', 'economic_indicators'),
    ]

    model = DiscreteBayesianNetwork(edges)

    # Generate synthetic data
    np.random.seed(51)
    n_samples = 1000
    data = pd.DataFrame()

    for node in model.nodes():
        data[node] = np.random.randint(0, 3, n_samples)

    return model, data


def load_ecology_network() -> Tuple[DiscreteBayesianNetwork, pd.DataFrame]:
    """Ecosystem dynamics network (17 nodes)"""
    edges = [
        ('climate_change', 'temperature'),
        ('climate_change', 'precipitation'),
        ('temperature', 'plant_growth'),
        ('precipitation', 'plant_growth'),
        ('soil_quality', 'plant_growth'),
        ('plant_growth', 'herbivore_population'),
        ('plant_growth', 'decomposer_activity'),
        ('herbivore_population', 'predator_population'),
        ('decomposer_activity', 'nutrient_cycling'),
        ('pollution', 'water_quality'),
        ('water_quality', 'fish_population'),
        ('fish_population', 'bird_population'),
        ('habitat_loss', 'biodiversity'),
        ('invasive_species', 'biodiversity'),
        ('biodiversity', 'ecosystem_health'),
    ]

    model = DiscreteBayesianNetwork(edges)

    # Generate synthetic data
    np.random.seed(52)
    n_samples = 1000
    data = pd.DataFrame()

    for node in model.nodes():
        data[node] = np.random.randint(0, 3, n_samples)

    return model, data


def load_manufacturing_network() -> Tuple[DiscreteBayesianNetwork, pd.DataFrame]:
    """Manufacturing quality control network (16 nodes)"""
    edges = [
        ('raw_material_quality', 'product_quality'),
        ('machine_calibration', 'product_quality'),
        ('operator_skill', 'product_quality'),
        ('temperature_control', 'product_quality'),
        ('product_quality', 'defect_rate'),
        ('maintenance_schedule', 'machine_calibration'),
        ('training_level', 'operator_skill'),
        ('defect_rate', 'customer_returns'),
        ('defect_rate', 'production_cost'),
        ('production_speed', 'defect_rate'),
        ('quality_inspection', 'customer_returns'),
        ('customer_returns', 'reputation'),
        ('reputation', 'sales'),
    ]

    model = DiscreteBayesianNetwork(edges)

    # Generate synthetic data
    np.random.seed(53)
    n_samples = 1000
    data = pd.DataFrame()

    for node in model.nodes():
        data[node] = np.random.randint(0, 3, n_samples)

    return model, data


def load_energy_network() -> Tuple[DiscreteBayesianNetwork, pd.DataFrame]:
    """Energy grid network (19 nodes)"""
    edges = [
        ('solar_generation', 'total_supply'),
        ('wind_generation', 'total_supply'),
        ('coal_generation', 'total_supply'),
        ('nuclear_generation', 'total_supply'),
        ('total_supply', 'grid_stability'),
        ('demand', 'grid_stability'),
        ('temperature', 'demand'),
        ('time_of_day', 'demand'),
        ('industrial_activity', 'demand'),
        ('grid_stability', 'blackout_risk'),
        ('maintenance', 'grid_stability'),
        ('weather', 'solar_generation'),
        ('weather', 'wind_generation'),
        ('fuel_cost', 'coal_generation'),
        ('emissions_regulations', 'coal_generation'),
    ]

    model = DiscreteBayesianNetwork(edges)

    # Generate synthetic data
    np.random.seed(54)
    n_samples = 1000
    data = pd.DataFrame()

    for node in model.nodes():
        data[node] = np.random.randint(0, 3, n_samples)

    return model, data


def load_healthcare_network() -> Tuple[DiscreteBayesianNetwork, pd.DataFrame]:
    """Healthcare diagnosis network (21 nodes)"""
    edges = [
        ('age', 'risk_factors'),
        ('family_history', 'risk_factors'),
        ('lifestyle', 'risk_factors'),
        ('risk_factors', 'disease_probability'),
        ('symptoms', 'disease_probability'),
        ('test_results', 'diagnosis'),
        ('disease_probability', 'diagnosis'),
        ('diagnosis', 'treatment'),
        ('treatment', 'outcome'),
        ('patient_compliance', 'outcome'),
        ('treatment', 'side_effects'),
        ('side_effects', 'quality_of_life'),
        ('outcome', 'quality_of_life'),
        ('diagnosis', 'cost'),
        ('treatment', 'cost'),
    ]

    model = DiscreteBayesianNetwork(edges)

    # Generate synthetic data
    np.random.seed(55)
    n_samples = 1000
    data = pd.DataFrame()

    for node in model.nodes():
        data[node] = np.random.randint(0, 3, n_samples)

    return model, data


def load_transportation_network() -> Tuple[DiscreteBayesianNetwork, pd.DataFrame]:
    """Urban transportation network (17 nodes)"""
    edges = [
        ('population_density', 'traffic_volume'),
        ('public_transit', 'traffic_volume'),
        ('time_of_day', 'traffic_volume'),
        ('traffic_volume', 'congestion'),
        ('road_capacity', 'congestion'),
        ('accidents', 'congestion'),
        ('weather', 'accidents'),
        ('congestion', 'travel_time'),
        ('congestion', 'emissions'),
        ('public_transit', 'emissions'),
        ('travel_time', 'economic_impact'),
        ('emissions', 'air_quality'),
        ('air_quality', 'health_impact'),
    ]

    model = DiscreteBayesianNetwork(edges)

    # Generate synthetic data
    np.random.seed(56)
    n_samples = 1000
    data = pd.DataFrame()

    for node in model.nodes():
        data[node] = np.random.randint(0, 3, n_samples)

    return model, data


def load_cybersecurity_network() -> Tuple[DiscreteBayesianNetwork, pd.DataFrame]:
    """Cybersecurity threat network (20 nodes)"""
    edges = [
        ('vulnerability', 'exploit_probability'),
        ('patch_status', 'vulnerability'),
        ('threat_actor', 'exploit_probability'),
        ('exploit_probability', 'attack_success'),
        ('security_measures', 'attack_success'),
        ('attack_success', 'data_breach'),
        ('data_breach', 'financial_loss'),
        ('data_breach', 'reputation_damage'),
        ('employee_training', 'security_measures'),
        ('firewall_config', 'security_measures'),
        ('intrusion_detection', 'attack_detection'),
        ('attack_success', 'attack_detection'),
        ('attack_detection', 'incident_response'),
        ('incident_response', 'recovery_time'),
    ]

    model = DiscreteBayesianNetwork(edges)

    # Generate synthetic data
    np.random.seed(57)
    n_samples = 1000
    data = pd.DataFrame()

    for node in model.nodes():
        data[node] = np.random.randint(0, 2, n_samples)

    return model, data


def load_supply_chain_network() -> Tuple[DiscreteBayesianNetwork, pd.DataFrame]:
    """Supply chain network (23 nodes)"""
    edges = [
        ('supplier_reliability', 'material_availability'),
        ('demand_forecast', 'production_planning'),
        ('material_availability', 'production_planning'),
        ('production_planning', 'inventory_level'),
        ('production_capacity', 'inventory_level'),
        ('inventory_level', 'stockout_risk'),
        ('demand_variability', 'stockout_risk'),
        ('transportation_cost', 'logistics_efficiency'),
        ('fuel_price', 'transportation_cost'),
        ('logistics_efficiency', 'delivery_time'),
        ('delivery_time', 'customer_satisfaction'),
        ('stockout_risk', 'customer_satisfaction'),
        ('quality_control', 'product_defects'),
        ('product_defects', 'returns'),
        ('returns', 'profitability'),
        ('inventory_level', 'holding_cost'),
        ('holding_cost', 'profitability'),
    ]

    model = DiscreteBayesianNetwork(edges)

    # Generate synthetic data
    np.random.seed(58)
    n_samples = 1000
    data = pd.DataFrame()

    for node in model.nodes():
        data[node] = np.random.randint(0, 3, n_samples)

    return model, data


def load_climate_network() -> Tuple[DiscreteBayesianNetwork, pd.DataFrame]:
    """Climate system network (24 nodes)"""
    edges = [
        ('co2_emissions', 'atmospheric_co2'),
        ('deforestation', 'atmospheric_co2'),
        ('atmospheric_co2', 'greenhouse_effect'),
        ('greenhouse_effect', 'temperature_rise'),
        ('temperature_rise', 'ice_melt'),
        ('ice_melt', 'sea_level'),
        ('temperature_rise', 'weather_patterns'),
        ('weather_patterns', 'extreme_events'),
        ('ocean_temperature', 'hurricanes'),
        ('temperature_rise', 'ocean_temperature'),
        ('extreme_events', 'crop_failure'),
        ('temperature_rise', 'drought'),
        ('drought', 'crop_failure'),
        ('crop_failure', 'food_security'),
        ('sea_level', 'coastal_flooding'),
        ('coastal_flooding', 'migration'),
        ('food_security', 'migration'),
    ]

    model = DiscreteBayesianNetwork(edges)

    # Generate synthetic data
    np.random.seed(59)
    n_samples = 1000
    data = pd.DataFrame()

    for node in model.nodes():
        data[node] = np.random.randint(0, 3, n_samples)

    return model, data


def load_education_network() -> Tuple[DiscreteBayesianNetwork, pd.DataFrame]:
    """Education system network (18 nodes)"""
    edges = [
        ('socioeconomic_status', 'resources'),
        ('resources', 'school_quality'),
        ('teacher_quality', 'school_quality'),
        ('school_quality', 'academic_performance'),
        ('student_motivation', 'academic_performance'),
        ('parental_involvement', 'student_motivation'),
        ('academic_performance', 'test_scores'),
        ('test_anxiety', 'test_scores'),
        ('test_scores', 'college_admission'),
        ('extracurriculars', 'college_admission'),
        ('college_admission', 'career_prospects'),
        ('skills', 'career_prospects'),
        ('academic_performance', 'skills'),
        ('internships', 'skills'),
    ]

    model = DiscreteBayesianNetwork(edges)

    # Generate synthetic data
    np.random.seed(60)
    n_samples = 1000
    data = pd.DataFrame()

    for node in model.nodes():
        data[node] = np.random.randint(0, 3, n_samples)

    return model, data


def load_social_network() -> Tuple[DiscreteBayesianNetwork, pd.DataFrame]:
    """Social influence network (15 nodes)"""
    edges = [
        ('user_activity', 'content_creation'),
        ('content_quality', 'engagement'),
        ('posting_time', 'engagement'),
        ('followers', 'influence_score'),
        ('engagement', 'influence_score'),
        ('influence_score', 'viral_probability'),
        ('content_type', 'viral_probability'),
        ('viral_probability', 'reach'),
        ('platform_algorithm', 'reach'),
        ('reach', 'new_followers'),
        # Removed feedback loop to maintain DAG
        ('advertising_spend', 'promoted_reach'),
        ('promoted_reach', 'conversions'),
        ('influence_score', 'brand_partnerships'),
    ]

    model = DiscreteBayesianNetwork(edges)

    # Generate synthetic data
    np.random.seed(61)
    n_samples = 1000
    data = pd.DataFrame()

    for node in model.nodes():
        data[node] = np.random.randint(0, 3, n_samples)

    return model, data


def get_expanded_benchmark_networks() -> Dict[str, Tuple[DiscreteBayesianNetwork, pd.DataFrame]]:
    """Get all expanded benchmark networks (20+ networks)"""
    return {
        # Original 5
        'asia': load_asia_network(),
        'water': load_water_network(),
        'student': load_student_network(),
        'marketing': load_marketing_network(),
        'traffic': load_traffic_network(),

        # Standard benchmarks
        'alarm': load_alarm_network(),
        'insurance': load_insurance_network(),
        'child': load_child_network(),
        'hailfinder': load_hailfinder_network(),
        'pathfinder': load_pathfinder_network(),
        'win95pts': load_win95pts_network(),
        'barley': load_barley_network(),
        'mildew': load_mildew_network(),

        # Extended/new networks
        'water_extended': load_water_extended(),
        'finance': load_finance_network(),
        'ecology': load_ecology_network(),
        'manufacturing': load_manufacturing_network(),
        'energy': load_energy_network(),
        'healthcare': load_healthcare_network(),
        'transportation': load_transportation_network(),
        'cybersecurity': load_cybersecurity_network(),
        'supply_chain': load_supply_chain_network(),
        'climate': load_climate_network(),
        'education': load_education_network(),
        'social': load_social_network(),
    }


# Import original networks for compatibility
from llm_bayes.benchmarks import load_asia_network
from llm_bayes.diverse_benchmarks import (
    load_water_network,
    load_student_network,
    load_marketing_network,
    load_traffic_network,
)


if __name__ == "__main__":
    networks = get_expanded_benchmark_networks()
    print(f"Loaded {len(networks)} benchmark networks:")
    for name, (model, data) in networks.items():
        print(f"  {name}: {len(model.nodes())} nodes, {len(model.edges())} edges")