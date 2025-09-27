"""
LLM-Bayes: A hybrid framework for Bayesian Network structure learning using LLMs
"""

__version__ = "0.1.0"

from .structure_generator import StructureGenerator
from .inference_api import BayesInferenceAPI
from .benchmarks import load_asia_network, load_alarm_network

__all__ = [
    "StructureGenerator",
    "BayesInferenceAPI",
    "load_asia_network",
    "load_alarm_network"
]