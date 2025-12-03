# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**llm-priors**: A hybrid framework demonstrating that LLMs can serve as intelligent priors for classical algorithms, specifically Bayesian Network structure learning. The key finding is that LLM-initialized Hill Climbing achieves F1=0.850 vs 0.567 for empty initialization (+49.8% improvement) across 25 diverse benchmark networks.

## Build and Test Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Run main LLM-as-prior experiments
python experiments/test_llm_as_prior.py

# Run single network test (asia, water, student, marketing, traffic)
python experiments/test_llm_as_prior.py water

# Run expanded experiments with statistical significance tests
python experiments/test_expanded_experiments.py

# Quick test on expanded benchmarks
python experiments/run_quick_expanded_test.py

# Test multiple LLMs
python experiments/test_multiple_llms.py

# Run pytest (if tests exist)
pytest

# Compile the academic paper
cd papers && pdflatex paper.tex && bibtex paper && pdflatex paper.tex && pdflatex paper.tex
```

## Architecture

### Core Modules (`llm_bayes/`)

- **`hybrid_system.py`**: Main `HybridBayesianNetwork` class that orchestrates the three-step pipeline:
  1. LLM Structure Proposal - uses few-shot prompting to propose initial DAG
  2. Data-Driven Learning - Hill Climbing, PC, or GES from pgmpy
  3. Hybrid Integration - weighted combination of LLM and data structures

- **`optimized_structure_generator.py`**: Enhanced prompt engineering with few-shot learning and structured reasoning

- **`tool_augmented_inference.py`**: Natural language query interface with tools for marginal/conditional probability, MPE, do-calculus interventions, independence testing, and sensitivity analysis

- **`benchmarks.py`**: Standard networks (Asia, ALARM) and evaluation metrics (SHD, Precision, Recall, F1)

- **`expanded_benchmarks.py`**: 25 diverse benchmark networks across medical, environmental, business, technology, and social domains

### Experiments (`experiments/`)

Test scripts follow the naming pattern `test_*.py`. Key experiments:
- `test_llm_as_prior.py`: Compares initialization strategies (empty, LLM, random, oracle)
- `test_expanded_experiments.py`: Statistical significance testing across all benchmarks
- `test_ablation_weights.py`: Ablation study on LLM vs data weights
- `test_comprehensive_comparison.py`: Full comparison with baseline algorithms

### Configuration

The LLM endpoint is configured in `HybridConfig` (defaults to local Ollama):
```python
config = HybridConfig(
    llm_host="http://192.168.0.225:11434",
    llm_model="qwen2.5vl:latest",
    structure_learning_algorithm="hill_climb",  # or "pc", "ges"
    scoring_method="bic",  # or "k2", "bdeu"
    llm_weight=0.3,  # 30% LLM, 70% data
)
```

## Key Dependencies

- `pgmpy`: Bayesian Network structure learning and inference
- `ollama`: Local LLM inference
- `networkx`: Graph operations and DAG validation
- `scipy/statsmodels`: Statistical analysis for experiments
