# LLMs as Intelligent Priors: Enhancing Classical Algorithms Through Learned Initialization

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

This repository contains the implementation and experiments for our paper demonstrating how Large Language Models (LLMs) can serve as intelligent priors for classical algorithms, with a focus on Bayesian Network structure learning.

## Key Finding

**LLMs provide excellent warm-starts for classical algorithms**: Our experiments show that LLM-initialized Hill Climbing achieves F1=0.850 vs 0.567 for empty initialization (+49.8% improvement) across 25 diverse benchmark networks.

## Repository Structure

```
llm-bayes/
├── llm_bayes/                    # Core implementation
│   ├── hybrid_system.py          # Main hybrid LLM-BN system
│   ├── expanded_benchmarks.py    # 25 benchmark networks
│   ├── benchmarks.py             # Evaluation metrics
│   └── diverse_benchmarks.py     # Original 5 benchmarks
├── test_llm_as_prior.py         # LLM-as-prior experiments
├── test_expanded_experiments.py  # Statistical significance tests
├── outputs/                      # Experimental results
├── paper.tex                     # Academic paper (LaTeX)
└── prompts/                      # LLM prompt templates
```

## Installation

```bash
# Clone the repository
git clone https://github.com/[username]/llm-bayes.git
cd llm-bayes

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Requirements

- Python 3.8+
- pgmpy 0.1.25+
- numpy, pandas, scipy
- networkx
- ollama (for local LLM inference)
- tqdm

## Quick Start

### 1. Test LLM as Prior on Single Network

```python
from llm_bayes.hybrid_system import HybridBayesianNetwork, HybridConfig
from llm_bayes.expanded_benchmarks import load_water_network

# Load benchmark
model, data = load_water_network()

# Configure hybrid system
config = HybridConfig(
    use_llm_proposal=True,
    use_data_refinement=True,
    llm_weight=0.3  # 30% LLM, 70% data
)

# Learn structure
hybrid = HybridBayesianNetwork(config)
learned_model = hybrid.learn_structure(data)
```

### 2. Run Comprehensive Experiments

```bash
# Run LLM-as-prior experiments
python test_llm_as_prior.py

# Run expanded experiments with statistical tests
python test_expanded_experiments.py

# Results saved to outputs/
```

## LLM Configuration

The system uses Ollama for local LLM inference. Configure in `llm_bayes/hybrid_system.py`:

```python
# Default configuration (modify as needed)
self.llm_endpoint = "http://192.168.0.225:11434/api/generate"
self.llm_model = "qwen2.5:32b-instruct-q4_K_M"
```

To use different LLMs:
- **GPT-4**: Modify `_llm_propose_structure()` to use OpenAI API
- **Claude**: Use Anthropic API
- **Local models**: Install via Ollama

## Benchmark Networks

We provide 25 diverse benchmark networks across multiple domains:

| Category | Networks | Nodes | Edges |
|----------|----------|-------|-------|
| Medical | ALARM, Child, Pathfinder | 7-15 | 6-17 |
| Environmental | Water, Climate, Ecology | 9-17 | 8-17 |
| Business | Insurance, Finance, Marketing | 11-18 | 10-17 |
| Technology | Cybersecurity, Energy | 15 | 14-15 |
| Social | Education, Social Networks | 14-15 | 13-14 |

## Experimental Results

### Main Finding: LLM Priors vs Other Initialization Strategies

| Initialization | Avg F1 Score | Improvement |
|----------------|--------------|-------------|
| Empty (baseline) | 0.567 | - |
| Random prior | 0.479 | -15.5% |
| **LLM prior** | **0.850** | **+49.8%** |
| Oracle (upper bound) | 0.964 | +70.0% |

### Domain-Specific Performance

| Network | Empty F1 | LLM Prior F1 | Improvement |
|---------|----------|--------------|-------------|
| Water Quality | 0.111 | 1.000 | +800% |
| Marketing | 0.600 | 1.000 | +66.7% |
| Asia Medical | 0.800 | 0.933 | +16.7% |

## Prompts

Key prompts are included in `prompts/` directory. The main structure proposal prompt:

```python
prompt = f"""
Given these variables: {variables}
Propose likely causal relationships as directed edges.
Consider domain knowledge and causal plausibility.
Output format: parent -> child
"""
```

See `prompts/structure_proposal.txt` for full template.

## Statistical Analysis

All experiments include:
- Multiple runs for variance estimation (10 runs minimum)
- Paired t-tests for significance (p < 0.05)
- Mann-Whitney U tests for non-parametric comparison
- Cohen's d for effect size measurement
- Bootstrap confidence intervals

## Reproducing Paper Results

1. **Install dependencies** (see Installation)
2. **Configure LLM endpoint** in `hybrid_system.py`
3. **Run main experiments**:
   ```bash
   python test_llm_as_prior.py
   ```
4. **Generate statistical analysis**:
   ```bash
   python test_expanded_experiments.py
   ```
5. **View results** in `outputs/`

## Citation

If you use this code in your research, please cite:

```bibtex
@article{llm-priors-2024,
  title={LLMs as Intelligent Priors: Enhancing Classical Algorithms Through Learned Initialization},
  author={[Authors]},
  journal={arXiv preprint},
  year={2024}
}
```

## License

This project is licensed under the MIT License - see LICENSE file for details.

## Contributing

We welcome contributions! Please see CONTRIBUTING.md for guidelines.

## Contact

For questions or issues, please open a GitHub issue or contact [email].

## Acknowledgments

- pgmpy team for the Bayesian Network library
- Ollama for local LLM inference
- Benchmark networks from various sources (see paper for citations)