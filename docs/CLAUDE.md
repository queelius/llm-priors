# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This repository contains a LaTeX academic paper describing a hybrid LLM-Bayesian Network framework for structured uncertainty and causal reasoning. The paper proposes integrating fine-tuned LLMs with Bayesian network structure generation, CPD engines, and inference APIs.

## Build Commands

### Compile LaTeX Paper
```bash
pdflatex paper.tex
```

For complete compilation with bibliography (when refs.bib is added):
```bash
pdflatex paper.tex
bibtex paper
pdflatex paper.tex
pdflatex paper.tex
```

## Project Structure

The repository currently contains:
- `paper.tex`: Main LaTeX source file for the academic paper
- `paper.pdf`: Compiled PDF version of the paper
- `LICENSE`: MIT License

## Paper Architecture Components

The paper describes a system with four core modules:
1. **Structure Generator (SG)**: LLM fine-tuned to propose DAGs
2. **CPD Engine**: Parametric or tabular conditional probability distributions
3. **Inference API (Bayes-Tool)**: Functions for marginalization, conditioning, abduction, and interventions
4. **Orchestrator**: Coordinates calls between components

## Implementation Notes

The paper describes a prototype implementation using:
- 7B-parameter Llama with LoRA adapters (HuggingFace + TRLX)
- Tabular CPDs with Dirichlet smoothing for discrete nodes
- CLG for continuous nodes
- PPO training with 8 GPUs and 128 parallel environments

## Missing Components

The paper references but does not include:
- `refs.bib`: Bibliography file for citations
- Actual implementation code for the described system
- Training scripts and data
- Benchmark datasets (ALARM, Asia, Sachs)