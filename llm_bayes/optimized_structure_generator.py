"""
Optimized Structure Generator using advanced prompting techniques for Bayesian Network discovery
"""

import json
import ollama
from typing import List, Tuple, Dict, Optional
import pandas as pd
import numpy as np
from pgmpy.models import DiscreteBayesianNetwork as BayesianNetwork
from pgmpy.estimators import PC, HillClimbSearch
import networkx as nx


class OptimizedStructureGenerator:
    """
    Enhanced LLM-based Bayesian Network structure generator with optimized prompts
    """

    def __init__(self, ollama_host: str = "http://192.168.0.225:11434",
                 model: str = "qwen2.5vl:latest"):
        self.client = ollama.Client(host=ollama_host)
        self.model = model

    def generate_from_description(self,
                                 variables: List[str],
                                 domain_description: str) -> List[Tuple[str, str]]:
        """
        Generate BN structure from variable names and domain description
        Uses enhanced prompts with few-shot examples and structured reasoning
        """

        # Enhanced prompt with few-shot examples and structured reasoning
        prompt = f"""You are an expert in causal modeling and Bayesian Networks with deep knowledge of graphical models and causal inference.

## Task
Identify causal relationships between variables to form a Directed Acyclic Graph (DAG).

## Example 1: Medical Diagnosis Network
Variables: [fever, flu, malaria, blood_test, temperature]
Domain: Medical diagnosis where flu and malaria can cause fever. Fever causes high temperature readings. Blood tests can detect malaria.

Step-by-step reasoning:
1. Root causes (no parents): flu, malaria (diseases are typically root causes)
2. Direct effects:
   - flu → fever (flu causes fever symptoms)
   - malaria → fever (malaria also causes fever)
   - malaria → blood_test (malaria affects blood test results)
3. Downstream effects:
   - fever → temperature (fever causes temperature readings to increase)
4. Check for cycles: None present
5. Validate causality: Each edge represents a direct causal mechanism

Output: [["flu", "fever"], ["malaria", "fever"], ["malaria", "blood_test"], ["fever", "temperature"]]

## Example 2: Smoking and Health Network
Variables: [smoking, tar_deposits, cancer, cough, fatigue, xray]
Domain: Smoking leads to tar deposits in lungs. Tar deposits can cause cancer. Both tar deposits and cancer can cause cough. Cancer causes fatigue and shows on x-rays.

Step-by-step reasoning:
1. Root cause: smoking (lifestyle choice, no parents)
2. Direct effects:
   - smoking → tar_deposits (smoking directly deposits tar)
3. Intermediate effects:
   - tar_deposits → cancer (tar is carcinogenic)
   - tar_deposits → cough (tar irritates airways)
4. Downstream effects:
   - cancer → cough (cancer affects breathing)
   - cancer → fatigue (cancer causes weakness)
   - cancer → xray (cancer visible on x-ray)
5. No cycles present
6. All edges follow temporal and causal logic

Output: [["smoking", "tar_deposits"], ["tar_deposits", "cancer"], ["tar_deposits", "cough"], ["cancer", "cough"], ["cancer", "fatigue"], ["cancer", "xray"]]

## Your Task
Variables: {', '.join(variables)}

Domain context: {domain_description}

Apply the same step-by-step reasoning:
1. Identify root causes (variables with no parents)
2. Trace direct causal effects from each cause
3. Identify intermediate variables and their effects
4. Map downstream consequences
5. Ensure no cycles exist
6. Validate each edge represents direct causation

Important principles:
- Temporal ordering: causes must precede effects
- Direct causation only: omit indirect relationships if there's a mediator
- Prefer sparse graphs: include only strongly justified edges
- Common causes: shared parents explain correlations
- Common effects: colliders create conditional dependencies

Think through the causal mechanisms step by step, then output ONLY the final JSON list of edges.

Output format: [["parent", "child"], ...] with no additional text."""

        try:
            response = self.client.generate(
                model=self.model,
                prompt=prompt,
                options={"temperature": 0.05, "seed": 42, "top_p": 0.95}
            )

            # Extract and validate JSON
            result = response['response'].strip()

            # Handle various response formats
            if "Output:" in result:
                result = result.split("Output:")[-1].strip()
            if "```" in result:
                result = result.split("```")[1].replace("json", "").strip()

            edges = json.loads(result)

            # Validate edges
            valid_edges = []
            for edge in edges:
                if (isinstance(edge, list) and len(edge) == 2 and
                    edge[0] in variables and edge[1] in variables and
                    edge[0] != edge[1]):
                    valid_edges.append(tuple(edge))

            # Remove cycles if present
            G = nx.DiGraph(valid_edges)
            if not nx.is_directed_acyclic_graph(G):
                valid_edges = self._remove_cycles_intelligently(valid_edges, variables)

            return valid_edges

        except Exception as e:
            print(f"LLM generation failed: {e}")
            # Fallback to a more robust retry with simpler prompt
            return self._fallback_generation(variables, domain_description)

    def generate_from_data(self, data: pd.DataFrame,
                          method: str = "hybrid") -> List[Tuple[str, str]]:
        """
        Generate structure from data using enhanced hybrid approach
        """
        variables = list(data.columns)

        if method == "classical":
            return self._classical_structure_learning(data)

        # Enhanced data analysis
        data_summary = self._create_enhanced_summary(data)
        statistical_hints = self._compute_statistical_hints(data)

        # Get LLM suggestions with enhanced prompts
        llm_edges = self._enhanced_llm_data_analysis(
            variables, data_summary, statistical_hints
        )

        if method == "llm":
            return llm_edges

        # Enhanced hybrid approach
        return self._enhanced_hybrid_approach(data, llm_edges)

    def _create_enhanced_summary(self, data: pd.DataFrame) -> str:
        """Create a comprehensive data summary for LLM analysis"""

        summary = []
        n_samples, n_vars = data.shape
        summary.append(f"Dataset: {n_samples} samples, {n_vars} variables")

        # Analyze variable types and distributions
        summary.append("\nVariable Characteristics:")
        for col in data.columns:
            unique_vals = data[col].nunique()
            if unique_vals == 2:
                val_counts = data[col].value_counts()
                summary.append(f"  {col}: Binary ({dict(val_counts)})")
            elif unique_vals <= 5:
                val_counts = data[col].value_counts()
                summary.append(f"  {col}: Categorical-{unique_vals} ({dict(val_counts)})")
            else:
                summary.append(f"  {col}: Many values ({unique_vals} unique)")

        # Correlation analysis with significance
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 1:
            corr = data[numeric_cols].corr()
            summary.append("\nStrong Correlations (|r| > 0.3):")

            correlations = []
            for i in range(len(corr)):
                for j in range(i+1, len(corr)):
                    r_value = corr.iloc[i, j]
                    if abs(r_value) > 0.3:
                        # Compute approximate p-value significance
                        t_stat = r_value * np.sqrt(n_samples - 2) / np.sqrt(1 - r_value**2)
                        sig = "***" if abs(t_stat) > 3.3 else "**" if abs(t_stat) > 2.6 else "*"
                        correlations.append(
                            (abs(r_value), f"  {corr.index[i]} ↔ {corr.columns[j]}: r={r_value:.3f}{sig}")
                        )

            # Sort by absolute correlation strength
            correlations.sort(reverse=True)
            for _, corr_str in correlations[:10]:  # Top 10 correlations
                summary.append(corr_str)

        # Conditional probability insights
        summary.append("\nConditional Probability Patterns:")
        # Sample a few key relationships
        for i, col1 in enumerate(data.columns[:5]):
            for col2 in data.columns[i+1:min(i+3, len(data.columns))]:
                try:
                    # Simple conditional probability for binary/categorical
                    if data[col1].nunique() <= 3 and data[col2].nunique() <= 3:
                        crosstab = pd.crosstab(data[col1], data[col2], normalize='index')
                        max_prob = crosstab.max().max()
                        if max_prob > 0.7:  # Strong conditional dependency
                            summary.append(f"  P({col2}|{col1}) has max value {max_prob:.2f}")
                except:
                    pass

        return "\n".join(summary)

    def _compute_statistical_hints(self, data: pd.DataFrame) -> Dict:
        """Compute statistical hints for structure learning"""

        hints = {
            'likely_roots': [],
            'likely_leaves': [],
            'strong_dependencies': [],
            'independence_tests': []
        }

        # Find likely root nodes (high entropy, less dependent)
        for col in data.columns:
            # Compute entropy
            value_counts = data[col].value_counts(normalize=True)
            entropy = -sum(p * np.log2(p) if p > 0 else 0 for p in value_counts)

            # Check if relatively independent from others
            independence_count = 0
            for other_col in data.columns:
                if col != other_col:
                    # Simple independence test using chi-square
                    try:
                        from scipy.stats import chi2_contingency
                        crosstab = pd.crosstab(data[col], data[other_col])
                        _, p_value, _, _ = chi2_contingency(crosstab)
                        if p_value > 0.1:  # Likely independent
                            independence_count += 1
                    except:
                        pass

            if independence_count > len(data.columns) * 0.6:
                hints['likely_roots'].append(col)

        # Find likely leaf nodes (highly dependent on others)
        for col in data.columns:
            dependence_count = 0
            for other_col in data.columns:
                if col != other_col:
                    # Check correlation or mutual information
                    if data[col].dtype in [np.float64, np.int64] and \
                       data[other_col].dtype in [np.float64, np.int64]:
                        corr = abs(data[[col, other_col]].corr().iloc[0, 1])
                        if corr > 0.4:
                            dependence_count += 1

            if dependence_count > len(data.columns) * 0.4 and col not in hints['likely_roots']:
                hints['likely_leaves'].append(col)

        return hints

    def _enhanced_llm_data_analysis(self, variables: List[str],
                                   data_summary: str,
                                   statistical_hints: Dict) -> List[Tuple[str, str]]:
        """Enhanced LLM prompt for data-driven structure discovery"""

        prompt = f"""You are an expert statistician and causal inference specialist analyzing data to discover the underlying Bayesian Network structure.

## Task
Analyze the data patterns to identify the most likely causal DAG structure.

## Data Analysis Framework

### Step 1: Correlation Analysis
Strong correlations suggest either:
- Direct causation (A→B)
- Common cause (C→A, C→B)
- Chain (A→B→C appears as A-C correlation)

### Step 2: Conditional Independence Patterns
- If A⊥B (independent), they likely have no direct edge
- If A⊥B|C (conditionally independent given C), then C likely mediates or is a common cause
- If A⊥̸B|C (becomes dependent when conditioning), C might be a common effect (collider)

### Step 3: Temporal and Logical Constraints
- Variables that are "choices" or "exposures" are often roots (smoking, treatment)
- Variables that are "outcomes" or "symptoms" are often leaves (diagnosis, test results)
- Intermediate mechanisms connect causes to effects

## Example Analysis
Data: 500 samples with variables [treatment, biomarker, recovery, side_effect]
Correlations:
  treatment ↔ biomarker: r=0.65***
  treatment ↔ recovery: r=0.45**
  biomarker ↔ recovery: r=0.72***
  treatment ↔ side_effect: r=0.31*

Reasoning:
1. treatment is likely a root (intervention variable)
2. Strong treatment-biomarker correlation suggests: treatment → biomarker
3. Biomarker-recovery correlation stronger than treatment-recovery suggests: biomarker mediates
4. Weak treatment-side_effect suggests direct but weak causation
5. Final structure: treatment → biomarker → recovery, treatment → side_effect

Output: [["treatment", "biomarker"], ["biomarker", "recovery"], ["treatment", "side_effect"]]

## Your Analysis

Variables: {', '.join(variables)}

Data Summary:
{data_summary}

Statistical Hints:
- Likely root variables (independent): {', '.join(statistical_hints.get('likely_roots', ['none detected']))}
- Likely leaf variables (dependent): {', '.join(statistical_hints.get('likely_leaves', ['none detected']))}

Carefully analyze the patterns following the framework above. Consider:
1. Which correlations likely represent direct causation?
2. Which variables are natural starting points (roots)?
3. Where might common causes explain multiple correlations?
4. Which variables are likely endpoints (leaves)?

Important:
- Correlation alone doesn't prove causation
- Look for patterns suggesting mediation (chains)
- Identify potential confounders (common causes)
- Avoid creating cycles
- When uncertain, prefer sparser graphs

Output ONLY a JSON list of directed edges: [["parent", "child"], ...]"""

        try:
            response = self.client.generate(
                model=self.model,
                prompt=prompt,
                options={"temperature": 0.1, "seed": 123, "top_p": 0.9}
            )

            result = response['response'].strip()
            if "```" in result:
                result = result.split("```")[1].replace("json", "").strip()
            if "Output:" in result:
                result = result.split("Output:")[-1].strip()

            edges = json.loads(result)
            valid_edges = []

            for edge in edges:
                if len(edge) == 2 and edge[0] in variables and edge[1] in variables:
                    valid_edges.append(tuple(edge))

            # Ensure DAG property
            G = nx.DiGraph(valid_edges)
            if not nx.is_directed_acyclic_graph(G):
                valid_edges = self._remove_cycles_intelligently(valid_edges, variables)

            return valid_edges

        except Exception as e:
            print(f"Enhanced LLM analysis failed: {e}")
            return []

    def _enhanced_hybrid_approach(self, data: pd.DataFrame,
                                 llm_edges: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
        """Enhanced hybrid approach with better integration"""

        # Start with validated LLM edges
        validated_edges = []
        G = nx.DiGraph()

        # Validate each LLM edge using correlation and conditional independence
        for edge in llm_edges:
            parent, child = edge

            # Add edge temporarily
            G_test = G.copy()
            G_test.add_edge(*edge)

            # Check if it maintains DAG property
            if nx.is_directed_acyclic_graph(G_test):
                # Simple validation based on correlation strength
                try:
                    if data[parent].dtype in [np.float64, np.int64] and \
                       data[child].dtype in [np.float64, np.int64]:
                        # Check correlation
                        corr = abs(data[[parent, child]].corr().iloc[0, 1])
                        if corr > 0.15:  # Minimal correlation threshold
                            validated_edges.append(edge)
                            G.add_edge(*edge)
                    else:
                        # For categorical variables, check dependency with chi-square
                        from scipy.stats import chi2_contingency
                        crosstab = pd.crosstab(data[parent], data[child])
                        _, p_value, _, _ = chi2_contingency(crosstab)
                        if p_value < 0.05:  # Significant dependency
                            validated_edges.append(edge)
                            G.add_edge(*edge)
                except:
                    # If validation fails, keep edge if reasonable
                    if len(list(G.predecessors(child))) < 3:  # Limit parent set size
                        validated_edges.append(edge)
                        G.add_edge(*edge)

        # Use hill climbing starting from LLM structure
        try:
            hc = HillClimbSearch(data)
            # Start from LLM-suggested structure
            if validated_edges:
                hc_model = hc.estimate(start_dag=G, max_indegree=3)
            else:
                hc_model = hc.estimate(max_indegree=3)
            hc_edges = list(hc_model.edges())
        except:
            # Fallback to just LLM edges if HC fails
            hc_edges = validated_edges

        # Combine validated LLM edges with HC refinements
        combined_edges = set(validated_edges)

        # Add HC edges that don't conflict
        for edge in hc_edges:
            if edge not in combined_edges:
                # Check if adding this edge would create a cycle
                G_test = nx.DiGraph(list(combined_edges))
                G_test.add_edge(*edge)
                if nx.is_directed_acyclic_graph(G_test):
                    combined_edges.add(edge)

        # Final validation
        final_edges = list(combined_edges)
        G_final = nx.DiGraph(final_edges)

        if not nx.is_directed_acyclic_graph(G_final):
            final_edges = self._remove_cycles_intelligently(final_edges, list(data.columns))

        return final_edges

    def _remove_cycles_intelligently(self, edges: List[Tuple[str, str]],
                                    variables: List[str]) -> List[Tuple[str, str]]:
        """Remove cycles while preserving most likely causal structure"""

        G = nx.DiGraph(edges)
        if nx.is_directed_acyclic_graph(G):
            return edges

        # Score edges by structural importance
        edge_scores = {}
        for edge in edges:
            parent, child = edge
            # Prefer edges where parent has few children and child has few parents
            parent_out = G.out_degree(parent)
            child_in = G.in_degree(child)
            # Lower score is better (more likely to keep)
            edge_scores[edge] = parent_out + child_in

        # Sort edges by score (keep better edges)
        sorted_edges = sorted(edges, key=lambda e: edge_scores[e])

        # Rebuild DAG keeping best edges
        valid_edges = []
        G_valid = nx.DiGraph()

        for edge in sorted_edges:
            G_test = G_valid.copy()
            G_test.add_edge(*edge)
            if nx.is_directed_acyclic_graph(G_test):
                valid_edges.append(edge)
                G_valid.add_edge(*edge)

        return valid_edges

    def _fallback_generation(self, variables: List[str],
                            domain_description: str) -> List[Tuple[str, str]]:
        """Simpler fallback prompt if main prompt fails"""

        prompt = f"""Identify causal relationships between these variables: {', '.join(variables)}

Context: {domain_description}

Rules:
1. List direct cause-and-effect relationships only
2. Format: [["cause", "effect"], ["cause2", "effect2"], ...]
3. No cycles allowed (A→B→C→A is invalid)
4. Each variable can have multiple causes or effects

Output only the JSON list of edges."""

        try:
            response = self.client.generate(
                model=self.model,
                prompt=prompt,
                options={"temperature": 0.2}
            )

            result = response['response'].strip()
            if "```" in result:
                result = result.split("```")[1].replace("json", "").strip()

            edges = json.loads(result)
            return [tuple(e) for e in edges if len(e) == 2]
        except:
            return []

    def _classical_structure_learning(self, data: pd.DataFrame) -> List[Tuple[str, str]]:
        """Use classical BN structure learning algorithms"""
        try:
            hc = HillClimbSearch(data)
            model = hc.estimate(max_indegree=3)
            return list(model.edges())
        except Exception as e:
            print(f"Classical learning failed: {e}")
            return []

    def visualize_structure(self, edges: List[Tuple[str, str]],
                           save_path: Optional[str] = None):
        """Visualize the generated structure"""

        import matplotlib.pyplot as plt

        G = nx.DiGraph(edges)

        plt.figure(figsize=(12, 8))
        pos = nx.spring_layout(G, k=2, iterations=50, seed=42)

        nx.draw_networkx_nodes(G, pos, node_color='lightblue',
                             node_size=2000, alpha=0.9)
        nx.draw_networkx_labels(G, pos, font_size=10, font_weight='bold')
        nx.draw_networkx_edges(G, pos, edge_color='gray',
                             arrows=True, arrowsize=20, arrowstyle='->')

        plt.title("Generated Bayesian Network Structure")
        plt.axis('off')

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        else:
            plt.show()

        return G