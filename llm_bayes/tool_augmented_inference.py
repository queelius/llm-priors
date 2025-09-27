"""
Tool-Augmented Inference for Bayesian Networks
Implements the inference API with LLM tool use mentioned in the paper
"""

import numpy as np
import pandas as pd
import json
from typing import Dict, List, Any, Optional, Union
from dataclasses import dataclass
import ollama

from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.inference import VariableElimination, BeliefPropagation
from pgmpy.factors.discrete import TabularCPD


@dataclass
class InferenceQuery:
    """Represents an inference query"""
    query_type: str  # 'marginal', 'conditional', 'map', 'intervention'
    target_variables: List[str]
    evidence: Dict[str, Any] = None
    intervention: Dict[str, Any] = None


class ToolAugmentedInference:
    """
    Provides tool-augmented inference capabilities for Bayesian Networks
    Implements the lightweight API mentioned in the paper
    """

    def __init__(self,
                 model: DiscreteBayesianNetwork,
                 llm_host: str = "http://192.168.0.225:11434",
                 llm_model: str = "qwen2.5vl:latest"):
        self.model = model
        self.client = ollama.Client(host=llm_host)
        self.llm_model = llm_model

        # Initialize inference engines
        self.exact_inference = VariableElimination(model)
        self.approx_inference = BeliefPropagation(model)

        # Tools available for LLM
        self.tools = {
            'marginal_probability': self._tool_marginal,
            'conditional_probability': self._tool_conditional,
            'most_probable_explanation': self._tool_mpe,
            'intervention': self._tool_intervention,
            'independence_test': self._tool_independence,
            'path_analysis': self._tool_path_analysis,
            'sensitivity_analysis': self._tool_sensitivity
        }

    def query_with_llm(self, natural_language_query: str) -> Dict[str, Any]:
        """
        Process natural language query using LLM with tool access

        Args:
            natural_language_query: Query in natural language

        Returns:
            Query result with explanation
        """
        # Parse query with LLM
        parsed = self._parse_query(natural_language_query)

        # Execute appropriate tool
        if parsed['tool'] in self.tools:
            result = self.tools[parsed['tool']](**parsed['params'])
        else:
            result = {'error': f"Unknown tool: {parsed['tool']}"}

        # Generate explanation
        explanation = self._generate_explanation(parsed, result)

        return {
            'query': natural_language_query,
            'parsed': parsed,
            'result': result,
            'explanation': explanation
        }

    def _parse_query(self, query: str) -> Dict[str, Any]:
        """
        Parse natural language query to identify tool and parameters
        """
        prompt = f"""You are an expert in Bayesian Network inference. Parse the following query and identify:
1. The appropriate inference tool to use
2. The parameters needed for that tool

Available tools:
- marginal_probability: P(X) - probability of variables
- conditional_probability: P(X|Y) - conditional probability
- most_probable_explanation: MPE/MAP - most likely configuration
- intervention: do(X=x) - causal intervention
- independence_test: Check if X ⊥ Y | Z
- path_analysis: Analyze causal paths
- sensitivity_analysis: Sensitivity to parameter changes

Network variables: {list(self.model.nodes())}

Query: {query}

Return a JSON object with 'tool' and 'params' keys.
Example: {{"tool": "conditional_probability", "params": {{"variables": ["A"], "evidence": {{"B": 1}}}}}}

JSON:
"""

        try:
            response = self.client.generate(
                model=self.llm_model,
                prompt=prompt,
                options={'temperature': 0.1}  # Low temperature for parsing
            )

            # Extract JSON from response
            response_text = response['response']

            # Find JSON in response
            import re
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                parsed = json.loads(json_match.group())
            else:
                # Fallback to basic marginal query
                parsed = {
                    'tool': 'marginal_probability',
                    'params': {'variables': list(self.model.nodes())[:1]}
                }

            return parsed

        except Exception as e:
            print(f"Parse error: {e}")
            # Return default query
            return {
                'tool': 'marginal_probability',
                'params': {'variables': list(self.model.nodes())[:1]}
            }

    def _tool_marginal(self, variables: List[str], **kwargs) -> Dict[str, Any]:
        """
        Compute marginal probability P(X)
        """
        results = {}
        for var in variables:
            try:
                result = self.exact_inference.query([var])
                results[var] = {
                    'distribution': result.values.tolist(),
                    'states': result.state_names[var]
                }
            except Exception as e:
                results[var] = {'error': str(e)}

        return {'marginals': results}

    def _tool_conditional(self,
                         variables: List[str],
                         evidence: Dict[str, Any],
                         **kwargs) -> Dict[str, Any]:
        """
        Compute conditional probability P(X|Y)
        """
        results = {}
        for var in variables:
            try:
                result = self.exact_inference.query([var], evidence=evidence)
                results[var] = {
                    'distribution': result.values.tolist(),
                    'states': result.state_names[var],
                    'evidence': evidence
                }
            except Exception as e:
                results[var] = {'error': str(e)}

        return {'conditionals': results}

    def _tool_mpe(self,
                 evidence: Dict[str, Any] = None,
                 **kwargs) -> Dict[str, Any]:
        """
        Find Most Probable Explanation (MPE)
        """
        try:
            # Get all variables not in evidence
            if evidence:
                query_vars = [v for v in self.model.nodes() if v not in evidence]
            else:
                query_vars = list(self.model.nodes())
                evidence = {}

            # Find MAP assignment
            result = self.exact_inference.map_query(query_vars, evidence=evidence)

            return {
                'mpe': result,
                'evidence': evidence
            }

        except Exception as e:
            return {'error': str(e)}

    def _tool_intervention(self,
                          intervention: Dict[str, Any],
                          target: List[str],
                          **kwargs) -> Dict[str, Any]:
        """
        Perform causal intervention (do-calculus)
        """
        try:
            # Create intervened model (mutilated graph)
            intervened_model = self.model.copy()

            # Remove edges into intervened variables
            for var in intervention:
                parents = list(intervened_model.predecessors(var))
                for parent in parents:
                    intervened_model.remove_edge(parent, var)

                # Set intervened distribution
                cpd = TabularCPD(
                    variable=var,
                    variable_card=2,  # Assuming binary
                    values=[[0], [1]] if intervention[var] == 1 else [[1], [0]]
                )
                intervened_model.add_cpds(cpd)

            # Perform inference on intervened model
            inference = VariableElimination(intervened_model)
            results = {}

            for var in target:
                result = inference.query([var])
                results[var] = {
                    'distribution': result.values.tolist(),
                    'states': result.state_names[var]
                }

            return {
                'intervention': intervention,
                'effects': results
            }

        except Exception as e:
            return {'error': str(e)}

    def _tool_independence(self,
                          X: List[str],
                          Y: List[str],
                          Z: List[str] = None,
                          **kwargs) -> Dict[str, Any]:
        """
        Test conditional independence X ⊥ Y | Z
        """
        try:
            # Use d-separation
            from pgmpy.independencies import Independencies

            if Z:
                # Conditional independence
                is_independent = self.model.is_dconnected(X[0], Y[0], observed=Z)
            else:
                # Marginal independence
                is_independent = self.model.is_dconnected(X[0], Y[0])

            return {
                'X': X,
                'Y': Y,
                'Z': Z,
                'independent': not is_independent  # d-connected means dependent
            }

        except Exception as e:
            return {'error': str(e)}

    def _tool_path_analysis(self,
                           source: str,
                           target: str,
                           **kwargs) -> Dict[str, Any]:
        """
        Analyze causal paths between variables
        """
        try:
            import networkx as nx

            # Find all paths
            all_paths = list(nx.all_simple_paths(
                self.model.to_undirected(),
                source,
                target
            ))

            # Classify paths
            directed_paths = []
            for path in all_paths:
                # Check if path is directed
                is_directed = True
                for i in range(len(path) - 1):
                    if not self.model.has_edge(path[i], path[i + 1]):
                        is_directed = False
                        break

                if is_directed:
                    directed_paths.append(path)

            return {
                'source': source,
                'target': target,
                'all_paths': all_paths,
                'directed_paths': directed_paths,
                'n_paths': len(all_paths)
            }

        except Exception as e:
            return {'error': str(e)}

    def _tool_sensitivity(self,
                         variable: str,
                         parameter: str,
                         delta: float = 0.1,
                         **kwargs) -> Dict[str, Any]:
        """
        Perform sensitivity analysis
        """
        try:
            # Get original CPD
            cpd = self.model.get_cpds(variable)
            original_values = cpd.values.copy()

            # Perturb parameter
            perturbed_values = original_values.copy()
            perturbed_values = perturbed_values * (1 + delta)
            # Renormalize
            perturbed_values = perturbed_values / perturbed_values.sum(axis=0, keepdims=True)

            # Create perturbed CPD
            perturbed_cpd = TabularCPD(
                variable=cpd.variable,
                variable_card=cpd.variable_card,
                values=perturbed_values,
                evidence=cpd.evidence,
                evidence_card=cpd.evidence_card
            )

            # Replace CPD temporarily
            self.model.remove_cpds(cpd)
            self.model.add_cpds(perturbed_cpd)

            # Compute effect on other variables
            effects = {}
            inference = VariableElimination(self.model)

            for var in self.model.nodes():
                if var != variable:
                    result = inference.query([var])
                    effects[var] = result.values.tolist()

            # Restore original CPD
            self.model.remove_cpds(perturbed_cpd)
            self.model.add_cpds(cpd)

            return {
                'variable': variable,
                'delta': delta,
                'effects': effects
            }

        except Exception as e:
            return {'error': str(e)}

    def _generate_explanation(self,
                             parsed_query: Dict[str, Any],
                             result: Dict[str, Any]) -> str:
        """
        Generate natural language explanation of result
        """
        # Convert result to JSON-serializable format
        import numpy as np
        def convert_to_serializable(obj):
            if isinstance(obj, (np.integer, np.int64)):
                return int(obj)
            elif isinstance(obj, (np.floating, np.float64)):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_to_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_serializable(i) for i in obj]
            return obj

        result_serializable = convert_to_serializable(result)

        prompt = f"""Explain the following Bayesian Network inference result in clear, simple terms:

Query Type: {parsed_query['tool']}
Parameters: {json.dumps(parsed_query['params'], indent=2)}

Result: {json.dumps(result_serializable, indent=2)}

Provide a concise explanation that:
1. States what was computed
2. Interprets the key findings
3. Highlights any important patterns or insights

Explanation:
"""

        try:
            response = self.client.generate(
                model=self.llm_model,
                prompt=prompt,
                options={'temperature': 0.7}
            )

            return response['response']

        except Exception as e:
            return f"Could not generate explanation: {e}"

    def batch_inference(self, queries: List[InferenceQuery]) -> List[Dict[str, Any]]:
        """
        Perform batch inference on multiple queries
        """
        results = []

        for query in queries:
            if query.query_type == 'marginal':
                result = self._tool_marginal(query.target_variables)
            elif query.query_type == 'conditional':
                result = self._tool_conditional(
                    query.target_variables,
                    query.evidence or {}
                )
            elif query.query_type == 'map':
                result = self._tool_mpe(query.evidence)
            elif query.query_type == 'intervention':
                result = self._tool_intervention(
                    query.intervention,
                    query.target_variables
                )
            else:
                result = {'error': f"Unknown query type: {query.query_type}"}

            results.append(result)

        return results

    def explain_reasoning(self,
                         evidence: Dict[str, Any],
                         target: str) -> str:
        """
        Generate step-by-step reasoning explanation
        """
        # Get conditional probability
        result = self.exact_inference.query([target], evidence=evidence)

        # Get causal paths
        paths = []
        for ev_var in evidence:
            path_result = self._tool_path_analysis(ev_var, target)
            if 'directed_paths' in path_result:
                paths.extend(path_result['directed_paths'])

        # Generate explanation
        prompt = f"""Explain the reasoning from evidence to conclusion:

Evidence: {json.dumps(evidence)}
Target Variable: {target}
Probability Distribution: {result.values.tolist()}
Causal Paths: {paths}

Provide a step-by-step explanation of how the evidence influences the target variable
through the causal structure of the Bayesian Network.

Step-by-step reasoning:
"""

        try:
            response = self.client.generate(
                model=self.llm_model,
                prompt=prompt,
                options={'temperature': 0.5}
            )

            return response['response']

        except Exception as e:
            return f"Could not generate explanation: {e}"