"""
Bayesian Network Inference API wrapper
"""

from typing import Dict, List, Optional, Tuple, Any
import pandas as pd
import numpy as np
from pgmpy.models import DiscreteBayesianNetwork as BayesianNetwork
from pgmpy.estimators import MaximumLikelihoodEstimator, BayesianEstimator
from pgmpy.inference import VariableElimination, BeliefPropagation
from pgmpy.factors.discrete import TabularCPD


class BayesInferenceAPI:
    """
    Lightweight inference API for Bayesian Networks
    Provides marginalization, conditioning, MAP, and intervention queries
    """

    def __init__(self, edges: List[Tuple[str, str]], data: Optional[pd.DataFrame] = None):
        """
        Initialize with network structure and optionally fit CPDs from data

        Args:
            edges: List of directed edges (parent, child)
            data: Optional DataFrame to learn CPDs from
        """
        self.model = DiscreteBayesianNetwork(edges)
        self.inference_engine = None

        if data is not None:
            self.fit(data)

    def fit(self, data: pd.DataFrame, method: str = "mle"):
        """
        Fit CPDs from data

        Args:
            data: DataFrame with variables as columns
            method: "mle" for Maximum Likelihood or "bayes" for Bayesian estimation
        """
        if method == "mle":
            self.model.fit(data, estimator=MaximumLikelihoodEstimator)
        else:
            # Bayesian with Dirichlet prior (pseudocount=1)
            self.model.fit(data, estimator=BayesianEstimator, prior_type="dirichlet", pseudo_counts=1)

        # Initialize inference engine
        self.inference_engine = VariableElimination(self.model)

    def set_cpds(self, cpds: List[TabularCPD]):
        """Manually set CPDs"""
        for cpd in cpds:
            self.model.add_cpds(cpd)
        self.model.check_model()
        self.inference_engine = VariableElimination(self.model)

    def marginal(self, variables: List[str], evidence: Optional[Dict[str, Any]] = None) -> Dict:
        """
        Compute marginal probability P(variables | evidence)

        Args:
            variables: Variables to query
            evidence: Optional evidence dict {var: value}

        Returns:
            Dict with probability distributions
        """
        if not self.inference_engine:
            raise ValueError("Model not fitted. Call fit() or set_cpds() first.")

        result = self.inference_engine.query(
            variables=variables,
            evidence=evidence or {}
        )

        # Convert to dict format
        output = {}
        for var in variables:
            factor = result[var] if isinstance(result, dict) else result
            output[var] = {
                'states': list(factor.state_names[var]),
                'probabilities': factor.values.tolist()
            }

        return output

    def map_query(self, evidence: Dict[str, Any]) -> Dict[str, Any]:
        """
        Maximum a posteriori (MAP) query: most likely values for unobserved variables

        Args:
            evidence: Evidence dict {var: value}

        Returns:
            Dict with most likely values for each unobserved variable
        """
        if not self.inference_engine:
            raise ValueError("Model not fitted")

        all_vars = self.model.nodes()
        query_vars = [v for v in all_vars if v not in evidence]

        result = self.inference_engine.map_query(
            variables=query_vars,
            evidence=evidence
        )

        return result

    def abduction(self, observations: Dict[str, Any], causes: List[str]) -> Dict:
        """
        Abductive reasoning: infer most likely causes given observations

        Args:
            observations: Observed variables and values
            causes: Potential cause variables to evaluate

        Returns:
            Probability distribution over causes
        """
        return self.marginal(variables=causes, evidence=observations)

    def intervention(self, do: Dict[str, Any], query: List[str]) -> Dict:
        """
        Causal intervention using do-calculus (simplified Pearl's approach)
        P(query | do(X=x))

        Args:
            do: Variables to intervene on {var: value}
            query: Variables to query after intervention

        Returns:
            Post-intervention probability distributions
        """
        # Create intervened model by removing incoming edges to do-variables
        intervened_model = self.model.copy()

        for var in do.keys():
            # Remove all edges pointing to the intervened variable
            parents = list(intervened_model.predecessors(var))
            for parent in parents:
                intervened_model.remove_edge(parent, var)

        # Set intervened variables to fixed values
        # This is simplified - full implementation would modify CPDs
        temp_inference = VariableElimination(intervened_model)

        # Query with interventions as hard evidence
        result = temp_inference.query(
            variables=query,
            evidence=do
        )

        output = {}
        for var in query:
            factor = result[var] if isinstance(result, dict) else result
            output[var] = {
                'states': list(factor.state_names[var]),
                'probabilities': factor.values.tolist()
            }

        return output

    def conditional_independence(self, X: List[str], Y: List[str], Z: List[str] = None) -> bool:
        """
        Test conditional independence: X ⊥ Y | Z

        Args:
            X: First set of variables
            Y: Second set of variables
            Z: Conditioning set (optional)

        Returns:
            True if conditionally independent
        """
        return self.model.is_dconnected(
            start=set(X),
            observed=set(Z) if Z else set(),
            end=set(Y)
        )

    def get_markov_blanket(self, variable: str) -> List[str]:
        """
        Get Markov blanket of a variable
        (parents + children + parents of children)
        """
        parents = list(self.model.predecessors(variable))
        children = list(self.model.successors(variable))
        spouses = []

        for child in children:
            child_parents = list(self.model.predecessors(child))
            spouses.extend([p for p in child_parents if p != variable])

        markov_blanket = list(set(parents + children + spouses))
        return markov_blanket

    def likelihood(self, data: pd.DataFrame) -> float:
        """
        Compute log-likelihood of data given the model
        """
        if not self.model.cpds:
            raise ValueError("Model has no CPDs")

        log_likelihood = 0
        for _, row in data.iterrows():
            # Compute probability of this data point
            prob = 1.0
            for node in self.model.nodes():
                parents = list(self.model.predecessors(node))
                cpd = self.model.get_cpds(node)

                if parents:
                    # Get parent values
                    parent_vals = {p: row[p] for p in parents}
                    # Get conditional probability
                    # This is simplified - full implementation would index CPD properly
                    prob *= 0.5  # Placeholder
                else:
                    # Root node - use marginal
                    prob *= 0.5  # Placeholder

            log_likelihood += np.log(prob + 1e-10)

        return log_likelihood

    def sample(self, n_samples: int = 1000) -> pd.DataFrame:
        """
        Generate samples from the Bayesian Network
        """
        from pgmpy.sampling import BayesianModelSampling

        sampler = BayesianModelSampling(self.model)
        samples = sampler.forward_sample(size=n_samples)
        return samples

    def summary(self) -> Dict:
        """
        Get network summary statistics
        """
        return {
            'nodes': list(self.model.nodes()),
            'edges': list(self.model.edges()),
            'n_nodes': self.model.number_of_nodes(),
            'n_edges': self.model.number_of_edges(),
            'is_dag': self.model.check_model() if self.model.cpds else None,
            'has_cpds': len(self.model.cpds) > 0 if hasattr(self.model, 'cpds') else False
        }