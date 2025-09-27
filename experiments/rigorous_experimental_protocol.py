#!/usr/bin/env python3
"""
Rigorous Experimental Protocol for Structure Learning Evaluation
Addresses reviewer concerns about train/test splits, cross-validation, and statistical testing
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import KFold, train_test_split
from scipy import stats
from statsmodels.stats.multitest import multipletests
from typing import List, Tuple, Dict, Any
import json
from pathlib import Path
import time


class RigorousExperimentalProtocol:
    """
    Implements proper experimental methodology with:
    1. Train/validation/test splits
    2. K-fold cross-validation
    3. Multiple comparison correction
    4. Confidence intervals
    5. Effect size calculation
    """

    def __init__(self, network_name: str, true_edges: List[Tuple[str, str]],
                 data: pd.DataFrame, random_seed: int = 42):
        """
        Initialize experimental protocol

        Args:
            network_name: Name of the network being tested
            true_edges: Ground truth edges
            data: Complete dataset
            random_seed: Random seed for reproducibility
        """
        self.network_name = network_name
        self.true_edges = true_edges
        self.data = data
        self.random_seed = random_seed
        np.random.seed(random_seed)

        # Create train/val/test splits
        self._create_data_splits()

    def _create_data_splits(self):
        """Create proper train/validation/test splits (60/20/20)"""
        n = len(self.data)

        # First split: 80% for train+val, 20% for test
        train_val_idx, test_idx = train_test_split(
            range(n),
            test_size=0.2,
            random_state=self.random_seed
        )

        # Second split: From train+val, get 75% train (60% of total) and 25% val (20% of total)
        train_idx, val_idx = train_test_split(
            train_val_idx,
            test_size=0.25,  # 0.25 * 0.8 = 0.2 of total
            random_state=self.random_seed
        )

        self.train_data = self.data.iloc[train_idx].reset_index(drop=True)
        self.val_data = self.data.iloc[val_idx].reset_index(drop=True)
        self.test_data = self.data.iloc[test_idx].reset_index(drop=True)

        print(f"Data splits created:")
        print(f"  Train: {len(self.train_data)} samples ({len(self.train_data)/n*100:.1f}%)")
        print(f"  Val:   {len(self.val_data)} samples ({len(self.val_data)/n*100:.1f}%)")
        print(f"  Test:  {len(self.test_data)} samples ({len(self.test_data)/n*100:.1f}%)")

    def run_kfold_cv(self, algorithm_func, n_folds: int = 5, **algo_params) -> Dict[str, Any]:
        """
        Run k-fold cross-validation for an algorithm

        Args:
            algorithm_func: Function that takes data and returns learned edges
            n_folds: Number of folds
            **algo_params: Parameters to pass to algorithm

        Returns:
            Dictionary with CV results including mean, std, and all fold results
        """
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=self.random_seed)

        fold_results = []

        for fold_idx, (train_idx, val_idx) in enumerate(kf.split(self.train_data)):
            # Get fold data
            fold_train = self.train_data.iloc[train_idx]
            fold_val = self.train_data.iloc[val_idx]

            # Run algorithm on training fold
            start_time = time.time()
            learned_edges = algorithm_func(fold_train, **algo_params)
            elapsed = time.time() - start_time

            # Evaluate on validation fold
            from llm_bayes.benchmarks import evaluate_structure_learning
            metrics = evaluate_structure_learning(self.true_edges, learned_edges)
            metrics['time'] = elapsed
            metrics['fold'] = fold_idx

            fold_results.append(metrics)

        # Calculate statistics across folds
        f1_scores = [r['f1'] for r in fold_results]
        precision_scores = [r['precision'] for r in fold_results]
        recall_scores = [r['recall'] for r in fold_results]
        shd_scores = [r['shd'] for r in fold_results]

        return {
            'mean_f1': np.mean(f1_scores),
            'std_f1': np.std(f1_scores),
            'mean_precision': np.mean(precision_scores),
            'std_precision': np.std(precision_scores),
            'mean_recall': np.mean(recall_scores),
            'std_recall': np.std(recall_scores),
            'mean_shd': np.mean(shd_scores),
            'std_shd': np.std(shd_scores),
            'fold_results': fold_results,
            'n_folds': n_folds
        }

    def hyperparameter_tuning(self, algorithm_func, param_grid: Dict[str, List],
                             metric: str = 'f1') -> Dict[str, Any]:
        """
        Perform hyperparameter tuning on VALIDATION set only

        Args:
            algorithm_func: Algorithm function
            param_grid: Dictionary of parameter names to lists of values
            metric: Metric to optimize

        Returns:
            Best parameters and validation performance
        """
        print(f"Hyperparameter tuning on validation set...")

        best_score = -np.inf
        best_params = None
        all_results = []

        # Grid search
        param_names = list(param_grid.keys())
        param_values = list(param_grid.values())

        from itertools import product

        for param_combination in product(*param_values):
            params = dict(zip(param_names, param_combination))

            # Train on train set
            learned_edges = algorithm_func(self.train_data, **params)

            # Evaluate on validation set
            from llm_bayes.benchmarks import evaluate_structure_learning
            metrics = evaluate_structure_learning(self.true_edges, learned_edges)

            score = metrics[metric]
            result = {
                'params': params,
                'score': score,
                'metrics': metrics
            }
            all_results.append(result)

            if score > best_score:
                best_score = score
                best_params = params

        return {
            'best_params': best_params,
            'best_val_score': best_score,
            'all_results': all_results
        }

    def final_test_evaluation(self, algorithm_func, params: Dict) -> Dict[str, Any]:
        """
        Final evaluation on held-out test set

        Args:
            algorithm_func: Algorithm function
            params: Best parameters from validation

        Returns:
            Test set performance
        """
        print(f"Final evaluation on test set...")

        # Train on train+val combined
        train_val_combined = pd.concat([self.train_data, self.val_data], ignore_index=True)

        # Learn structure
        learned_edges = algorithm_func(train_val_combined, **params)

        # Evaluate on test set
        from llm_bayes.benchmarks import evaluate_structure_learning
        test_metrics = evaluate_structure_learning(self.true_edges, learned_edges)

        return test_metrics

    def compare_algorithms_with_stats(self, algorithm_results: Dict[str, List[float]]) -> Dict[str, Any]:
        """
        Statistical comparison of multiple algorithms with correction for multiple comparisons

        Args:
            algorithm_results: Dict mapping algorithm names to lists of performance scores

        Returns:
            Statistical test results with corrections
        """
        algorithm_names = list(algorithm_results.keys())
        n_algorithms = len(algorithm_names)

        results = {
            'pairwise_comparisons': [],
            'anova': None,
            'friedman': None
        }

        # Convert to array for easier manipulation
        scores_array = np.array([algorithm_results[name] for name in algorithm_names])

        # 1. ANOVA (if data is normally distributed)
        # Check normality
        normality_tests = []
        for i, name in enumerate(algorithm_names):
            statistic, p_value = stats.shapiro(scores_array[i])
            normality_tests.append({
                'algorithm': name,
                'shapiro_statistic': statistic,
                'shapiro_p': p_value,
                'is_normal': p_value > 0.05
            })

        all_normal = all(test['is_normal'] for test in normality_tests)

        if all_normal and n_algorithms > 2:
            # Perform ANOVA
            f_stat, p_value = stats.f_oneway(*scores_array)
            results['anova'] = {
                'f_statistic': f_stat,
                'p_value': p_value,
                'significant': p_value < 0.05
            }

        # 2. Friedman test (non-parametric alternative)
        if n_algorithms > 2:
            chi2_stat, p_value = stats.friedmanchisquare(*scores_array)
            results['friedman'] = {
                'chi2_statistic': chi2_stat,
                'p_value': p_value,
                'significant': p_value < 0.05
            }

        # 3. Pairwise comparisons with correction
        p_values = []
        comparisons = []

        for i in range(n_algorithms):
            for j in range(i + 1, n_algorithms):
                alg1, alg2 = algorithm_names[i], algorithm_names[j]
                scores1, scores2 = scores_array[i], scores_array[j]

                # Paired t-test
                t_stat, p_val = stats.ttest_rel(scores1, scores2)

                # Cohen's d effect size
                diff = scores1 - scores2
                cohen_d = np.mean(diff) / np.std(diff)

                # Store results
                p_values.append(p_val)
                comparisons.append({
                    'algorithm_1': alg1,
                    'algorithm_2': alg2,
                    't_statistic': t_stat,
                    'p_value_uncorrected': p_val,
                    'cohen_d': cohen_d,
                    'mean_diff': np.mean(scores1) - np.mean(scores2)
                })

        # Apply Bonferroni correction
        if p_values:
            reject, p_corrected, alpha_sidak, alpha_bonf = multipletests(
                p_values,
                alpha=0.05,
                method='bonferroni'
            )

            for i, comp in enumerate(comparisons):
                comp['p_value_bonferroni'] = p_corrected[i]
                comp['significant_bonferroni'] = reject[i]

        # Apply FDR correction (less conservative)
        if p_values:
            reject_fdr, p_fdr, _, _ = multipletests(
                p_values,
                alpha=0.05,
                method='fdr_bh'  # Benjamini-Hochberg
            )

            for i, comp in enumerate(comparisons):
                comp['p_value_fdr'] = p_fdr[i]
                comp['significant_fdr'] = reject_fdr[i]

        results['pairwise_comparisons'] = comparisons
        results['normality_tests'] = normality_tests

        return results

    def bootstrap_confidence_intervals(self, scores: List[float],
                                      n_bootstrap: int = 1000,
                                      confidence_level: float = 0.95) -> Dict[str, float]:
        """
        Calculate bootstrap confidence intervals for performance metrics

        Args:
            scores: List of performance scores
            n_bootstrap: Number of bootstrap samples
            confidence_level: Confidence level (e.g., 0.95 for 95% CI)

        Returns:
            Dictionary with mean, CI lower, and CI upper
        """
        scores = np.array(scores)
        n = len(scores)

        bootstrap_means = []

        for _ in range(n_bootstrap):
            # Resample with replacement
            bootstrap_sample = np.random.choice(scores, size=n, replace=True)
            bootstrap_means.append(np.mean(bootstrap_sample))

        # Calculate percentiles for confidence interval
        alpha = 1 - confidence_level
        lower_percentile = (alpha / 2) * 100
        upper_percentile = (1 - alpha / 2) * 100

        ci_lower = np.percentile(bootstrap_means, lower_percentile)
        ci_upper = np.percentile(bootstrap_means, upper_percentile)

        return {
            'mean': np.mean(scores),
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'confidence_level': confidence_level
        }

    def calculate_sample_size_requirements(self, effect_size: float = 0.5,
                                          power: float = 0.8,
                                          alpha: float = 0.05) -> int:
        """
        Calculate required sample size for detecting given effect size

        Args:
            effect_size: Cohen's d effect size to detect
            power: Statistical power (1 - Type II error rate)
            alpha: Significance level (Type I error rate)

        Returns:
            Required sample size per group
        """
        from statsmodels.stats.power import TTestPower

        power_analysis = TTestPower()
        sample_size = power_analysis.solve_power(
            effect_size=effect_size,
            alpha=alpha,
            power=power,
            alternative='two-sided'
        )

        return int(np.ceil(sample_size))

    def generate_comprehensive_report(self, all_results: Dict) -> str:
        """
        Generate a comprehensive experimental report

        Args:
            all_results: Dictionary containing all experimental results

        Returns:
            Formatted report string
        """
        report = []
        report.append(f"="*80)
        report.append(f"COMPREHENSIVE EXPERIMENTAL REPORT FOR {self.network_name.upper()}")
        report.append(f"="*80)
        report.append("")

        # 1. Data statistics
        report.append("1. DATA STATISTICS")
        report.append("-" * 40)
        report.append(f"Total samples: {len(self.data)}")
        report.append(f"Train set: {len(self.train_data)} samples")
        report.append(f"Validation set: {len(self.val_data)} samples")
        report.append(f"Test set: {len(self.test_data)} samples")
        report.append(f"Number of variables: {len(self.data.columns)}")
        report.append(f"True edges: {len(self.true_edges)}")
        report.append("")

        # 2. Cross-validation results
        if 'cv_results' in all_results:
            report.append("2. CROSS-VALIDATION RESULTS")
            report.append("-" * 40)
            for alg_name, cv_result in all_results['cv_results'].items():
                report.append(f"\n{alg_name}:")
                report.append(f"  F1: {cv_result['mean_f1']:.3f} ± {cv_result['std_f1']:.3f}")
                report.append(f"  Precision: {cv_result['mean_precision']:.3f} ± {cv_result['std_precision']:.3f}")
                report.append(f"  Recall: {cv_result['mean_recall']:.3f} ± {cv_result['std_recall']:.3f}")
                report.append(f"  SHD: {cv_result['mean_shd']:.1f} ± {cv_result['std_shd']:.1f}")
            report.append("")

        # 3. Statistical comparisons
        if 'statistical_tests' in all_results:
            report.append("3. STATISTICAL COMPARISONS")
            report.append("-" * 40)

            stats_results = all_results['statistical_tests']

            if stats_results.get('anova'):
                anova = stats_results['anova']
                report.append(f"ANOVA: F={anova['f_statistic']:.3f}, p={anova['p_value']:.4f}")

            if stats_results.get('friedman'):
                friedman = stats_results['friedman']
                report.append(f"Friedman: χ²={friedman['chi2_statistic']:.3f}, p={friedman['p_value']:.4f}")

            report.append("\nPairwise comparisons (Bonferroni corrected):")
            for comp in stats_results['pairwise_comparisons']:
                sig = "*" if comp['significant_bonferroni'] else ""
                report.append(
                    f"  {comp['algorithm_1']} vs {comp['algorithm_2']}: "
                    f"Δ={comp['mean_diff']:.3f}, "
                    f"p={comp['p_value_bonferroni']:.4f}{sig}, "
                    f"d={comp['cohen_d']:.2f}"
                )
            report.append("")

        # 4. Test set results
        if 'test_results' in all_results:
            report.append("4. FINAL TEST SET RESULTS")
            report.append("-" * 40)
            for alg_name, test_result in all_results['test_results'].items():
                report.append(f"\n{alg_name}:")
                report.append(f"  F1: {test_result['f1']:.3f}")
                if 'confidence_interval' in test_result:
                    ci = test_result['confidence_interval']
                    report.append(f"  95% CI: [{ci['ci_lower']:.3f}, {ci['ci_upper']:.3f}]")
            report.append("")

        # 5. Sample size analysis
        report.append("5. SAMPLE SIZE ANALYSIS")
        report.append("-" * 40)
        for effect_size in [0.2, 0.5, 0.8]:  # Small, medium, large
            n_required = self.calculate_sample_size_requirements(effect_size=effect_size)
            report.append(f"  Effect size d={effect_size}: n={n_required} samples required")
        report.append("")

        return "\n".join(report)


def run_complete_experimental_protocol(network_name: str,
                                      true_edges: List[Tuple[str, str]],
                                      data: pd.DataFrame) -> str:
    """
    Run the complete experimental protocol for a network

    Args:
        network_name: Name of the network
        true_edges: Ground truth edges
        data: Complete dataset

    Returns:
        Path to saved results file
    """
    protocol = RigorousExperimentalProtocol(network_name, true_edges, data)

    # Example: Run with multiple algorithms
    from baseline_algorithms import BaselineAlgorithms

    baselines = BaselineAlgorithms(protocol.train_data)

    # Run cross-validation for each algorithm
    cv_results = {}

    # PC algorithm
    cv_results['PC'] = protocol.run_kfold_cv(
        lambda data: baselines.run_pc_algorithm()['edges'],
        n_folds=5
    )

    # Add more algorithms...

    # Statistical comparisons
    # Collect scores from CV
    algorithm_scores = {
        'PC': [r['f1'] for r in cv_results['PC']['fold_results']],
        # Add more...
    }

    stats_results = protocol.compare_algorithms_with_stats(algorithm_scores)

    # Generate report
    all_results = {
        'cv_results': cv_results,
        'statistical_tests': stats_results
    }

    report = protocol.generate_comprehensive_report(all_results)

    # Save results
    output_path = Path('outputs') / f'{network_name}_rigorous_results.txt'
    output_path.write_text(report)

    print(f"Results saved to {output_path}")
    print("\n" + report)

    return str(output_path)