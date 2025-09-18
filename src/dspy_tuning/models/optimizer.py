"""
DSPy Optimizers Module

This module contains various optimization strategies for automatically improving
DSPy modules through prompt tuning, example selection, and instruction optimization.

Optimizer Types:
- Basic optimizers using few-shot learning
- Advanced optimizers with multi-metric optimization
- Custom domain-specific optimizers
- Evaluation-driven optimization strategies

Author: DSPy Tuning Project
License: MIT
"""

import dspy
import numpy as np
from typing import List, Dict, Any, Callable, Optional
from ..utils.evaluation import calculate_accuracy, calculate_f1_score


class BaseOptimizer:
    """
    Base class for all DSPy optimizers.

    Provides a standard interface for optimization classes, including metrics,
    evaluation routines, and optimization history.
    """

    def __init__(
        self,
        metric: Callable = None,
        max_demos: int = 16,
        max_rounds: int = 3,
        verbose: bool = True,
    ):
        """
        Initialize the base optimizer.

        Args:
            metric: Function to evaluate module performance.
            max_demos: Maximum number of few-shot demonstrations.
            max_rounds: Maximum number of optimization rounds.
            verbose: Whether to print progress information.
        """
        self.metric = metric or self._default_metric
        self.max_demos = max_demos
        self.max_rounds = max_rounds
        self.verbose = verbose
        self.optimization_history: List[Dict[str, Any]] = []

    def _default_metric(
        self, example: dspy.Example, prediction: dspy.Prediction, trace=None
    ) -> float:
        """
        Default metric: simple string matching between expected and predicted outputs.

        Returns:
            float: Score between 0.0 and 1.0.
        """
        for field in example.__dict__:
            if field.startswith("_"):
                continue
            if hasattr(prediction, field):
                expected = str(getattr(example, field)).lower().strip()
                actual = str(getattr(prediction, field)).lower().strip()
                if expected == actual:
                    return 1.0
                if expected in actual or actual in expected:
                    return 0.5
        return 0.0

    def optimize(
        self, module: dspy.Module, trainset: List[dspy.Example], valset: List[dspy.Example] = None
    ) -> dspy.Module:
        """Abstract method for optimizing a module. Must be implemented by subclasses."""
        raise NotImplementedError("Subclasses must implement optimize()")

    def evaluate(self, module: dspy.Module, dataset: List[dspy.Example]) -> Dict[str, float]:
        """
        Evaluate a module's performance on a dataset.

        Returns:
            dict: Dictionary of evaluation metrics.
        """
        scores = []
        for example in dataset:
            try:
                input_fields = {
                    f: v for f, v in example.__dict__.items()
                    if not f.startswith("_") and f in module.signature.input_fields
                }
                prediction = module(**input_fields)
                score = self.metric(example, prediction)
                scores.append(score)
            except Exception as e:
                if self.verbose:
                    print(f"Evaluation error: {e}")
                scores.append(0.0)

        return {
            "accuracy": float(np.mean(scores)) if scores else 0.0,
            "total_examples": len(dataset),
            "successful_predictions": sum(s > 0 for s in scores),
            "average_score": float(np.mean(scores)) if scores else 0.0,
            "std_score": float(np.std(scores)) if scores else 0.0,
        }


class BasicOptimizer(BaseOptimizer):
    """
    Basic optimizer using BootstrapFewShot.

    Selects a set of effective demonstrations from the training set
    to improve module performance via few-shot learning.
    """

    def __init__(
        self,
        metric: Callable = None,
        max_bootstrapped_demos: int = 4,
        max_labeled_demos: int = 16,
        max_rounds: int = 1,
        verbose: bool = True,
    ):
        super().__init__(metric, max_labeled_demos, max_rounds, verbose)
        self.max_bootstrapped_demos = max_bootstrapped_demos
        self.max_labeled_demos = max_labeled_demos

    def optimize(
        self, module: dspy.Module, trainset: List[dspy.Example], valset: List[dspy.Example] = None
    ) -> dspy.Module:
        if self.verbose:
            print("Optimizing with BootstrapFewShot...")
            print(f"Training set size: {len(trainset)}")

        optimizer = dspy.BootstrapFewShot(
            metric=self.metric,
            max_bootstrapped_demos=self.max_bootstrapped_demos,
            max_labeled_demos=self.max_labeled_demos,
        )
        optimized_module = optimizer.compile(module, trainset=trainset)

        if valset:
            val_metrics = self.evaluate(optimized_module, valset)
            if self.verbose:
                print(f"Validation accuracy: {val_metrics['accuracy']:.3f}")
        else:
            val_metrics = None

        train_metrics = self.evaluate(optimized_module, trainset[:10])

        self.optimization_history.append({
            "optimizer_type": "BootstrapFewShot",
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
            "num_demos": len(getattr(optimized_module, "demos", [])),
        })
        return optimized_module


class AdvancedOptimizer(BaseOptimizer):
    """
    Advanced optimizer using MIPRO (if available), with fallback to BootstrapFewShot.

    Supports instruction tuning, example selection, and multi-trial optimization.
    """

    def __init__(
        self,
        metric: Callable = None,
        num_candidates: int = 10,
        init_temperature: float = 1.0,
        num_trials: int = 50,
        max_bootstrapped_demos: int = 4,
        verbose: bool = True,
    ):
        super().__init__(metric, verbose=verbose)
        self.num_candidates = num_candidates
        self.init_temperature = init_temperature
        self.num_trials = num_trials
        self.max_bootstrapped_demos = max_bootstrapped_demos

    def optimize(
        self, module: dspy.Module, trainset: List[dspy.Example], valset: List[dspy.Example] = None
    ) -> dspy.Module:
        if not valset:
            split = int(0.8 * len(trainset))
            valset, trainset = trainset[split:], trainset[:split]

        if self.verbose:
            print("Advanced optimization with MIPRO...")

        try:
            optimizer = dspy.MIPRO(
                metric=self.metric,
                num_candidates=self.num_candidates,
                init_temperature=self.init_temperature,
            )
            optimized_module = optimizer.compile(
                module, trainset=trainset, valset=valset, num_trials=self.num_trials
            )
        except (AttributeError, ImportError):
            if self.verbose:
                print("MIPRO unavailable, falling back to BootstrapFewShot...")
            optimizer = dspy.BootstrapFewShot(
                metric=self.metric, max_bootstrapped_demos=self.max_bootstrapped_demos
            )
            optimized_module = optimizer.compile(module, trainset=trainset)

        val_metrics = self.evaluate(optimized_module, valset)
        train_metrics = self.evaluate(optimized_module, trainset[:10])

        self.optimization_history.append({
            "optimizer_type": "MIPRO",
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
            "num_candidates": self.num_candidates,
            "num_trials": self.num_trials,
        })
        return optimized_module


class MultiMetricOptimizer(BaseOptimizer):
    """
    Multi-metric optimizer combining multiple evaluation functions.

    Supports strategies such as weighted combination or ensembling.
    """

    def __init__(
        self,
        metrics: Dict[str, Callable],
        weights: Dict[str, float] = None,
        optimization_strategy: str = "bootstrap",
        verbose: bool = True,
    ):
        combined_metric = self._make_combined_metric(metrics, weights)
        super().__init__(metric=combined_metric, verbose=verbose)
        self.metrics = metrics
        self.weights = weights or {k: 1.0 / len(metrics) for k in metrics}
        total = sum(self.weights.values())
        self.weights = {k: v / total for k, v in self.weights.items()}
        self.optimization_strategy = optimization_strategy

    def _make_combined_metric(self, metrics: Dict[str, Callable], weights: Dict[str, float]) -> Callable:
        """Return a function that combines multiple metrics with weights."""
        weights = weights or {k: 1.0 / len(metrics) for k in metrics}

        def combined(example, prediction, trace=None) -> float:
            score = 0.0
            total = 0.0
            for name, func in metrics.items():
                try:
                    s = func(example, prediction, trace)
                    w = weights.get(name, 0.0)
                    score += s * w
                    total += w
                except Exception as e:
                    if self.verbose:
                        print(f"Metric {name} failed: {e}")
            return score / total if total > 0 else 0.0

        return combined

    def optimize(
        self, module: dspy.Module, trainset: List[dspy.Example], valset: List[dspy.Example] = None
    ) -> dspy.Module:
        if self.verbose:
            print(f"Multi-metric optimization with {len(self.metrics)} metrics...")

        if self.optimization_strategy == "bootstrap":
            optimizer = dspy.BootstrapFewShot(metric=self.metric, max_bootstrapped_demos=4)
            optimized_module = optimizer.compile(module, trainset=trainset)
        else:
            raise ValueError(f"Unknown strategy: {self.optimization_strategy}")

        if valset:
            scores = self._evaluate_individual_metrics(optimized_module, valset)
            if self.verbose:
                for k, v in scores.items():
                    print(f"{k}: {v:.3f}")

        return optimized_module

    def _evaluate_individual_metrics(self, module, dataset: List[dspy.Example]) -> Dict[str, float]:
        """Evaluate module on each metric separately."""
        results = {k: [] for k in self.metrics}
        for example in dataset:
            try:
                inputs = {
                    f: v for f, v in example.__dict__.items()
                    if not f.startswith("_") and f in module.signature.input_fields
                }
                prediction = module(**inputs)
                for name, func in self.metrics.items():
                    try:
                        results[name].append(func(example, prediction))
                    except Exception:
                        results[name].append(0.0)
            except Exception:
                for name in results:
                    results[name].append(0.0)
        return {k: float(np.mean(v)) for k, v in results.items()}


class CustomOptimizer(BaseOptimizer):
    """
    Customizable optimizer for domain-specific optimization logic.

    Accepts a user-defined optimization function and optional pre/post-processing.
    """

    def __init__(
        self,
        optimization_function: Callable,
        metric: Callable = None,
        preprocessing_function: Callable = None,
        postprocessing_function: Callable = None,
        verbose: bool = True,
    ):
        """
        Initialize the custom optimizer.

        Args:
            optimization_function: Function implementing optimization logic.
            metric: Evaluation metric function.
            preprocessing_function: Optional preprocessing before optimization.
            postprocessing_function: Optional postprocessing after optimization.
            verbose: Whether to print progress.
        """
        super().__init__(metric, verbose=verbose)
        self.optimization_function = optimization_function
        self.preprocessing_function = preprocessing_function
        self.postprocessing_function = postprocessing_function

    def optimize(
        self, module: dspy.Module, trainset: List[dspy.Example], valset: List[dspy.Example] = None
    ) -> dspy.Module:
        """Run custom optimization logic."""
        if self.preprocessing_function:
            trainset, valset = self.preprocessing_function(trainset, valset)

        optimized = self.optimization_function(module, trainset, valset)

        if self.postprocessing_function:
            optimized = self.postprocessing_function(optimized)

        return optimized
