"""
DSPy Modules Module

This module contains various DSPy module implementations that combine signatures
with different prompting strategies. Modules are the core building blocks that
can be optimized and composed to create complex NLP pipelines.

Module Types:
- Basic predictors for simple tasks
- Chain-of-thought modules for reasoning tasks
- Multi-step modules for complex workflows
- RAG modules for retrieval-augmented generation
- Ensemble predictors for model combination

Author: DSPy Tuning Project
License: MIT
"""

import dspy
from typing import List, Dict, Any, Optional
from .signatures import (
    SentimentAnalysis,
    EmotionDetection,
    TextSummarization,
    QuestionAnswering,
    TopicClassification,
)


class BaseModule(dspy.Module):
    """
    Base class for all DSPy modules in this project.

    Provides common functionality and interface for all module implementations.
    All custom modules should inherit from this class to ensure consistency.

    Attributes:
        signature: The DSPy signature this module implements.
        predictor: The underlying DSPy predictor component.
    """

    def __init__(self, signature: type):
        """
        Initialize the base module.

        Args:
            signature: DSPy signature class defining input/output behavior.
        """
        super().__init__()
        self.signature = signature
        self.predictor = None

    def get_signature_info(self) -> Dict[str, Any]:
        """
        Get information about the module's signature.

        Returns:
            dict: Information about input/output fields and instructions.
        """
        return {
            "name": self.signature.__name__,
            "instructions": getattr(self.signature, "__doc__", ""),
            "input_fields": list(self.signature.input_fields.keys()),
            "output_fields": list(self.signature.output_fields.keys()),
        }


class BasicPredictor(BaseModule):
    """
    Basic prediction module using simple prompting.

    Implements straightforward input-output prediction without reasoning steps.
    Suitable for classification, simple generation, and extraction tasks.

    Example:
        >>> predictor = BasicPredictor(SentimentAnalysis)
        >>> result = predictor("I love this product!")
        >>> print(result.sentiment)
    """

    def __init__(self, signature: type):
        """Initialize the basic predictor with the given signature."""
        super().__init__(signature)
        self.predictor = dspy.Predict(signature)

    def forward(self, **kwargs) -> dspy.Prediction:
        """Make a prediction using the configured signature."""
        return self.predictor(**kwargs)

    def __call__(self, *args, **kwargs) -> dspy.Prediction:
        """Allow direct calling of the module (convenience wrapper)."""
        if len(args) == 1 and not kwargs:
            input_fields = list(self.signature.input_fields.keys())
            if len(input_fields) == 1:
                kwargs[input_fields[0]] = args[0]
        return self.forward(**kwargs)


class ChainOfThoughtPredictor(BaseModule):
    """
    Chain-of-thought prediction module that includes reasoning steps.

    Automatically adds reasoning capabilities to any signature, encouraging
    the model to think step-by-step before producing a final answer.

    Example:
        >>> cot = ChainOfThoughtPredictor(SentimentAnalysis)
        >>> result = cot("The movie was okay, but not great.")
        >>> print(result.reasoning, result.sentiment)
    """

    def __init__(self, signature: type, reasoning_depth: str = "detailed"):
        """
        Initialize the chain-of-thought predictor.

        Args:
            signature: DSPy signature defining the task.
            reasoning_depth: Level of reasoning detail ("brief", "detailed", "comprehensive").
        """
        super().__init__(signature)
        self.reasoning_depth = reasoning_depth
        self.predictor = dspy.ChainOfThought(signature)

    def forward(self, **kwargs) -> dspy.Prediction:
        """Make a prediction with reasoning steps."""
        return self.predictor(**kwargs)

    def __call__(self, *args, **kwargs) -> dspy.Prediction:
        """Allow direct calling of the module (convenience wrapper)."""
        if len(args) == 1 and not kwargs:
            input_fields = list(self.signature.input_fields.keys())
            if len(input_fields) == 1:
                kwargs[input_fields[0]] = args[0]
        return self.forward(**kwargs)

    def get_reasoning_steps(self, prediction: dspy.Prediction) -> Optional[str]:
        """Extract reasoning steps from a prediction result."""
        return getattr(prediction, "reasoning", None)


class MultiStepAnalyzer(BaseModule):
    """
    Multi-step analyzer that combines multiple predictions.

    Orchestrates multiple DSPy predictors to perform complex analysis
    that requires multiple steps or perspectives.

    Example:
        >>> analyzer = MultiStepAnalyzer([SentimentAnalysis, EmotionDetection])
        >>> result = analyzer("I'm frustrated with this delay!")
        >>> print(result.sentiment, result.emotion)
    """

    def __init__(self, signatures: List[type], interaction_mode: str = "independent"):
        """
        Initialize the multi-step analyzer.

        Args:
            signatures: List of DSPy signatures to combine.
            interaction_mode: How steps interact ("independent", "sequential", "feedback").
        """
        super().__init__(signatures[0])
        self.signatures = signatures
        self.interaction_mode = interaction_mode
        self.predictors = {
            sig.__name__: dspy.ChainOfThought(sig) if interaction_mode == "reasoning" else dspy.Predict(sig)
            for sig in signatures
        }

    def forward(self, **kwargs) -> dspy.Prediction:
        """Perform multi-step analysis and return combined results."""
        results, intermediate = {}, {}

        for sig in self.signatures:
            name = sig.__name__
            predictor = self.predictors[name]

            if self.interaction_mode == "sequential" and intermediate:
                inputs = {**kwargs, **intermediate}
            else:
                inputs = kwargs

            filtered = {k: v for k, v in inputs.items() if k in sig.input_fields.keys()}

            try:
                prediction = predictor(**filtered)
                results[name] = prediction
                for field in sig.output_fields.keys():
                    if hasattr(prediction, field):
                        intermediate[field] = getattr(prediction, field)
            except Exception as e:
                results[name] = dspy.Prediction(error=str(e))

        combined = dspy.Prediction()
        for sig in self.signatures:
            for field in sig.output_fields.keys():
                if field in intermediate:
                    setattr(combined, field, intermediate[field])

        combined.analysis_steps = list(results.keys())
        combined.step_results = results
        return combined

    def __call__(self, *args, **kwargs) -> dspy.Prediction:
        """Allow direct calling of the module (convenience wrapper)."""
        if len(args) == 1 and not kwargs:
            input_fields = list(self.signatures[0].input_fields.keys())
            if len(input_fields) == 1:
                kwargs[input_fields[0]] = args[0]
        return self.forward(**kwargs)


class RAGModule(BaseModule):
    """
    Retrieval-Augmented Generation module for knowledge-intensive tasks.

    Combines document retrieval with generation. Useful for QA and
    knowledge-heavy text generation.

    Example:
        >>> rag = RAGModule(QuestionAnswering, retriever=my_retriever)
        >>> result = rag("What causes climate change?")
        >>> print(result.answer, result.sources)
    """

    def __init__(self, signature: type, retriever=None, num_passages: int = 3):
        """
        Initialize the RAG module.

        Args:
            signature: DSPy signature for the generation task.
            retriever: Document retriever (DSPy Retrieve or custom).
            num_passages: Number of passages to retrieve.
        """
        super().__init__(signature)
        self.num_passages = num_passages
        self.retriever = retriever or dspy.Retrieve(k=num_passages)
        self.generator = dspy.ChainOfThought(signature)

    def forward(self, query: str, **kwargs) -> dspy.Prediction:
        """Perform retrieval-augmented generation."""
        retrieval_result = self.retriever(query)
        passages = getattr(retrieval_result, "passages", [])
        context = "\n\n".join(passages[: self.num_passages])

        inputs = kwargs.copy()
        if "context" in self.signature.input_fields:
            inputs["context"] = context
        if "question" in self.signature.input_fields:
            inputs["question"] = query
        if "text" in self.signature.input_fields:
            inputs["text"] = query

        generation = self.generator(**inputs)
        generation.retrieved_passages = passages
        generation.num_retrieved = len(passages)
        generation.retrieval_query = query
        return generation

    def __call__(self, query: str, **kwargs) -> dspy.Prediction:
        """Allow direct calling of the module (convenience wrapper)."""
        return self.forward(query, **kwargs)


class EnsemblePredictor(BaseModule):
    """
    Ensemble predictor combining multiple DSPy modules.

    Runs multiple predictors and aggregates their results, useful for
    reducing variance and improving robustness.

    Example:
        >>> ensemble = EnsemblePredictor([BasicPredictor(SentimentAnalysis),
        ...                               ChainOfThoughtPredictor(SentimentAnalysis)])
        >>> result = ensemble("The service was great but the food was average.")
        >>> print(result.sentiment)
    """

    def __init__(self, modules: List[dspy.Module], aggregation: str = "majority"):
        """
        Initialize the ensemble predictor.

        Args:
            modules: List of DSPy modules to ensemble.
            aggregation: Strategy for combining predictions ("majority", "average", "first").
        """
        super().__init__(modules[0].signature)
        self.modules = modules
        self.aggregation = aggregation

    def forward(self, *args, **kwargs) -> dspy.Prediction:
        """Run all predictors and aggregate their results."""
        predictions = [m(*args, **kwargs) for m in self.modules]

        if self.aggregation == "first":
            return predictions[0]
        if self.aggregation == "average":
            combined = dspy.Prediction()
            numeric_fields = [
                f for f in self.signature.output_fields.keys()
                if isinstance(getattr(predictions[0], f, None), (int, float))
            ]
            for field in numeric_fields:
                values = [getattr(p, field) for p in predictions if hasattr(p, field)]
                setattr(combined, field, sum(values) / len(values))
            return combined
        if self.aggregation == "majority":
            combined = dspy.Prediction()
            for field in self.signature.output_fields.keys():
                values = [getattr(p, field) for p in predictions if hasattr(p, field)]
                if values:
                    combined_value = max(set(values), key=values.count)
                    setattr(combined, field, combined_value)
            return combined

        return predictions[0]

    def __call__(self, *args, **kwargs) -> dspy.Prediction:
        """Allow direct calling of the module (convenience wrapper)."""
        return self.forward(*args, **kwargs)



def create_module(signature: type, module_type: str = "basic", **kwargs):
    """
    Factory function to create different types of DSPy modules.
    
    Args:
        signature: DSPy signature for the module
        module_type: Type of module to create
        **kwargs: Additional arguments for module creation
        
    Returns:
        BaseModule: Created module instance
    """
    module_type = module_type.lower()
    
    if module_type == "basic":
        return BasicPredictor(signature)
    elif module_type == "chain_of_thought" or module_type == "cot":
        return ChainOfThoughtPredictor(signature, **kwargs)
    elif module_type == "multi_step":
        signatures = kwargs.get('signatures', [signature])
        return MultiStepAnalyzer(signatures, **kwargs)
    elif module_type == "adaptive":
        return AdaptivePredictor(signature, **kwargs)
    else:
        # Default to basic
        return BasicPredictor(signature)


class AdaptivePredictor(BaseModule):
    """
    Adaptive predictor that chooses strategy based on input complexity.
    """
    
    def __init__(self, signature: type, complexity_threshold: int = 50):
        super().__init__(signature)
        self.complexity_threshold = complexity_threshold
        self.basic_predictor = BasicPredictor(signature)
        self.cot_predictor = ChainOfThoughtPredictor(signature)
    
    def _assess_complexity(self, text: str) -> Dict[str, Any]:
        """Assess the complexity of input text."""
        return {
            'length': len(text),
            'word_count': len(text.split()),
            'complexity_score': len(text) / 100.0
        }
    
    def _select_strategy(self, complexity: Dict[str, Any]) -> str:
        """Select prediction strategy based on complexity."""
        if complexity['complexity_score'] > 0.5 or complexity['word_count'] > 20:
            return 'chain_of_thought'
        else:
            return 'basic'
    
    def forward(self, **kwargs):
        """Make adaptive prediction by selecting best strategy."""
        # Get input text for complexity assessment
        input_text = ""
        for field in self.signature.input_fields:
            if field in kwargs:
                input_text += str(kwargs[field]) + " "
        
        input_text = input_text.strip()
        
        # Assess complexity and select strategy
        complexity = self._assess_complexity(input_text)
        strategy = self._select_strategy(complexity)
        
        # Make prediction with selected strategy
        if strategy == 'chain_of_thought':
            prediction = self.cot_predictor(**kwargs)
        else:
            prediction = self.basic_predictor(**kwargs)
        
        # Add adaptive metadata
        prediction.strategy_used = strategy
        prediction.complexity_score = complexity['complexity_score']
        
        return prediction
    
    def __call__(self, *args, **kwargs):
        """Allow direct calling of the module."""
        if len(args) == 1 and not kwargs:
            input_fields = list(self.signature.input_fields.keys())
            if len(input_fields) == 1:
                kwargs[input_fields[0]] = args[0]
        return self.forward(**kwargs)
