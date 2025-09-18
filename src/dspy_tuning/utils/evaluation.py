"""
Evaluation Utilities for DSPy Tuning

This module provides evaluation functions and metrics for DSPy modules.
"""

import dspy
from typing import List, Dict, Any
import numpy as np


def calculate_accuracy(predictions: List[dspy.Prediction], 
                      ground_truth: List[dspy.Example],
                      field_name: str = 'sentiment') -> float:
    """Calculate accuracy for a field across predictions and ground truth."""
    if len(predictions) != len(ground_truth):
        raise ValueError("Predictions and ground truth must have same length")
    
    correct = 0
    total = 0
    
    for pred, truth in zip(predictions, ground_truth):
        if hasattr(pred, field_name) and hasattr(truth, field_name):
            pred_value = str(getattr(pred, field_name)).lower().strip()
            truth_value = str(getattr(truth, field_name)).lower().strip()
            
            if pred_value == truth_value:
                correct += 1
            total += 1
    
    return correct / total if total > 0 else 0.0


def calculate_f1_score(predictions: List[dspy.Prediction],
                      ground_truth: List[dspy.Example],
                      field_name: str = 'sentiment') -> float:
    """Calculate F1 score for a field."""
    if len(predictions) != len(ground_truth):
        raise ValueError("Predictions and ground truth must have same length")
    
    # Simple F1 calculation for binary classification
    tp = fp = fn = 0
    
    for pred, truth in zip(predictions, ground_truth):
        if hasattr(pred, field_name) and hasattr(truth, field_name):
            pred_value = str(getattr(pred, field_name)).lower().strip()
            truth_value = str(getattr(truth, field_name)).lower().strip()
            
            if pred_value == "positive" and truth_value == "positive":
                tp += 1
            elif pred_value == "positive" and truth_value != "positive":
                fp += 1
            elif pred_value != "positive" and truth_value == "positive":
                fn += 1
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    
    return 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0


def create_evaluation_report(predictions: List[dspy.Prediction],
                           ground_truth: List[dspy.Example],
                           field_name: str = 'sentiment') -> Dict[str, Any]:
    """Create a comprehensive evaluation report."""
    return {
        'total_examples': len(predictions),
        'accuracy': calculate_accuracy(predictions, ground_truth, field_name),
        'f1_score': calculate_f1_score(predictions, ground_truth, field_name)
    }
