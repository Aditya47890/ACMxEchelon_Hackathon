"""
Metrics calculation utilities for evaluation.

Author: Misinformation Detection Team
Version: 1.0.0
"""

import numpy as np
from typing import Dict, List, Tuple
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
import logging

logger = logging.getLogger(__name__)


class MetricsCalculator:
    """Calculator for evaluation metrics."""
    
    LABELS = ["REAL", "FAKE", "MISLEADING"]
    
    def __init__(self):
        self.predictions = []
        self.ground_truth = []
    
    def add_result(self, prediction: str, truth: str):
        """Add a single prediction result."""
        self.predictions.append(prediction)
        self.ground_truth.append(truth)
    
    def add_batch(self, predictions: List[str], truths: List[str]):
        """Add batch of predictions."""
        self.predictions.extend(predictions)
        self.ground_truth.extend(truths)
    
    def calculate_all(self) -> Dict:
        """Calculate all metrics."""
        if not self.predictions:
            return {"error": "No predictions to evaluate"}
        
        return {
            "accuracy": self.calculate_accuracy(),
            "precision": self.calculate_precision(),
            "recall": self.calculate_recall(),
            "f1_score": self.calculate_f1(),
            "confusion_matrix": self.get_confusion_matrix(),
            "per_class": self.get_per_class_metrics(),
            "sample_count": len(self.predictions)
        }
    
    def calculate_accuracy(self) -> float:
        """Calculate overall accuracy."""
        return accuracy_score(self.ground_truth, self.predictions)
    
    def calculate_precision(self) -> float:
        """Calculate macro precision."""
        return precision_score(
            self.ground_truth, self.predictions,
            average='macro', zero_division=0
        )
    
    def calculate_recall(self) -> float:
        """Calculate macro recall."""
        return recall_score(
            self.ground_truth, self.predictions,
            average='macro', zero_division=0
        )
    
    def calculate_f1(self) -> float:
        """Calculate macro F1 score."""
        return f1_score(
            self.ground_truth, self.predictions,
            average='macro', zero_division=0
        )
    
    def get_confusion_matrix(self) -> List[List[int]]:
        """Get confusion matrix."""
        labels = sorted(set(self.ground_truth + self.predictions))
        cm = confusion_matrix(self.ground_truth, self.predictions, labels=labels)
        return cm.tolist()
    
    def get_per_class_metrics(self) -> Dict:
        """Get metrics for each class."""
        labels = sorted(set(self.ground_truth + self.predictions))
        per_class = {}
        
        for label in labels:
            y_true_binary = [1 if gt == label else 0 for gt in self.ground_truth]
            y_pred_binary = [1 if pred == label else 0 for pred in self.predictions]
            
            per_class[label] = {
                "precision": precision_score(y_true_binary, y_pred_binary, zero_division=0),
                "recall": recall_score(y_true_binary, y_pred_binary, zero_division=0),
                "f1": f1_score(y_true_binary, y_pred_binary, zero_division=0),
                "support": sum(y_true_binary)
            }
        
        return per_class
    
    def calculate_robustness(
        self,
        clean_results: List[str],
        noisy_results: List[str]
    ) -> Dict:
        """Calculate robustness metrics."""
        matches = sum(1 for c, n in zip(clean_results, noisy_results) if c == n)
        consistency = matches / len(clean_results) if clean_results else 0
        
        return {
            "consistency_score": consistency,
            "changed_predictions": len(clean_results) - matches,
            "total_samples": len(clean_results)
        }
    
    def reset(self):
        """Reset stored predictions."""
        self.predictions = []
        self.ground_truth = []
