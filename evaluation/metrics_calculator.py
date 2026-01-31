"""
Evaluation metrics calculator.

Author: Misinformation Detection Team
Version: 1.0.0
"""

from typing import Dict, List
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report


class EvaluationMetrics:
    """Calculator for evaluation metrics."""
    
    LABELS = ["REAL", "FAKE", "MISLEADING"]
    
    @staticmethod
    def calculate_all(predictions: List[str], truths: List[str]) -> Dict:
        """Calculate all metrics."""
        cm = confusion_matrix(truths, predictions, labels=EvaluationMetrics.LABELS)
        report = classification_report(
            truths, predictions,
            labels=EvaluationMetrics.LABELS,
            output_dict=True,
            zero_division=0
        )
        
        return {
            "confusion_matrix": cm.tolist(),
            "classification_report": report,
            "accuracy": report.get("accuracy", 0),
            "macro_f1": report.get("macro avg", {}).get("f1-score", 0),
            "per_class": {
                label: report.get(label, {})
                for label in EvaluationMetrics.LABELS
            }
        }
    
    @staticmethod
    def calculate_robustness_score(clean_acc: float, noisy_accs: List[float]) -> float:
        """Calculate robustness score."""
        avg_noisy = np.mean(noisy_accs)
        degradation = clean_acc - avg_noisy
        robustness = 1 - min(degradation, 1)
        return max(0, robustness)
