"""
Evaluation module for Multi-Modal Misinformation Detection System.
"""

from .evaluate import Evaluator, run_evaluation
from .metrics_calculator import EvaluationMetrics
from .report_generator import ReportGenerator

__all__ = ["Evaluator", "run_evaluation", "EvaluationMetrics", "ReportGenerator"]
