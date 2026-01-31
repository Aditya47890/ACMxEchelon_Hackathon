"""
Core module for Multi-Modal Misinformation Detection System.
"""

from .evidence_extractor import EvidenceExtractor
from .consistency_checker import ConsistencyChecker
from .context_analyzer import ContextAnalyzer
from .reasoning import ReasoningEngine

__all__ = [
    "EvidenceExtractor",
    "ConsistencyChecker",
    "ContextAnalyzer",
    "ReasoningEngine"
]
