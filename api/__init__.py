"""
API module for Multi-Modal Misinformation Detection System.
"""

from .main import app, analyze_image, analyze_video, health_check
from .schemas import AnalysisRequest, AnalysisResponse

__all__ = [
    "app", "analyze_image", "analyze_video", "health_check",
    "AnalysisRequest", "AnalysisResponse"
]
