"""
Pipelines module for Multi-Modal Misinformation Detection System.
"""

from .text_pipeline import TextPipeline
from .image_pipeline import ImagePipeline
from .video_pipeline import VideoPipeline

__all__ = ["TextPipeline", "ImagePipeline", "VideoPipeline"]
