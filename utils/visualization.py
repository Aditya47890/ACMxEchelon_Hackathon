"""
Visualization utilities for evidence display.

Author: Misinformation Detection Team
Version: 1.0.0
"""

import io
import base64
from PIL import Image
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class Visualizer:
    """Visualization utilities for evidence display."""
    
    @staticmethod
    def create_confidence_bar(score: float, width: int = 20) -> str:
        """Create ASCII confidence bar."""
        filled = int(score * width)
        empty = width - filled
        return f"{'█' * filled}{'░' * empty} {score:.0%}"
    
    @staticmethod
    def create_verdict_badge(verdict: str, confidence: float) -> Dict:
        """Create verdict badge data."""
        colors = {
            "REAL": {"bg": "#10b981", "text": "white"},
            "FAKE": {"bg": "#ef4444", "text": "white"},
            "MISLEADING": {"bg": "#f59e0b", "text": "black"}
        }
        color = colors.get(verdict, {"bg": "#6b7280", "text": "white"})
        return {
            "verdict": verdict,
            "confidence": confidence,
            "color": color["bg"],
            "text_color": color["text"]
        }
    
    @staticmethod
    def create_timeline_data(frame_results: List[Dict]) -> List[Dict]:
        """Create data for video timeline visualization."""
        timeline = []
        for i, result in enumerate(frame_results):
            timeline.append({
                "frame": i,
                "timestamp": result.get("timestamp", i * 2),
                "ai_score": result.get("ai_probability", 0),
                "deepfake_score": result.get("deepfake_probability", 0),
                "clip_score": result.get("clip_score", 0.5),
                "suspicious": (
                    result.get("ai_probability", 0) > 0.7 or
                    result.get("deepfake_probability", 0) > 0.6
                )
            })
        return timeline
    
    @staticmethod
    def image_to_base64(image: Image.Image) -> str:
        """Convert PIL Image to base64 string."""
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode()
    
    @staticmethod
    def create_heatmap_overlay(
        image: Image.Image,
        attention_map: np.ndarray,
        alpha: float = 0.5
    ) -> Image.Image:
        """Create heatmap overlay on image."""
        attention_resized = np.array(
            Image.fromarray((attention_map * 255).astype(np.uint8))
            .resize(image.size, Image.Resampling.BILINEAR)
        )
        
        heatmap = np.zeros((*attention_resized.shape, 3), dtype=np.uint8)
        heatmap[:, :, 0] = attention_resized
        heatmap[:, :, 2] = 255 - attention_resized
        
        heatmap_img = Image.fromarray(heatmap)
        return Image.blend(image.convert('RGB'), heatmap_img, alpha)
    
    @staticmethod
    def create_modality_breakdown(scores: Dict) -> List[Dict]:
        """Create modality trust breakdown data."""
        breakdown = []
        for modality, score in scores.items():
            breakdown.append({
                "modality": modality.replace("_", " ").title(),
                "score": score,
                "bar": Visualizer.create_confidence_bar(score),
                "warning": score < 0.5
            })
        return breakdown
    
    @staticmethod
    def generate_suspicion_regions(
        image: Image.Image,
        model_attention: Optional[np.ndarray] = None
    ) -> Dict:
        """Generate suspicion region data for visualization."""
        if model_attention is not None:
            threshold = 0.7
            suspicious_mask = model_attention > threshold
            region_count = np.sum(suspicious_mask)
            return {
                "has_suspicious_regions": region_count > 0,
                "region_count": int(region_count),
                "max_suspicion": float(np.max(model_attention)),
                "suspicious_percentage": float(np.mean(suspicious_mask) * 100)
            }
        
        return {
            "has_suspicious_regions": False,
            "region_count": 0,
            "max_suspicion": 0.0,
            "suspicious_percentage": 0.0
        }
