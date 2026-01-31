"""
Evidence Extractor for multi-modal content analysis.

Author: Misinformation Detection Team
Version: 1.0.0
"""

from PIL import Image
from typing import Dict, List, Optional, Union
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class Evidence:
    """Container for extracted evidence."""
    image_caption: str
    clip_score: float
    consistency_level: str
    ai_detection: Dict
    deepfake_detection: Dict
    text_detection: Dict
    context_match: Dict
    modality_scores: Dict


class EvidenceExtractor:
    """Extracts evidence from multi-modal content."""
    
    def __init__(self, models: Dict = None):
        """Initialize with model references."""
        self.models = models or {}
        self._initialized = False
    
    def initialize_models(self):
        """Lazy initialization of models."""
        if self._initialized:
            return
        
        try:
            from models import (
                ImageCaptioner, CrossModalConsistencyChecker,
                AIImageDetector, DeepfakeDetector, TextAIDetector
            )
            
            if 'captioner' not in self.models:
                self.models['captioner'] = ImageCaptioner()
            if 'clip' not in self.models:
                self.models['clip'] = CrossModalConsistencyChecker()
            if 'ai_detector' not in self.models:
                self.models['ai_detector'] = AIImageDetector()
            if 'deepfake' not in self.models:
                self.models['deepfake'] = DeepfakeDetector()
            if 'text_detector' not in self.models:
                self.models['text_detector'] = TextAIDetector()
            
            self._initialized = True
            logger.info("Evidence extraction models initialized")
        except Exception as e:
            logger.error(f"Failed to initialize models: {e}")
            raise
    
    def extract_image_evidence(
        self,
        image: Image.Image,
        caption: str
    ) -> Evidence:
        """Extract evidence from image and caption."""
        self.initialize_models()
        
        generated_caption = self.models['captioner'].generate_caption(image)
        clip_score, consistency = self.models['clip'].check_consistency(image, caption)
        ai_result = self.models['ai_detector'].detect(image)
        text_result = self.models['text_detector'].detect(caption)
        
        modality_scores = self._calculate_modality_scores(
            clip_score, ai_result, text_result, None
        )
        
        return Evidence(
            image_caption=generated_caption,
            clip_score=clip_score,
            consistency_level=consistency,
            ai_detection=ai_result,
            deepfake_detection={},
            text_detection=text_result,
            context_match={},
            modality_scores=modality_scores
        )
    
    def extract_video_evidence(
        self,
        frames: List[Image.Image],
        caption: str
    ) -> Evidence:
        """Extract evidence from video frames and caption."""
        self.initialize_models()
        
        first_frame = frames[0] if frames else None
        generated_caption = ""
        if first_frame:
            generated_caption = self.models['captioner'].generate_caption(first_frame)
        
        clip_scores = []
        for frame in frames:
            score, _ = self.models['clip'].check_consistency(frame, caption)
            clip_scores.append(score)
        
        avg_clip = sum(clip_scores) / len(clip_scores) if clip_scores else 0.5
        consistency = self._score_to_level(avg_clip)
        
        ai_results = self.models['ai_detector'].analyze_frame_sequence(frames)
        deepfake_results = self.models['deepfake'].analyze_video_frames(frames)
        text_result = self.models['text_detector'].detect(caption)
        
        modality_scores = self._calculate_modality_scores(
            avg_clip, ai_results, text_result, deepfake_results
        )
        
        return Evidence(
            image_caption=generated_caption,
            clip_score=avg_clip,
            consistency_level=consistency,
            ai_detection=ai_results,
            deepfake_detection=deepfake_results,
            text_detection=text_result,
            context_match={},
            modality_scores=modality_scores
        )
    
    def _score_to_level(self, score: float) -> str:
        """Convert score to consistency level."""
        if score < 0.15:
            return "strong_mismatch"
        elif score < 0.25:
            return "moderate_mismatch"
        return "consistent"
    
    def _calculate_modality_scores(
        self,
        clip_score: float,
        ai_result: Dict,
        text_result: Dict,
        deepfake_result: Optional[Dict]
    ) -> Dict:
        """Calculate trust scores per modality."""
        ai_prob = ai_result.get('ai_probability', 0) if isinstance(ai_result, dict) else 0
        text_prob = text_result.get('ai_probability', 0) if isinstance(text_result, dict) else 0
        
        scores = {
            "image_trust": 1 - ai_prob,
            "text_trust": 1 - text_prob,
            "cross_modal_trust": clip_score,
            "context_trust": 0.8
        }
        
        if deepfake_result:
            df_prob = deepfake_result.get('average_deepfake_probability', 0)
            scores["video_trust"] = 1 - df_prob
        
        return scores
