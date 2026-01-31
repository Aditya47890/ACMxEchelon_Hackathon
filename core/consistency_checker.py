"""
Consistency Checker for cross-modal analysis.

Author: Misinformation Detection Team
Version: 1.0.0
"""

from typing import Dict, List, Tuple
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class ConsistencyResult:
    """Result of consistency check."""
    overall_score: float
    level: str
    semantic_score: float
    entity_score: float
    details: List[str]


class ConsistencyChecker:
    """Multi-level consistency checker for cross-modal content."""
    
    def __init__(
        self,
        semantic_threshold: float = 0.15,
        caption_threshold: float = 0.30
    ):
        self.semantic_threshold = semantic_threshold
        self.caption_threshold = caption_threshold
    
    def check_all(
        self,
        user_caption: str,
        generated_caption: str,
        clip_score: float,
        entities: Dict
    ) -> ConsistencyResult:
        """Perform all consistency checks."""
        details = []
        
        semantic = self._check_semantic(clip_score)
        details.append(semantic["detail"])
        
        caption = self._check_caption_similarity(user_caption, generated_caption)
        details.append(caption["detail"])
        
        entity = self._check_entity_consistency(entities)
        if entity["detail"]:
            details.append(entity["detail"])
        
        overall = (semantic["score"] + caption["score"] + entity["score"]) / 3
        level = self._score_to_level(overall)
        
        return ConsistencyResult(
            overall_score=overall,
            level=level,
            semantic_score=semantic["score"],
            entity_score=entity["score"],
            details=[d for d in details if d]
        )
    
    def _check_semantic(self, clip_score: float) -> Dict:
        """Check semantic alignment using CLIP score."""
        if clip_score < self.semantic_threshold:
            return {
                "score": clip_score,
                "level": "strong_mismatch",
                "detail": f"Strong semantic mismatch (CLIP: {clip_score:.3f})"
            }
        elif clip_score < 0.25:
            return {
                "score": clip_score,
                "level": "moderate_mismatch",
                "detail": f"Moderate semantic mismatch (CLIP: {clip_score:.3f})"
            }
        return {
            "score": clip_score,
            "level": "consistent",
            "detail": f"Semantic alignment acceptable (CLIP: {clip_score:.3f})"
        }
    
    def _check_caption_similarity(self, user: str, generated: str) -> Dict:
        """Check similarity between user and generated captions."""
        user_words = set(user.lower().split())
        gen_words = set(generated.lower().split())
        
        if not user_words or not gen_words:
            return {"score": 0.5, "detail": "Unable to compare captions"}
        
        intersection = user_words.intersection(gen_words)
        union = user_words.union(gen_words)
        jaccard = len(intersection) / len(union) if union else 0
        
        if jaccard < self.caption_threshold:
            return {
                "score": jaccard,
                "detail": f"Low caption overlap (Jaccard: {jaccard:.2f})"
            }
        return {
            "score": jaccard,
            "detail": f"Caption similarity acceptable (Jaccard: {jaccard:.2f})"
        }
    
    def _check_entity_consistency(self, entities: Dict) -> Dict:
        """Check entity-level consistency."""
        if not entities:
            return {"score": 0.8, "detail": ""}
        
        contradictions = entities.get("contradictions", [])
        if contradictions:
            return {
                "score": 0.2,
                "detail": f"Entity contradictions found: {', '.join(contradictions)}"
            }
        return {"score": 0.9, "detail": ""}
    
    def _score_to_level(self, score: float) -> str:
        """Convert score to level."""
        if score < 0.3:
            return "inconsistent"
        elif score < 0.6:
            return "suspicious"
        return "consistent"
