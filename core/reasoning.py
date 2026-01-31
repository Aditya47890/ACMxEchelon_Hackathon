"""
Main Reasoning Engine for misinformation detection.

Enhanced with ensemble models, metadata analysis, source verification,
multi-language support, and history tracking.

Author: Misinformation Detection Team
Version: 2.0.0
"""

from PIL import Image
from typing import Dict, List, Optional, Union
from dataclasses import dataclass
import logging
import time
from datetime import datetime

logger = logging.getLogger(__name__)


@dataclass
class DetectionResult:
    """Complete detection result."""
    verdict: str
    confidence: float
    evidence: Dict
    explanation: str
    modality_scores: Dict
    counterfactual: str
    frame_analysis: Optional[List[Dict]] = None
    metadata_analysis: Optional[Dict] = None
    source_verification: Optional[Dict] = None
    language_info: Optional[Dict] = None
    analysis_id: Optional[str] = None
    processing_time: Optional[float] = None


class ReasoningEngine:
    """Main reasoning engine for verdict determination."""
    
    VERDICT_REAL = "REAL"
    VERDICT_FAKE = "FAKE"
    VERDICT_MISLEADING = "MISLEADING"
    
    def __init__(self, use_ensemble: bool = True, enable_history: bool = True):
        self.models = {}
        self._initialized = False
        self.use_ensemble = use_ensemble
        self.enable_history = enable_history
        self.database = None
        self.webhook_manager = None
        self.language_support = None
        self.metadata_analyzer = None
        self.source_verifier = None
    
    def initialize(self):
        """Lazy initialization of all components."""
        if self._initialized:
            return
        
        try:
            from models import (
                ImageCaptioner, CrossModalConsistencyChecker,
                DeepfakeDetector, TextAIDetector,
                ExplanationGenerator
            )
            from core.context_analyzer import ContextAnalyzer
            from core.consistency_checker import ConsistencyChecker
            from pipelines import ImagePipeline, VideoPipeline, TextPipeline
            
            # Load AI detector - try ensemble first
            if self.use_ensemble:
                try:
                    from models.ensemble_detector import EnsembleAIDetector
                    self.models['ai_detector'] = EnsembleAIDetector()
                    logger.info("Using ensemble AI detector")
                except Exception as e:
                    logger.warning(f"Ensemble not available, using standard: {e}")
                    from models import AIImageDetector
                    self.models['ai_detector'] = AIImageDetector()
            else:
                from models import AIImageDetector
                self.models['ai_detector'] = AIImageDetector()
            
            self.models['captioner'] = ImageCaptioner()
            self.models['clip'] = CrossModalConsistencyChecker()
            self.models['deepfake'] = DeepfakeDetector()
            self.models['text_detector'] = TextAIDetector()
            self.models['explainer'] = ExplanationGenerator()
            
            self.context_analyzer = ContextAnalyzer()
            self.consistency_checker = ConsistencyChecker()
            self.image_pipeline = ImagePipeline()
            self.video_pipeline = VideoPipeline()
            self.text_pipeline = TextPipeline()
            
            # Initialize new components
            try:
                from utils.metadata_analyzer import MetadataAnalyzer
                self.metadata_analyzer = MetadataAnalyzer()
                logger.info("Metadata analyzer initialized")
            except Exception as e:
                logger.warning(f"Metadata analyzer not available: {e}")
            
            try:
                from utils.source_verifier import SourceVerifier
                self.source_verifier = SourceVerifier()
                logger.info("Source verifier initialized")
            except Exception as e:
                logger.warning(f"Source verifier not available: {e}")
            
            try:
                from utils.language_support import get_language_support
                self.language_support = get_language_support()
                logger.info("Language support initialized")
            except Exception as e:
                logger.warning(f"Language support not available: {e}")
            
            if self.enable_history:
                try:
                    from utils.database import get_database
                    from utils.webhooks import get_webhook_manager
                    self.database = get_database()
                    self.webhook_manager = get_webhook_manager()
                    logger.info("History and webhooks initialized")
                except Exception as e:
                    logger.warning(f"History/webhooks not available: {e}")
            
            self._initialized = True
            logger.info("Reasoning engine initialized with enhanced features")
        except Exception as e:
            logger.error(f"Failed to initialize: {e}")
            raise
    
    def analyze_image(
        self,
        image: Image.Image,
        caption: str,
        enable_defense: bool = False,
        enable_metadata: bool = True,
        enable_source_check: bool = True,
        save_history: bool = True,
        send_webhook: bool = True
    ) -> DetectionResult:
        """Analyze image with caption for misinformation."""
        start_time = time.time()
        self.initialize()
        
        # Generate analysis ID
        from utils.database import AnalysisDatabase
        analysis_id = AnalysisDatabase.generate_id()
        
        # Language detection and translation
        language_info = None
        original_caption = caption
        if self.language_support:
            caption, language_info = self.language_support.translate_for_analysis(caption)
        
        # Process image
        processed = self.image_pipeline.process(image)
        if not processed.is_valid:
            return self._error_result(processed.error_message)
        
        if enable_defense:
            from utils.adversarial_defense import AdversarialDefense
            defense = AdversarialDefense()
            image = defense.defend(processed.image)
        else:
            image = processed.image
        
        text_data = self.text_pipeline.process(caption)
        
        # Core analysis
        generated_caption = self.models['captioner'].generate_caption(image)
        clip_score, clip_level = self.models['clip'].check_consistency(image, caption)
        ai_result = self.models['ai_detector'].detect(image)
        text_result = self.models['text_detector'].detect(caption)
        
        context_result = self.context_analyzer.check_context(
            processed.hash,
            claimed_date=self._extract_date(text_data),
            claimed_location=self._extract_location(text_data)
        )
        
        # Metadata analysis
        metadata_result = None
        if enable_metadata and self.metadata_analyzer:
            try:
                metadata_result = self.metadata_analyzer.analyze(image)
            except Exception as e:
                logger.warning(f"Metadata analysis failed: {e}")
        
        # Source verification
        source_result = None
        if enable_source_check and self.source_verifier:
            try:
                source_result = self.source_verifier.verify(caption)
            except Exception as e:
                logger.warning(f"Source verification failed: {e}")
        
        # Build evidence with enhanced data
        evidence = self._build_evidence(
            caption, generated_caption, clip_score, clip_level,
            ai_result, {}, text_result, context_result,
            metadata_result, source_result
        )
        
        verdict, confidence = self._determine_verdict(
            evidence, metadata_result=metadata_result, source_result=source_result
        )
        modality_scores = self._calculate_modality_scores(evidence)
        
        explanation = self.models['explainer'].generate(evidence)
        counterfactual = self.models['explainer'].generate_counterfactual(evidence)
        
        # Translate explanation back if needed
        if language_info and language_info.get("was_translated") and self.language_support:
            explanation = self.language_support.generate_multilingual_explanation(
                explanation, language_info.get("original_language", "en")
            )
        
        processing_time = time.time() - start_time
        
        result = DetectionResult(
            verdict=verdict,
            confidence=confidence,
            evidence=evidence,
            explanation=explanation,
            modality_scores=modality_scores,
            counterfactual=counterfactual,
            metadata_analysis=metadata_result,
            source_verification=source_result,
            language_info=language_info,
            analysis_id=analysis_id,
            processing_time=processing_time
        )
        
        # Save to history
        if save_history and self.database:
            self._save_to_history(result, "image", original_caption)
        
        # Send webhook
        if send_webhook and self.webhook_manager:
            self._send_webhook(result, "image", original_caption)
        
        return result
    
    def analyze_video(
        self,
        frames: List[Image.Image],
        caption: str,
        enable_defense: bool = False,
        save_history: bool = True,
        send_webhook: bool = True
    ) -> DetectionResult:
        """Analyze video frames with caption."""
        start_time = time.time()
        self.initialize()
        
        from utils.database import AnalysisDatabase
        analysis_id = AnalysisDatabase.generate_id()
        
        # Language handling
        language_info = None
        original_caption = caption
        if self.language_support:
            caption, language_info = self.language_support.translate_for_analysis(caption)
        
        if enable_defense:
            from utils.adversarial_defense import AdversarialDefense
            defense = AdversarialDefense()
            frames = [defense.defend(f) for f in frames]
        
        text_data = self.text_pipeline.process(caption)
        
        first_frame = frames[0] if frames else None
        generated_caption = ""
        if first_frame:
            generated_caption = self.models['captioner'].generate_caption(first_frame)
        
        clip_scores = []
        for frame in frames:
            score, _ = self.models['clip'].check_consistency(frame, caption)
            clip_scores.append(score)
        avg_clip = sum(clip_scores) / len(clip_scores) if clip_scores else 0.5
        clip_level = self._score_to_level(avg_clip)
        
        ai_result = self.models['ai_detector'].analyze_frame_sequence(frames)
        deepfake_result = self.models['deepfake'].analyze_video_frames(frames)
        text_result = self.models['text_detector'].detect(caption)
        
        frame_analysis = []
        for i, (frame, clip_s) in enumerate(zip(frames, clip_scores)):
            ai_res = self.models['ai_detector'].detect(frame)
            df_res = self.models['deepfake'].detect_frame(frame)
            frame_analysis.append({
                "frame_index": i,
                "timestamp": i * 2,
                "clip_score": clip_s,
                "ai_probability": ai_res.get("ai_probability", 0),
                "deepfake_probability": df_res.get("deepfake_probability", 0),
                "suspicious": ai_res.get("is_ai_generated") or df_res.get("is_deepfake")
            })
        
        evidence = self._build_evidence(
            caption, generated_caption, avg_clip, clip_level,
            ai_result, deepfake_result, text_result, {}
        )
        
        verdict, confidence = self._determine_verdict(evidence, is_video=True)
        modality_scores = self._calculate_modality_scores(evidence, is_video=True)
        
        explanation = self.models['explainer'].generate(evidence)
        counterfactual = self.models['explainer'].generate_counterfactual(evidence)
        
        processing_time = time.time() - start_time
        
        result = DetectionResult(
            verdict=verdict,
            confidence=confidence,
            evidence=evidence,
            explanation=explanation,
            modality_scores=modality_scores,
            counterfactual=counterfactual,
            frame_analysis=frame_analysis,
            language_info=language_info,
            analysis_id=analysis_id,
            processing_time=processing_time
        )
        
        if save_history and self.database:
            self._save_to_history(result, "video", original_caption)
        
        if send_webhook and self.webhook_manager:
            self._send_webhook(result, "video", original_caption)
        
        return result
    
    def analyze_batch(
        self,
        items: List[Dict],
        save_history: bool = True
    ) -> List[DetectionResult]:
        """
        Analyze multiple items in batch.
        
        Args:
            items: List of dicts with 'image', 'caption', and optional 'filename'
            save_history: Whether to save to history
            
        Returns:
            List of DetectionResult objects
        """
        self.initialize()
        results = []
        
        from utils.database import AnalysisDatabase
        batch_id = AnalysisDatabase.generate_id()
        
        for item in items:
            try:
                result = self.analyze_image(
                    item['image'],
                    item['caption'],
                    save_history=save_history,
                    send_webhook=False  # Send batch notification instead
                )
                results.append(result)
            except Exception as e:
                logger.error(f"Batch item failed: {e}")
                results.append(self._error_result(str(e)))
        
        # Send batch webhook
        if self.webhook_manager:
            summary = {
                "REAL": sum(1 for r in results if r.verdict == "REAL"),
                "FAKE": sum(1 for r in results if r.verdict == "FAKE"),
                "MISLEADING": sum(1 for r in results if r.verdict == "MISLEADING"),
                "ERROR": sum(1 for r in results if r.verdict == "ERROR")
            }
            self.webhook_manager.send_batch_notification(
                batch_id, len(items), len(results), summary
            )
        
        return results
    
    def _build_evidence(
        self, caption, gen_caption, clip_score, clip_level,
        ai_result, deepfake_result, text_result, context_result,
        metadata_result=None, source_result=None
    ) -> Dict:
        """Build evidence dictionary with enhanced data."""
        evidence = {
            "user_caption": caption,
            "generated_caption": gen_caption,
            "clip_score": clip_score,
            "consistency_level": clip_level,
            "ai_score": ai_result.get("ai_probability", 0) if isinstance(ai_result, dict) else ai_result.get("average_ai_probability", 0),
            "is_ai_generated": ai_result.get("is_ai_generated", False) if isinstance(ai_result, dict) else ai_result.get("is_ai_majority", False),
            "deepfake_score": deepfake_result.get("average_deepfake_probability", 0) if deepfake_result else 0,
            "is_deepfake": deepfake_result.get("is_deepfake", False) if deepfake_result else False,
            "faces_detected": deepfake_result.get("frame_count", 0) if deepfake_result else 0,
            "text_ai_score": text_result.get("ai_probability", 0),
            "is_ai_text": text_result.get("is_ai_generated", False),
            "context_match": context_result.get("match_found", False),
            "is_out_of_context": context_result.get("is_out_of_context", False),
            "original_source": context_result.get("original_source", "N/A"),
            "original_date": context_result.get("original_date", "N/A"),
            "claimed_context": caption[:100],
            "verdict": "",
            "overall_confidence": 0.0
        }
        
        # Add ensemble info if available
        if isinstance(ai_result, dict) and "ensemble_scores" in ai_result:
            evidence["ensemble_used"] = True
            evidence["ensemble_models"] = ai_result.get("models_used", [])
        
        # Add metadata analysis
        if metadata_result:
            evidence["metadata_manipulation_score"] = metadata_result.get("manipulation_score", 0)
            evidence["metadata_is_edited"] = metadata_result.get("is_edited", False)
            evidence["metadata_ai_indicators"] = metadata_result.get("is_likely_ai_generated", False)
        
        # Add source verification
        if source_result:
            evidence["source_verification_status"] = source_result.get("verification_status", "unverified")
            evidence["source_fact_checks_found"] = source_result.get("fact_checks_found", 0)
        
        return evidence
    
    def _determine_verdict(
        self, evidence: Dict, is_video: bool = False,
        metadata_result=None, source_result=None
    ) -> tuple:
        """Determine verdict based on all evidence."""
        scores = {
            "fake": 0.0,
            "misleading": 0.0,
            "real": 0.5
        }
        
        # AI generation detection
        if evidence.get("is_ai_generated"):
            scores["fake"] += 0.4
        else:
            scores["real"] += 0.2
        
        # CLIP consistency
        clip_score = evidence.get("clip_score", 0.5)
        if clip_score < 0.15:
            scores["misleading"] += 0.3
            scores["fake"] += 0.2
        elif clip_score < 0.25:
            scores["misleading"] += 0.15
        else:
            scores["real"] += 0.2
        
        # Out of context
        if evidence.get("is_out_of_context"):
            scores["misleading"] += 0.4
        
        # Deepfake
        if is_video and evidence.get("is_deepfake"):
            scores["fake"] += 0.4
        
        # Metadata analysis boost
        if metadata_result:
            if metadata_result.get("is_likely_ai_generated"):
                scores["fake"] += 0.2
            if metadata_result.get("manipulation_score", 0) > 0.6:
                scores["fake"] += 0.15
        
        # Source verification
        if source_result:
            status = source_result.get("verification_status", "")
            if status == "debunked":
                scores["fake"] += 0.3
                scores["misleading"] += 0.2
            elif status == "disputed":
                scores["misleading"] += 0.2
            elif status == "verified":
                scores["real"] += 0.2
        
        max_score = max(scores.values())
        verdict = max(scores, key=scores.get).upper()
        
        confidence = min(0.95, max_score + 0.3)
        
        evidence["verdict"] = verdict
        evidence["overall_confidence"] = confidence
        
        return verdict, confidence
    
    def _calculate_modality_scores(self, evidence: Dict, is_video: bool = False) -> Dict:
        """Calculate trust scores per modality."""
        scores = {
            "text_trust": 1 - evidence.get("text_ai_score", 0),
            "image_trust": 1 - evidence.get("ai_score", 0),
            "cross_modal_trust": evidence.get("clip_score", 0.5),
            "context_trust": 0.9 if not evidence.get("is_out_of_context") else 0.2
        }
        
        # Add metadata trust
        if evidence.get("metadata_manipulation_score") is not None:
            scores["metadata_trust"] = 1 - evidence.get("metadata_manipulation_score", 0)
        
        # Add source trust
        if evidence.get("source_verification_status"):
            status = evidence.get("source_verification_status")
            if status == "verified":
                scores["source_trust"] = 0.9
            elif status == "debunked":
                scores["source_trust"] = 0.1
            elif status == "disputed":
                scores["source_trust"] = 0.4
            else:
                scores["source_trust"] = 0.5
        
        if is_video:
            scores["video_trust"] = 1 - evidence.get("deepfake_score", 0)
        
        return scores
    
    def _save_to_history(self, result: DetectionResult, media_type: str, caption: str):
        """Save result to history database."""
        try:
            from utils.database import AnalysisRecord
            record = AnalysisRecord(
                id=result.analysis_id,
                timestamp=datetime.now().isoformat(),
                media_type=media_type,
                caption=caption,
                verdict=result.verdict,
                confidence=result.confidence,
                explanation=result.explanation,
                evidence=result.evidence,
                modality_scores=result.modality_scores,
                processing_time=result.processing_time,
                language=result.language_info.get("original_language") if result.language_info else None
            )
            self.database.save_analysis(record)
        except Exception as e:
            logger.error(f"Failed to save to history: {e}")
    
    def _send_webhook(self, result: DetectionResult, media_type: str, caption: str):
        """Send webhook notification."""
        try:
            self.webhook_manager.send_analysis_notification(
                analysis_id=result.analysis_id,
                verdict=result.verdict,
                confidence=result.confidence,
                media_type=media_type,
                caption=caption,
                explanation=result.explanation,
                modality_scores=result.modality_scores,
                processing_time=result.processing_time
            )
        except Exception as e:
            logger.error(f"Failed to send webhook: {e}")
    
    def _score_to_level(self, score: float) -> str:
        """Convert score to level."""
        if score < 0.15:
            return "strong_mismatch"
        elif score < 0.25:
            return "moderate_mismatch"
        return "consistent"
    
    def _extract_date(self, text_data) -> Optional[str]:
        """Extract date from text data."""
        for entity in text_data.entities:
            if entity.entity_type == "DATE":
                return entity.text
        return None
    
    def _extract_location(self, text_data) -> Optional[str]:
        """Extract location from text data."""
        for entity in text_data.entities:
            if entity.entity_type == "LOCATION":
                return entity.text
        return None
    
    def _error_result(self, message: str) -> DetectionResult:
        """Create error result."""
        return DetectionResult(
            verdict="ERROR",
            confidence=0.0,
            evidence={"error": message},
            explanation=f"Analysis failed: {message}",
            modality_scores={},
            counterfactual=""
        )
    
    def get_history(self, limit: int = 50, **filters) -> List:
        """Get analysis history."""
        if self.database:
            return self.database.get_history(limit=limit, **filters)
        return []
    
    def get_statistics(self, days: int = 30) -> Dict:
        """Get analysis statistics."""
        if self.database:
            return self.database.get_statistics(days=days)
        return {}
