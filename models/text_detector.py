"""
Text AI Detection using RoBERTa-based GPT Detector.

This module detects AI-generated text in captions and descriptions.

Author: Misinformation Detection Team
Version: 1.0.0
"""

import torch
import torch.nn.functional as F
from typing import Optional, Dict, List
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import logging
import re

logger = logging.getLogger(__name__)


class TextAIDetector:
    """
    Detector for AI-generated text content.
    
    Uses a RoBERTa-based model trained to distinguish between
    human-written and GPT-generated text.
    
    Attributes:
        model_name (str): Model identifier
        device (str): Device for inference
        threshold (float): Detection threshold
        
    Example:
        >>> detector = TextAIDetector()
        >>> result = detector.detect("This is some text to analyze")
        >>> print(f"AI-written: {result['is_ai_generated']}")
    """
    
    def __init__(
        self,
        model_name: str = "Hello-SimpleAI/chatgpt-detector-roberta",
        device: Optional[str] = None,
        threshold: float = 0.70
    ):
        """
        Initialize TextAIDetector.
        
        Args:
            model_name: Hugging Face model name
            device: Device for inference
            threshold: Detection threshold
        """
        self.model_name = model_name
        self.threshold = threshold
        
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        logger.info(f"Initializing TextAIDetector on {self.device}")
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
            self.model.to(self.device)
            self.model.eval()
            
            # Get label mapping
            self.id2label = self.model.config.id2label
            
            logger.info("TextAIDetector initialized successfully")
        except Exception as e:
            logger.error(f"Failed to load text detector: {e}")
            raise RuntimeError(f"Failed to load text detector: {e}")
    
    def detect(self, text: str) -> Dict:
        """
        Detect if text is AI-generated.
        
        Args:
            text: Text to analyze
            
        Returns:
            dict: Detection results
        """
        if not text or len(text.strip()) < 10:
            return {
                "is_ai_generated": False,
                "ai_probability": 0.0,
                "human_probability": 1.0,
                "confidence": 0.0,
                "label": "too_short",
                "details": "Text too short for reliable analysis"
            }
        
        try:
            # Tokenize
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512
            ).to(self.device)
            
            # Get prediction
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits
                probs = F.softmax(logits, dim=-1)
            
            probs = probs.cpu().numpy().squeeze()
            
            # Find AI and Human class indices
            ai_idx = None
            human_idx = None
            
            for idx, label in self.id2label.items():
                label_lower = label.lower()
                if 'chatgpt' in label_lower or 'ai' in label_lower or 'fake' in label_lower:
                    ai_idx = idx
                elif 'human' in label_lower or 'real' in label_lower:
                    human_idx = idx
            
            # Default assignment
            if ai_idx is None and human_idx is None:
                if len(probs) >= 2:
                    human_idx = 0
                    ai_idx = 1
                else:
                    ai_idx = 0
                    human_idx = 0
            
            ai_probability = float(probs[ai_idx]) if ai_idx is not None else 0.5
            human_probability = float(probs[human_idx]) if human_idx is not None else 0.5
            
            is_ai_generated = ai_probability >= self.threshold
            confidence = ai_probability if is_ai_generated else human_probability
            
            return {
                "is_ai_generated": is_ai_generated,
                "ai_probability": ai_probability,
                "human_probability": human_probability,
                "confidence": confidence,
                "label": "AI-generated" if is_ai_generated else "Human-written",
                "threshold": self.threshold,
                "details": self._get_detection_details(ai_probability, is_ai_generated),
                "linguistic_analysis": self._analyze_linguistic_features(text)
            }
            
        except Exception as e:
            logger.error(f"Error in text detection: {e}")
            return {
                "is_ai_generated": False,
                "ai_probability": 0.0,
                "human_probability": 1.0,
                "confidence": 0.0,
                "label": "error",
                "details": f"Detection failed: {str(e)}"
            }
    
    def _get_detection_details(self, ai_prob: float, is_ai: bool) -> str:
        """Get human-readable detection details."""
        if is_ai:
            if ai_prob >= 0.9:
                return "Very high confidence that text is AI-generated. Strong synthetic patterns detected."
            elif ai_prob >= 0.8:
                return "High confidence of AI generation. Clear systematic patterns present."
            elif ai_prob >= 0.7:
                return "Moderate confidence of AI generation. Some synthetic patterns detected."
            else:
                return "Low confidence of AI generation. Minor statistical anomalies found."
        else:
            if ai_prob <= 0.3:
                return "Text appears to be human-written with natural language patterns."
            elif ai_prob <= 0.5:
                return "Text appears mostly human-written with minimal AI-like patterns."
            else:
                return "Text shows some AI-like features but below detection threshold."
    
    def _analyze_linguistic_features(self, text: str) -> Dict:
        """Analyze linguistic features that might indicate AI generation."""
        features = {}
        
        # Word count
        words = text.split()
        features["word_count"] = len(words)
        
        # Average word length
        if words:
            features["avg_word_length"] = sum(len(w) for w in words) / len(words)
        else:
            features["avg_word_length"] = 0
        
        # Sentence count
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        features["sentence_count"] = len(sentences)
        
        # Average sentence length
        if sentences:
            features["avg_sentence_length"] = len(words) / len(sentences)
        else:
            features["avg_sentence_length"] = 0
        
        # Unique word ratio (vocabulary richness)
        if words:
            features["unique_word_ratio"] = len(set(w.lower() for w in words)) / len(words)
        else:
            features["unique_word_ratio"] = 0
        
        # Punctuation density
        punct_count = sum(1 for c in text if c in '.,!?;:')
        features["punctuation_density"] = punct_count / len(text) if text else 0
        
        # Check for common AI patterns
        ai_patterns = [
            r'\bI cannot\b',
            r'\bAs an AI\b',
            r'\bI would recommend\b',
            r'\bIt\'s important to note\b',
            r'\bIn conclusion\b',
            r'\bHowever, it\'s worth\b'
        ]
        
        pattern_matches = sum(1 for p in ai_patterns if re.search(p, text, re.IGNORECASE))
        features["ai_pattern_matches"] = pattern_matches
        
        return features
    
    def detect_batch(self, texts: List[str]) -> List[Dict]:
        """
        Detect AI generation for multiple texts.
        
        Args:
            texts: List of texts to analyze
            
        Returns:
            List[Dict]: List of detection results
        """
        return [self.detect(text) for text in texts]
    
    def get_confidence_level(self, score: float) -> str:
        """Get confidence level category."""
        if score >= 0.85:
            return "high"
        elif score >= 0.70:
            return "medium"
        return "low"
    
    def __repr__(self) -> str:
        return f"TextAIDetector(model='{self.model_name}', device='{self.device}')"
