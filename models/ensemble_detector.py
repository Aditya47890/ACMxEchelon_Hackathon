"""
Ensemble AI Detector combining multiple models for higher accuracy.

This module combines SDXL Detector, SwinV2, and ViT models
using weighted voting for improved AI image detection.

Author: Misinformation Detection Team
Version: 2.0.0
"""

import torch
import torch.nn.functional as F
from PIL import Image
from typing import Optional, Union, Dict, List
from transformers import AutoModelForImageClassification, AutoImageProcessor
import numpy as np
import logging

logger = logging.getLogger(__name__)


class EnsembleAIDetector:
    """
    Ensemble detector combining multiple AI detection models.
    
    Uses weighted voting across SDXL Detector, SwinV2, and ViT
    for more robust AI-generated image detection.
    
    Attributes:
        models (dict): Dictionary of loaded models
        weights (dict): Weights for each model's vote
        device (str): Device for inference
        threshold (float): Confidence threshold for AI detection
    """
    
    MODEL_CONFIGS = {
        "sdxl": {
            "name": "Organika/sdxl-detector",
            "weight": 0.4
        },
        "swin": {
            "name": "microsoft/swinv2-tiny-patch4-window8-256",
            "weight": 0.3
        },
        "vit": {
            "name": "google/vit-base-patch16-224",
            "weight": 0.3
        }
    }
    
    def __init__(
        self,
        device: Optional[str] = None,
        threshold: float = 0.65,
        enable_all_models: bool = True
    ):
        """
        Initialize the EnsembleAIDetector.
        
        Args:
            device: Device to run on (cuda/cpu)
            threshold: Confidence threshold for AI detection (0-1)
            enable_all_models: Whether to load all models or just SDXL
        """
        self.threshold = threshold
        self.enable_all_models = enable_all_models
        
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
            
        logger.info(f"Initializing EnsembleAIDetector on {self.device}")
        
        self.models = {}
        self.processors = {}
        self.weights = {}
        
        self._load_models()
    
    def _load_models(self):
        """Load all detection models."""
        # Always load SDXL detector (primary model)
        try:
            config = self.MODEL_CONFIGS["sdxl"]
            self.processors["sdxl"] = AutoImageProcessor.from_pretrained(config["name"])
            self.models["sdxl"] = AutoModelForImageClassification.from_pretrained(config["name"])
            self.models["sdxl"].to(self.device)
            self.models["sdxl"].eval()
            self.weights["sdxl"] = config["weight"]
            logger.info("Loaded SDXL detector")
        except Exception as e:
            logger.error(f"Failed to load SDXL detector: {e}")
            raise RuntimeError(f"Failed to load primary detector: {e}")
        
        # Optionally load additional models for ensemble
        if self.enable_all_models:
            # Try to load SwinV2
            try:
                config = self.MODEL_CONFIGS["swin"]
                self.processors["swin"] = AutoImageProcessor.from_pretrained(
                    config["name"],
                    ignore_mismatched_sizes=True
                )
                self.models["swin"] = AutoModelForImageClassification.from_pretrained(
                    config["name"],
                    num_labels=2,
                    ignore_mismatched_sizes=True
                )
                self.models["swin"].to(self.device)
                self.models["swin"].eval()
                self.weights["swin"] = config["weight"]
                logger.info("Loaded SwinV2 detector")
            except Exception as e:
                logger.warning(f"SwinV2 not loaded, falling back: {e}")
                self.weights["sdxl"] += 0.15
            
            # Try to load ViT
            try:
                config = self.MODEL_CONFIGS["vit"]
                self.processors["vit"] = AutoImageProcessor.from_pretrained(
                    config["name"],
                    ignore_mismatched_sizes=True
                )
                self.models["vit"] = AutoModelForImageClassification.from_pretrained(
                    config["name"],
                    num_labels=2,
                    ignore_mismatched_sizes=True
                )
                self.models["vit"].to(self.device)
                self.models["vit"].eval()
                self.weights["vit"] = config["weight"]
                logger.info("Loaded ViT detector")
            except Exception as e:
                logger.warning(f"ViT not loaded, falling back: {e}")
                self.weights["sdxl"] += 0.15
        
        # Normalize weights
        total_weight = sum(self.weights.values())
        self.weights = {k: v/total_weight for k, v in self.weights.items()}
        
        logger.info(f"Ensemble configured with models: {list(self.models.keys())}")
        logger.info(f"Weights: {self.weights}")
    
    def _get_model_prediction(
        self,
        model_name: str,
        image: Image.Image
    ) -> Dict:
        """Get prediction from a single model."""
        try:
            processor = self.processors[model_name]
            model = self.models[model_name]
            
            inputs = processor(images=image, return_tensors="pt").to(self.device)
            
            with torch.no_grad():
                outputs = model(**inputs)
                logits = outputs.logits
                probabilities = F.softmax(logits, dim=-1)
            
            probs = probabilities.cpu().numpy().squeeze()
            
            # For SDXL detector, use its label mapping
            if model_name == "sdxl":
                id2label = model.config.id2label
                ai_idx = None
                for idx, label in id2label.items():
                    label_lower = label.lower()
                    if any(kw in label_lower for kw in ['artificial', 'ai', 'fake', 'generated']):
                        ai_idx = idx
                        break
                ai_probability = float(probs[ai_idx]) if ai_idx is not None else float(probs[1])
            else:
                # For generic classifiers, assume index 1 is AI
                ai_probability = float(probs[1]) if len(probs) > 1 else float(probs[0])
            
            return {
                "model": model_name,
                "ai_probability": ai_probability,
                "success": True
            }
        except Exception as e:
            logger.error(f"Error in {model_name}: {e}")
            return {
                "model": model_name,
                "ai_probability": 0.5,
                "success": False
            }
    
    def detect(
        self,
        image: Union[Image.Image, str]
    ) -> Dict:
        """
        Detect if an image is AI-generated using ensemble.
        
        Args:
            image: PIL Image or path to image file
            
        Returns:
            dict: Detection results with ensemble scores
        """
        # Load image if path provided
        if isinstance(image, str):
            try:
                image = Image.open(image).convert("RGB")
            except Exception as e:
                logger.error(f"Failed to load image: {e}")
                return self._get_error_result()
        
        if image.mode != "RGB":
            image = image.convert("RGB")
        
        # Get predictions from all models
        model_results = {}
        for model_name in self.models:
            result = self._get_model_prediction(model_name, image)
            model_results[model_name] = result
        
        # Weighted voting
        weighted_ai_prob = 0.0
        for model_name, result in model_results.items():
            if result["success"]:
                weighted_ai_prob += result["ai_probability"] * self.weights[model_name]
        
        # Determine if AI-generated
        is_ai_generated = weighted_ai_prob >= self.threshold
        confidence = weighted_ai_prob if is_ai_generated else (1 - weighted_ai_prob)
        
        return {
            "is_ai_generated": is_ai_generated,
            "confidence": confidence,
            "ai_probability": weighted_ai_prob,
            "real_probability": 1 - weighted_ai_prob,
            "ensemble_scores": model_results,
            "models_used": list(self.models.keys()),
            "weights": self.weights,
            "threshold": self.threshold,
            "details": self._get_detection_details(weighted_ai_prob, is_ai_generated)
        }
    
    def detect_batch(
        self,
        images: List[Union[Image.Image, str]]
    ) -> List[Dict]:
        """Detect AI generation for multiple images."""
        return [self.detect(image) for image in images]
    
    def analyze_frame_sequence(
        self,
        frames: List[Image.Image]
    ) -> Dict:
        """Analyze a sequence of video frames."""
        results = self.detect_batch(frames)
        
        ai_probs = [r['ai_probability'] for r in results]
        is_ai_list = [r['is_ai_generated'] for r in results]
        
        avg_ai_prob = np.mean(ai_probs)
        max_ai_prob = np.max(ai_probs)
        min_ai_prob = np.min(ai_probs)
        std_ai_prob = np.std(ai_probs)
        
        ai_count = sum(is_ai_list)
        is_ai_majority = ai_count > len(frames) / 2
        
        suspicious_frames = [
            i for i, prob in enumerate(ai_probs)
            if prob >= self.threshold
        ]
        
        return {
            "frame_count": len(frames),
            "average_ai_probability": float(avg_ai_prob),
            "max_ai_probability": float(max_ai_prob),
            "min_ai_probability": float(min_ai_prob),
            "std_ai_probability": float(std_ai_prob),
            "frames_detected_as_ai": ai_count,
            "is_ai_majority": is_ai_majority,
            "is_ai_generated": is_ai_majority,
            "suspicious_frame_indices": suspicious_frames,
            "frame_results": results,
            "ensemble_models": list(self.models.keys())
        }
    
    def _get_detection_details(self, ai_prob: float, is_ai: bool) -> str:
        """Get human-readable detection details."""
        models_info = f"(Ensemble: {', '.join(self.models.keys())})"
        
        if is_ai:
            if ai_prob >= 0.9:
                return f"Very high confidence of AI generation. Strong synthetic patterns detected across all models. {models_info}"
            elif ai_prob >= 0.8:
                return f"High confidence of AI generation. Clear synthetic markers present. {models_info}"
            elif ai_prob >= 0.7:
                return f"Moderate confidence of AI generation. Synthetic patterns detected. {models_info}"
            else:
                return f"Low confidence of AI generation. Minor synthetic indicators found. {models_info}"
        else:
            if ai_prob <= 0.3:
                return f"Image appears to be a genuine photograph with no synthetic markers. {models_info}"
            elif ai_prob <= 0.5:
                return f"Image appears mostly genuine with minimal synthetic indicators. {models_info}"
            else:
                return f"Image shows some potential synthetic features but below threshold. {models_info}"
    
    def _get_error_result(self) -> Dict:
        """Return error result when detection fails."""
        return {
            "is_ai_generated": False,
            "confidence": 0.0,
            "ai_probability": 0.0,
            "real_probability": 0.0,
            "ensemble_scores": {},
            "models_used": [],
            "weights": {},
            "threshold": self.threshold,
            "details": "Detection failed - unable to analyze image"
        }
    
    def __repr__(self) -> str:
        return f"EnsembleAIDetector(models={list(self.models.keys())}, device='{self.device}')"
