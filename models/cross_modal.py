"""
Cross-Modal Consistency Checker using CLIP.

This module provides a wrapper for the OpenAI CLIP model to measure
semantic similarity between text captions and images.

Author: Misinformation Detection Team
Version: 1.0.0
"""

import torch
import torch.nn.functional as F
from PIL import Image
from typing import List, Optional, Union, Tuple
from transformers import CLIPProcessor, CLIPModel
import numpy as np
import logging

logger = logging.getLogger(__name__)


class CrossModalConsistencyChecker:
    """
    Wrapper for CLIP model to check text-image consistency.
    
    Uses CLIP to compute semantic similarity scores between
    text captions and images to detect cross-modal inconsistencies.
    
    Attributes:
        model_name (str): Name of the CLIP model
        device (str): Device for inference
        threshold_low (float): Threshold for strong mismatch (<0.15)
        threshold_mid (float): Threshold for moderate mismatch (<0.25)
    
    Example:
        >>> checker = CrossModalConsistencyChecker()
        >>> score, level = checker.check_consistency(image, caption)
        >>> print(f"Similarity: {score:.2f}, Level: {level}")
    """
    
    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        device: Optional[str] = None,
        threshold_low: float = 0.15,
        threshold_mid: float = 0.25
    ):
        """
        Initialize the CrossModalConsistencyChecker.
        
        Args:
            model_name: Hugging Face model name for CLIP
            device: Device to run on ('cuda', 'cpu', or None for auto)
            threshold_low: Threshold below which is strong mismatch
            threshold_mid: Threshold for moderate mismatch
            
        Raises:
            RuntimeError: If model fails to load
        """
        self.model_name = model_name
        self.threshold_low = threshold_low
        self.threshold_mid = threshold_mid
        
        # Auto-detect device
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
            
        logger.info(f"Initializing CrossModalConsistencyChecker on {self.device}")
        
        try:
            self.processor = CLIPProcessor.from_pretrained(model_name)
            self.model = CLIPModel.from_pretrained(model_name)
            self.model.to(self.device)
            self.model.eval()
            logger.info("CrossModalConsistencyChecker initialized successfully")
        except Exception as e:
            logger.error(f"Failed to load CLIP model: {e}")
            raise RuntimeError(f"Failed to load CLIP model: {e}")
    
    def compute_similarity(
        self,
        image: Union[Image.Image, str],
        text: str
    ) -> float:
        """
        Compute cosine similarity between image and text.
        
        Args:
            image: PIL Image or path to image file
            text: Text caption to compare against
            
        Returns:
            float: Cosine similarity score (0-1 scale)
            
        Raises:
            ValueError: If image cannot be processed
            
        Example:
            >>> checker = CrossModalConsistencyChecker()
            >>> score = checker.compute_similarity(image, "a cat on a sofa")
            >>> print(f"Similarity: {score:.3f}")
        """
        # Load image if path provided
        if isinstance(image, str):
            try:
                image = Image.open(image).convert("RGB")
            except Exception as e:
                raise ValueError(f"Failed to load image: {e}")
        
        # Ensure RGB mode
        if image.mode != "RGB":
            image = image.convert("RGB")
        
        try:
            # Process inputs
            inputs = self.processor(
                text=[text],
                images=image,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77
            ).to(self.device)
            
            # Get embeddings
            with torch.no_grad():
                outputs = self.model(**inputs)
                image_embeds = outputs.image_embeds
                text_embeds = outputs.text_embeds
                
                # Normalize embeddings
                image_embeds = F.normalize(image_embeds, p=2, dim=-1)
                text_embeds = F.normalize(text_embeds, p=2, dim=-1)
                
                # Compute cosine similarity
                similarity = torch.matmul(image_embeds, text_embeds.T)
                score = similarity.item()
                
                # Normalize to 0-1 range (CLIP scores can be negative)
                score = (score + 1) / 2
            
            return float(score)
            
        except Exception as e:
            logger.error(f"Error computing similarity: {e}")
            return 0.5  # Return neutral score on error
    
    def check_consistency(
        self,
        image: Union[Image.Image, str],
        text: str
    ) -> Tuple[float, str]:
        """
        Check consistency between image and text.
        
        Args:
            image: PIL Image or path
            text: Text caption
            
        Returns:
            Tuple[float, str]: Similarity score and consistency level
            
        Example:
            >>> checker = CrossModalConsistencyChecker()
            >>> score, level = checker.check_consistency(image, "flooding in Paris")
            >>> if level == "strong_mismatch":
            ...     print("Caption doesn't match image!")
        """
        score = self.compute_similarity(image, text)
        
        if score < self.threshold_low:
            level = "strong_mismatch"
        elif score < self.threshold_mid:
            level = "moderate_mismatch"
        else:
            level = "consistent"
        
        return score, level
    
    def get_detailed_analysis(
        self,
        image: Union[Image.Image, str],
        user_caption: str,
        generated_caption: Optional[str] = None
    ) -> dict:
        """
        Get detailed cross-modal analysis.
        
        Args:
            image: PIL Image or path
            user_caption: User-provided caption
            generated_caption: Optional BLIP-generated caption
            
        Returns:
            dict: Detailed analysis results
        """
        user_score, user_level = self.check_consistency(image, user_caption)
        
        result = {
            "user_caption_score": user_score,
            "user_caption_level": user_level,
            "threshold_low": self.threshold_low,
            "threshold_mid": self.threshold_mid
        }
        
        if generated_caption:
            gen_score, gen_level = self.check_consistency(image, generated_caption)
            result["generated_caption_score"] = gen_score
            result["generated_caption_level"] = gen_level
            result["score_difference"] = abs(user_score - gen_score)
            
            # If generated caption scores much higher, it suggests user caption is misleading
            if gen_score > user_score + 0.15:
                result["analysis"] = "Generated caption aligns better with image than user caption"
                result["suspicious"] = True
            else:
                result["analysis"] = "Caption-image alignment is acceptable"
                result["suspicious"] = False
        
        return result
    
    def compare_multiple_texts(
        self,
        image: Union[Image.Image, str],
        texts: List[str]
    ) -> List[Tuple[str, float]]:
        """
        Compare multiple texts against an image and rank by similarity.
        
        Args:
            image: PIL Image or path
            texts: List of text captions to compare
            
        Returns:
            List[Tuple[str, float]]: Texts ranked by similarity score
            
        Example:
            >>> results = checker.compare_multiple_texts(image, [
            ...     "sunny day at beach",
            ...     "snowy mountain peak",
            ...     "city street at night"
            ... ])
        """
        results = []
        for text in texts:
            score = self.compute_similarity(image, text)
            results.append((text, score))
        
        # Sort by score descending
        results.sort(key=lambda x: x[1], reverse=True)
        return results
    
    def get_image_embedding(
        self,
        image: Union[Image.Image, str]
    ) -> np.ndarray:
        """
        Get CLIP embedding for an image.
        
        Args:
            image: PIL Image or path
            
        Returns:
            np.ndarray: Image embedding vector
        """
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        
        if image.mode != "RGB":
            image = image.convert("RGB")
        
        inputs = self.processor(
            images=image,
            return_tensors="pt"
        ).to(self.device)
        
        with torch.no_grad():
            image_features = self.model.get_image_features(**inputs)
            image_features = F.normalize(image_features, p=2, dim=-1)
        
        return image_features.cpu().numpy().squeeze()
    
    def get_text_embedding(self, text: str) -> np.ndarray:
        """
        Get CLIP embedding for text.
        
        Args:
            text: Text to embed
            
        Returns:
            np.ndarray: Text embedding vector
        """
        inputs = self.processor(
            text=[text],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77
        ).to(self.device)
        
        with torch.no_grad():
            text_features = self.model.get_text_features(**inputs)
            text_features = F.normalize(text_features, p=2, dim=-1)
        
        return text_features.cpu().numpy().squeeze()
    
    def batch_compute_similarity(
        self,
        images: List[Union[Image.Image, str]],
        texts: List[str]
    ) -> np.ndarray:
        """
        Compute pairwise similarity matrix for multiple images and texts.
        
        Args:
            images: List of images
            texts: List of text captions
            
        Returns:
            np.ndarray: Similarity matrix of shape (len(images), len(texts))
        """
        # Get embeddings
        image_embeddings = []
        for img in images:
            emb = self.get_image_embedding(img)
            image_embeddings.append(emb)
        image_embeddings = np.stack(image_embeddings)
        
        text_embeddings = []
        for text in texts:
            emb = self.get_text_embedding(text)
            text_embeddings.append(emb)
        text_embeddings = np.stack(text_embeddings)
        
        # Compute similarity matrix
        similarity_matrix = np.matmul(image_embeddings, text_embeddings.T)
        
        # Normalize to 0-1
        similarity_matrix = (similarity_matrix + 1) / 2
        
        return similarity_matrix
    
    def __repr__(self) -> str:
        return f"CrossModalConsistencyChecker(model='{self.model_name}', device='{self.device}')"
