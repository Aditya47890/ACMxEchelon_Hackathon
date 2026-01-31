"""
Image Captioning Model Wrapper using BLIP.

This module provides a wrapper for the Salesforce BLIP model to generate
descriptive captions from images and video frames.

Author: Misinformation Detection Team
Version: 1.0.0
"""

import torch
from PIL import Image
from typing import List, Optional, Union
from transformers import BlipProcessor, BlipForConditionalGeneration
import logging

logger = logging.getLogger(__name__)


class ImageCaptioner:
    """
    Wrapper for BLIP image captioning model.
    
    This class handles loading and inference of the BLIP model
    for generating descriptive captions from images.
    
    Attributes:
        model_name (str): Name of the BLIP model to use
        device (str): Device to run inference on ('cuda' or 'cpu')
        processor: BLIP processor for image preprocessing
        model: BLIP model for caption generation
    
    Example:
        >>> captioner = ImageCaptioner()
        >>> caption = captioner.generate_caption(image)
        >>> print(caption)
        'a dog running in the park'
    """
    
    def __init__(
        self,
        model_name: str = "Salesforce/blip-image-captioning-base",
        device: Optional[str] = None,
        max_length: int = 50,
        num_beams: int = 4
    ):
        """
        Initialize the ImageCaptioner.
        
        Args:
            model_name: Hugging Face model name for BLIP
            device: Device to run on ('cuda', 'cpu', or None for auto)
            max_length: Maximum length of generated caption
            num_beams: Number of beams for beam search
            
        Raises:
            RuntimeError: If model fails to load
        """
        self.model_name = model_name
        self.max_length = max_length
        self.num_beams = num_beams
        
        # Auto-detect device
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
            
        logger.info(f"Initializing ImageCaptioner on {self.device}")
        
        try:
            self.processor = BlipProcessor.from_pretrained(model_name)
            self.model = BlipForConditionalGeneration.from_pretrained(model_name)
            self.model.to(self.device)
            self.model.eval()
            logger.info("ImageCaptioner initialized successfully")
        except Exception as e:
            logger.error(f"Failed to load BLIP model: {e}")
            raise RuntimeError(f"Failed to load BLIP model: {e}")
    
    def generate_caption(
        self,
        image: Union[Image.Image, str],
        conditional_text: Optional[str] = None
    ) -> str:
        """
        Generate a caption for the given image.
        
        Args:
            image: PIL Image or path to image file
            conditional_text: Optional text to condition the caption on
            
        Returns:
            str: Generated caption describing the image
            
        Raises:
            ValueError: If image cannot be processed
            
        Example:
            >>> captioner = ImageCaptioner()
            >>> caption = captioner.generate_caption("path/to/image.jpg")
            >>> print(caption)
            'a beautiful sunset over the ocean'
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
            # Process image
            if conditional_text:
                inputs = self.processor(
                    image,
                    conditional_text,
                    return_tensors="pt"
                ).to(self.device)
            else:
                inputs = self.processor(
                    image,
                    return_tensors="pt"
                ).to(self.device)
            
            # Generate caption
            with torch.no_grad():
                output = self.model.generate(
                    **inputs,
                    max_length=self.max_length,
                    num_beams=self.num_beams,
                    min_length=5,
                    repetition_penalty=1.5
                )
            
            # Decode caption
            caption = self.processor.decode(output[0], skip_special_tokens=True)
            
            # Clean up caption
            caption = caption.strip()
            if conditional_text and caption.startswith(conditional_text):
                caption = caption[len(conditional_text):].strip()
            
            return caption
            
        except Exception as e:
            logger.error(f"Error generating caption: {e}")
            return "Unable to generate caption for this image"
    
    def generate_captions_batch(
        self,
        images: List[Union[Image.Image, str]],
        conditional_text: Optional[str] = None
    ) -> List[str]:
        """
        Generate captions for multiple images.
        
        Args:
            images: List of PIL Images or paths
            conditional_text: Optional conditioning text
            
        Returns:
            List[str]: List of generated captions
            
        Example:
            >>> captioner = ImageCaptioner()
            >>> captions = captioner.generate_captions_batch([img1, img2, img3])
        """
        captions = []
        for image in images:
            caption = self.generate_caption(image, conditional_text)
            captions.append(caption)
        return captions
    
    def generate_detailed_description(
        self,
        image: Union[Image.Image, str]
    ) -> dict:
        """
        Generate multiple captions with different prompts for detailed description.
        
        Args:
            image: PIL Image or path
            
        Returns:
            dict: Dictionary with different description aspects
            
        Example:
            >>> captioner = ImageCaptioner()
            >>> details = captioner.generate_detailed_description(image)
            >>> print(details['general'])
        """
        prompts = {
            "general": None,
            "scene": "this image shows",
            "objects": "the main objects in this image are",
            "setting": "the setting of this image is",
            "action": "in this image,"
        }
        
        descriptions = {}
        for key, prompt in prompts.items():
            descriptions[key] = self.generate_caption(image, prompt)
        
        return descriptions
    
    def compare_with_caption(
        self,
        image: Union[Image.Image, str],
        user_caption: str
    ) -> dict:
        """
        Generate image caption and compare with user-provided caption.
        
        Args:
            image: PIL Image or path
            user_caption: User-provided caption to compare against
            
        Returns:
            dict: Comparison results with generated caption and analysis
        """
        generated = self.generate_caption(image)
        
        # Basic word overlap analysis
        gen_words = set(generated.lower().split())
        user_words = set(user_caption.lower().split())
        
        overlap = gen_words.intersection(user_words)
        overlap_ratio = len(overlap) / max(len(gen_words), len(user_words), 1)
        
        return {
            "generated_caption": generated,
            "user_caption": user_caption,
            "word_overlap": list(overlap),
            "overlap_ratio": overlap_ratio,
            "analysis": self._analyze_difference(generated, user_caption)
        }
    
    def _analyze_difference(self, generated: str, user_caption: str) -> str:
        """Analyze the difference between generated and user captions."""
        gen_lower = generated.lower()
        user_lower = user_caption.lower()
        
        if gen_lower == user_lower:
            return "Captions match exactly"
        
        # Check for specific mismatches
        analysis_points = []
        
        # Location checks
        location_terms = ['in', 'at', 'near', 'by']
        if any(term in user_lower for term in location_terms):
            analysis_points.append("User caption contains location reference")
        
        # Date/time checks
        date_terms = ['2024', '2023', '2022', 'today', 'yesterday', 'recent']
        if any(term in user_lower for term in date_terms):
            analysis_points.append("User caption contains temporal reference")
        
        # Event terms
        event_terms = ['flood', 'fire', 'protest', 'earthquake', 'storm']
        if any(term in user_lower for term in event_terms):
            analysis_points.append("User caption describes an event")
        
        if analysis_points:
            return "; ".join(analysis_points)
        return "Captions differ in content or style"
    
    def __repr__(self) -> str:
        return f"ImageCaptioner(model='{self.model_name}', device='{self.device}')"
